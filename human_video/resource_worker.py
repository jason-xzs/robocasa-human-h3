"""Run all prepared jobs through memory admission; adopt live queues on restart.

This ordinary Python worker never reviews quality and never signals a process.
It uses the original batch lock and unchanged compiled requests/inference code.
"""
import argparse
import datetime as dt
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from .backend import ROOT
from .batches import read, write
from .generation import compile_job


def identity(pid, tokens, root=ROOT, proc_root=Path('/proc')):
    p = proc_root/str(pid)
    try:
        fields = (p/'stat').read_text().split(') ', 1)[1].split()
        args = (p/'cmdline').read_bytes().split(b'\0')
        if (p.stat().st_uid != os.getuid() or (p/'cwd').resolve() != root or
                fields[0] == 'Z' or any(str(t).encode() not in args for t in tokens)):
            return None
        return fields[19]  # starttime, field22 in /proc/pid/stat
    except (FileNotFoundError, ProcessLookupError):
        return None


def finish(folder, sid, candidate, code):
    state = dict(sample_id=sid, exit_code=code, candidate=str(candidate), state='runtime_failed')
    try:
        if code == 0 and candidate.exists() and read(candidate.with_suffix('.json')).get('elapsed_seconds', 0) > 0:
            subprocess.run([sys.executable, str(ROOT/'scripts/prepare_candidate_review.py'),
                            '--candidate', str(candidate), '--sample', sid], check=True)
            for name, target in [('human.mp4', candidate), ('human.json', candidate.with_suffix('.json')),
                                 ('comparison.mp4', ROOT/'outputs/reviews'/sid/candidate.stem/'sim_and_human.mp4')]:
                link = folder/sid/name
                if not link.exists():
                    link.symlink_to(os.path.relpath(target, link.parent))
            state['state'] = 'needs_video_review'
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        state.update(state='review_preparation_error', error=str(exc))
    write(folder/sid/'run.json', state)
    if state['state'] == 'runtime_failed':
        write(folder/sid/'result.json', state)


def worker(batch_path):
    folder = batch_path.parent
    batch = read(batch_path)
    tag = batch['recipe']+'_'+folder.name
    policy = folder/'resources_capacity.json'
    if not policy.is_file():
        raise ValueError('Missing recorded capacity policy')
    resources = read(policy)
    gpu_pool = resources['gpu_pool']
    ranks = resources.get('preferred_ranks', 4)
    memory_gib = resources.get('gpu_memory_cap_gib', 28)
    if ranks not in (2, 4) or len(gpu_pool) < ranks:
        raise ValueError('Choose at least two GPUs and a two- or four-rank request')
    with (folder/'.worker.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        active = {}
        for row in batch['rows']:
            sid = row['id']; path = folder/sid/'run.json'
            if not path.exists() or (folder/sid/'result.json').exists():
                continue
            state = read(path)
            if state.get('state') != 'queued':
                continue
            name = tag+'_'+sid
            start = identity(state['queue_pid'], [ROOT/'scripts/queue_h3.py', name])
            active[sid] = dict(pid=state['queue_pid'], start=start, name=name, proc=None, log=None)
        while True:
            for sid, item in list(active.items()):
                if item['proc']:
                    code = item['proc'].poll()
                    if code is None:
                        continue
                    item['log'].close()
                elif item['start'] and identity(item['pid'], [ROOT/'scripts/queue_h3.py', item['name']]) == item['start']:
                    continue
                else:
                    qpath = ROOT/'logs'/(item['name']+'_queue.json')
                    q = read(qpath) if qpath.exists() else {}
                    code = q.get('exit_code', 1)
                    if q.get('status') != 'inference_finished_review_pending':
                        code = code or 1
                candidate = ROOT/'outputs/candidates'/sid/(tag+'_seed20261026.mp4')
                finish(folder, sid, candidate, code)
                del active[sid]
            stopping = (folder/'STOP').exists() or (ROOT/'STOP').exists()
            if not stopping:
                accepted = {r['id'] for r in read(ROOT/read(ROOT/'config/pipeline.json')['accepted_inventory'])['selected']}
                for row in batch['rows']:
                    sid = row['id']; d = folder/sid
                    if (sid in accepted or sid in active or row['state'] == 'reused' or
                            (d/'result.json').exists() or (d/'run.json').exists() or
                            not (folder/'jobs'/(sid+'.json')).exists()):
                        continue
                    job = read(compile_job(batch_path, sid))
                    if job['reference_mode'] == 'segmented_first_last':
                        raise ValueError('Finish existing segmented jobs with their original queue; this worker handles single clips')
                    name = tag+'_'+sid
                    cmd = [sys.executable, str(ROOT/'scripts/queue_h3_capacity.py'),
                           '--queue-path', str(ROOT/'scripts/queue_h3.py'), '--policy', str(policy), '--',
                           '--name', name, '--gpus', ','.join(map(str, gpu_pool)), '--gpu-count', str(ranks),
                           '--ulysses-degree', str(ranks), '--share-project-gpus',
                           '--memory-gib', str(memory_gib), '--retry-oom', '1', '--candidate', tag,
                           '--job-dir', str(folder/'jobs'), '--ids', sid]
                    if ranks == 4:
                        cmd.append('--allow-ulysses2-fallback')
                    log = (d/'queue.log').open('a')
                    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    active[sid] = dict(pid=proc.pid, start=None, name=name, proc=proc, log=log)
                    write(d/'run.json', dict(sample_id=sid, state='queued', queue_pid=proc.pid,
                                            queue_state=str(ROOT/'logs'/(name+'_queue.json'))))
            write(folder/'worker.json', dict(pid=os.getpid(), active=list(active),
                  state='running' if active else 'stopped' if stopping else 'finished_ready_jobs',
                  scheduler='memory_capacity_v1', capacity_policy=str(policy),
                  updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(), automatic_chat=False))
            if not active:
                return
            time.sleep(15)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', required=True, type=Path)
    a = p.parse_args()
    worker(a.batch.resolve())


if __name__ == '__main__':
    main()
