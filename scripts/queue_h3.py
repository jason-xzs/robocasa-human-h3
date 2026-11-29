#!/usr/bin/env python3
"""Wait for task-local dependencies and sufficient free VRAM, then run H3. Never signals processes."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from h3_memory_failure import memory_failure_mode, exhausted_physical_gpus
from project_gpu_reservations import reserved_growth
from queue_fairness import older_waiter_reservations

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--name', required=True)
p.add_argument('--gpus', required=True)
p.add_argument('--gpu-count', type=int, help='Choose this many available GPUs from --gpus at launch')
p.add_argument('--ids', nargs='+', required=True)
p.add_argument('--memory-gib', type=float, default=40)
p.add_argument('--ulysses-degree', type=int, required=True)
p.add_argument('--candidate', required=True)
p.add_argument('--seed', type=int, default=20261026)
p.add_argument('--job-dir', type=Path, default=ROOT/'config/jobs')
p.add_argument('--wait-pid', type=int)
p.add_argument('--require-output', type=Path)
p.add_argument('--wait-output', type=Path, help='Wait for this completed predecessor MP4 and its completion metadata, across retries')
p.add_argument('--reserve-until-pid', type=int, help='Exclude --reserved-gpus while this task-owned predecessor exists')
p.add_argument('--reserved-gpus', default='')
p.add_argument('--retry-oom', type=int, default=0, help='Bounded retries for VRAM shortages only; resumes matching checkpoints')
p.add_argument('--attempt-offset', type=int, default=0, help='Previously failed resource attempts, retained when restarting an audited idle queue')
p.add_argument('--minimum-gpu-count', type=int, default=2, help='Previously established minimum rank count; never reduce after a genuine allocator-cap failure')
p.add_argument('--allow-ring3-fallback', action='store_true', help='If four GPUs cannot be leased, use three GPUs with tested Ring attention')
p.add_argument('--allow-ulysses2-fallback', action='store_true', help='If larger groups cannot be leased, attempt two GPUs with tested Ulysses attention')
p.add_argument('--share-project-gpus', action='store_true', help='Allow a second project slot per GPU, accounting for live jobs entire memory caps')
p.add_argument('--capacity-runner', type=Path, help='Measured host-memory profile, checked for the actual proposed rank count')
a = p.parse_args()
gpus = [int(x) for x in a.gpus.split(',')]
gpu_pool = list(gpus)
gpu_count = a.gpu_count or len(gpus)
if not 1 < gpu_count <= len(gpu_pool) or gpu_count % a.ulysses_degree:
    p.error('GPU count must exceed one and be divisible by Ulysses degree')
if a.retry_oom < 0 or ((a.allow_ring3_fallback or a.allow_ulysses2_fallback) and (gpu_count != 4 or a.ulysses_degree != 4)):
    p.error('Retries must be nonnegative; fallback requires a four-GPU Ulysses request')
if not 0 <= a.attempt_offset <= a.retry_oom or not 2 <= a.minimum_gpu_count <= gpu_count:
    p.error('Attempt offset must fit the original retry limit; minimum GPU count must fit the requested group')
state_file = ROOT / 'logs' / f'{a.name}_queue.json'
log_file = ROOT / 'logs' / f'{a.name}.log'
dependency = Path(f'/proc/{a.wait_pid}') if a.wait_pid else None
dependency_start = (dependency/'stat').read_text().split()[21] if dependency and dependency.exists() else None
reservation = Path(f'/proc/{a.reserve_until_pid}') if a.reserve_until_pid else None
reservation_start = (reservation/'stat').read_text().split()[21] if reservation and reservation.exists() else None
reserved_gpus = {int(g) for g in a.reserved_gpus.split(',') if g}
lease_dir = ROOT/'.cache/gpu_queue_leases'
lease_dir.mkdir(parents=True,exist_ok=True)
cooldown_file=lease_dir/'oom_cooldowns.json'
queue_lock=(lease_dir/f'queue_{a.name}.lock').open('a+')
try: fcntl.flock(queue_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
except BlockingIOError: p.error('A queue with this name is already running')
leases = []

def reservation_active():
    if not reservation or not reservation_start: return False
    try: return (reservation/'stat').read_text().split()[21] == reservation_start
    except FileNotFoundError: return False

def claim_available(eligible, count):
    selected=[]
    for gpu in eligible:
        handle=(lease_dir/f'gpu_{gpu}.lock').open('a+')
        try: fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            if not a.share_project_gpus:continue
            handle=(lease_dir/f'gpu_{gpu}_shared.lock').open('a+')
            try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close();continue
        leases.append(handle);selected.append(gpu)
        if len(selected)==count: return selected
    for handle in leases: handle.close()
    leases.clear()
    return []

def report(status, **kwargs):
    state = dict(status=status, updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                 queue_pid=os.getpid(), name=a.name, ids=a.ids, gpus=gpus, log=str(log_file),
                 memory_gib=a.memory_gib,share_project_gpus=a.share_project_gpus,
                 retry_limit=a.retry_oom,minimum_gpu_count=globals().get('minimum_gpu_count',a.minimum_gpu_count),**kwargs)
    temporary = state_file.with_suffix('.tmp')
    temporary.write_text(json.dumps(state, indent=2)+'\n'); temporary.replace(state_file)
    print(json.dumps(state), flush=True)

while dependency and dependency.exists():
    try:
        if (dependency/'stat').read_text().split()[21] != dependency_start: break
    except FileNotFoundError: break
    report('waiting_for_own_prior_run', dependency_pid=a.wait_pid)
    time.sleep(30)
if a.require_output and not a.require_output.exists():
    report('dependency_output_missing', required=str(a.require_output)); raise SystemExit(2)
while a.wait_output:
    try:
        record=json.loads(a.wait_output.with_suffix('.json').read_text())
        ready=a.wait_output.exists() and 'elapsed_seconds' in record
    except (FileNotFoundError, json.JSONDecodeError):
        ready=False
    if ready:
        break
    report('waiting_for_completed_output', required=str(a.wait_output))
    time.sleep(30)

attempt = a.attempt_offset
minimum_gpu_count = a.minimum_gpu_count
while True:
    while True:
        scheduling_lock=(lease_dir/'scheduler.lock').open('a+')
        fcntl.flock(scheduling_lock,fcntl.LOCK_EX)
        try:
            rows = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True,timeout=20)
            growth,growth_details=reserved_growth(ROOT)
        except (subprocess.SubprocessError, OSError) as exc:
            scheduling_lock.close()
            report('waiting_for_gpu_query', error=str(exc), attempt=attempt)
            time.sleep(30)
            continue
        free = {int(row.split(',')[0]):float(row.split(',')[1])/1024 for row in rows.strip().splitlines()}
        reserved = reserved_gpus if reservation_active() else set()
        try:cooldowns=json.loads(cooldown_file.read_text())
        except (FileNotFoundError,json.JSONDecodeError):cooldowns={}
        cooling={int(g) for g,r in cooldowns.items() if r['until_epoch']>time.time()}
        # The runner checks free VRAM after CUDA context initialization. Account
        # for that observed ~0.3 GiB overhead before launching, in addition to
        # the unchanged 5 GiB runtime headroom.
        launch_required_gib = a.memory_gib + 5.5
        effective={g:free[g]-growth.get(g,0) for g in gpu_pool}
        priority_gpus, priority_waiter = older_waiter_reservations(ROOT, os.getpid(), effective, cooling)
        eligible = sorted((g for g in gpu_pool if g not in reserved | cooling | priority_gpus and effective[g] >= launch_required_gib), key=effective.get, reverse=True)
        selected = []
        capacity_wait = None
        available_counts = [gpu_count]
        if a.allow_ring3_fallback: available_counts.append(3)
        if a.allow_ulysses2_fallback: available_counts.append(2)
        available_counts = [n for n in available_counts if n >= minimum_gpu_count]
        for count in available_counts:
            if len(eligible) >= count:
                if a.capacity_runner:
                    from resource_capacity import require_capacity
                    try:
                        admission = require_capacity(ROOT, a.capacity_runner, count)
                    except OSError as exc:
                        capacity_wait = str(exc)
                        continue
                selected = claim_available(eligible, count)
                if selected:
                    if a.capacity_runner:
                        growth_details.append(admission)
                    break
        if selected:
            gpus = selected
            report('resource_reserved',reservation_details=growth_details)
            scheduling_lock.close()
            break
        scheduling_lock.close()
        report('waiting_for_host_memory' if capacity_wait else 'waiting_for_older_queue' if priority_gpus else 'waiting_for_vram', capacity_wait=capacity_wait, free_gib={g:free[g] for g in gpu_pool}, required_gib=launch_required_gib,
               required_gpu_count=min(available_counts), allowed_gpu_counts=available_counts,
               eligible_gpus=eligible, reserved_gpus=sorted(reserved), cooling_gpus=sorted(cooling), attempt=attempt,
               reserved_growth_gib=growth,effective_free_gib=effective,priority_waiter=priority_waiter)
        time.sleep(30)
    degree = 1 if a.allow_ring3_fallback and len(gpus) == 3 else (2 if a.allow_ulysses2_fallback and len(gpus) == 2 else a.ulysses_degree)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=','.join(map(str,gpus)), NCCL_DEBUG='WARN', OMP_NUM_THREADS='6',
               TORCHINDUCTOR_COMPILE_THREADS='1', VIDEOX_FA_VERSION='3')
    variants={json.loads((a.job_dir/f'{sid}.json').read_text()).get('model_variant','Ref2VA') for sid in a.ids}
    assert len(variants)==1 and variants <= {'Ref2VA','FL2VA'},'One checkpoint family per queue'
    runner='run_h3_keyframe_sp.py' if variants=={'FL2VA'} else 'run_h3_sp.py'
    cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone',f'--nproc_per_node={len(gpus)}',
           str(ROOT/'scripts'/runner),'--ids',*a.ids,'--memory-gib',str(a.memory_gib),
           '--ulysses-degree',str(degree),'--candidate',a.candidate,'--resume']
    cmd.extend(['--job-dir',str(a.job_dir.resolve())])
    cmd.extend(['--seed',str(a.seed)])
    start_offset = log_file.stat().st_size if log_file.exists() else 0
    with log_file.open('a') as log:
        child = subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        report('running', child_pid=child.pid, command=cmd, attempt=attempt)
        code = child.wait()
    for handle in leases: handle.close()
    leases.clear()
    if code == 0:
        report('inference_finished_review_pending', exit_code=code, attempt=attempt)
        break
    with log_file.open('rb') as log:
        log.seek(start_offset)
        attempt_log = log.read().decode(errors='replace')
    failure_mode = memory_failure_mode(attempt_log)
    exhausted=exhausted_physical_gpus(attempt_log,gpus)
    if exhausted:
        with (lease_dir/'scheduler.lock').open('a+') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            try:cooldowns=json.loads(cooldown_file.read_text())
            except (FileNotFoundError,json.JSONDecodeError):cooldowns={}
            for gpu in exhausted:
                cooldowns[str(gpu)]={'until_epoch':time.time()+900,'queue':a.name,
                                    'reason':'physical VRAM exhausted during prior inference; temporary low allocation is not stable headroom'}
            tmp=cooldown_file.with_suffix('.tmp');tmp.write_text(json.dumps(cooldowns,indent=2)+'\n');tmp.replace(cooldown_file)
    shortage = failure_mode is not None
    if failure_mode == 'allocator_or_fragmentation_limit':
        if (len(gpus) == 3 and a.allow_ring3_fallback) or (len(gpus) == 2 and a.allow_ulysses2_fallback):
            # More ranks reduce per-rank activation memory. Repeating the same
            # three-rank cap failure would not be helped by idle physical VRAM.
            minimum_gpu_count = len(gpus) + 1
        else:
            report('inference_failed', exit_code=code, attempt=attempt,
                   vram_shortage=True, failure_mode=failure_mode, requires_memory_review=True)
            break
    if not shortage or attempt >= a.retry_oom:
        report('inference_failed', exit_code=code, attempt=attempt, vram_shortage=shortage, failure_mode=failure_mode)
        break
    attempt += 1
    report('retry_waiting_for_vram', exit_code=code, attempt=attempt, failure_mode=failure_mode)
    # Only this queue's child has exited. Never signal or alter any other job.
    time.sleep(30)
queue_lock.close()
raise SystemExit(code)
