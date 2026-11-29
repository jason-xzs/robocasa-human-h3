"""Memory-only admission for the measured H3 runner; never signals a process."""
import datetime as dt
import json
from pathlib import Path

import host_memory_admission as host


def decision(available_gib, jobs, requested_ranks=4):
    # Four-rank FL2VA observed ~320 GiB total RSS/HWM after loading. Keep
    # 384 GiB for a fresh load. Two-rank history reached ~430 GiB: retain512.
    cold = {4: 384, 2: 512, 3: 768}[requested_ranks]
    observed = [j['hwm_gib'] + 64 for j in jobs
                if j.get('profiled') and j['ranks'] == requested_ranks]
    cold = max([cold] + observed)
    growth = 0
    for job in jobs:
        if job.get('profiled') and job.get('warm'):
            reserve = max(job['rss_gib'], job['hwm_gib']) * 1.20 + 32
        elif job.get('profiled'):
            reserve = {4: 384, 2: 512, 3: 768}[job['ranks']]
        else:
            reserve = job['ranks'] * 256
        growth += max(0, reserve - job['rss_gib'])
    needed = growth + cold + 128
    return dict(allowed=available_gib >= needed, available_gib=available_gib,
                required_available_gib=needed, reserved_growth_gib=growth,
                candidate_reserve_gib=cold, host_headroom_gib=128,
                active_jobs=len(jobs), policy='memory_capacity_v1')


def ready_ranks(path, since):
    """Only current-attempt pipeline_ready messages count, never old retries."""
    ranks = set()
    with Path(path).open('rb') as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 2**20))
        for line in f:
            try:
                row = json.loads(line)
                if isinstance(row, dict) and row.get('event') == 'pipeline_ready' and row['time'] >= since:
                    ranks.add(row['rank'])
            except (ValueError, KeyError):
                pass
    return ranks


def snapshot(root, runner):
    processes = host.process_rows()
    jobs = host.jobs_snapshot(root, processes)
    for job in jobs:
        q = json.loads((root/'logs'/(job['name']+'_queue.json')).read_text())
        command = q.get('command', [])
        job['profiled'] = str(runner) in command
        job['warm'] = False
        job['hwm_gib'] = job['rss_gib']
        members = {job['queue_pid']}
        for _ in range(12):
            added = {p for p, (parent, _) in processes.items() if parent in members} - members
            if not added:
                break
            members |= added
        hwm = 0
        for pid in members:
            try:
                for line in Path(f'/proc/{pid}/status').read_text().splitlines():
                    if line.startswith('VmHWM:'):
                        hwm += int(line.split()[1]) / 2**20
            except FileNotFoundError:
                pass
        job['hwm_gib'] = max(hwm, job['rss_gib'])
        if job['profiled'] and q.get('status') == 'running':
            job['warm'] = ready_ranks(q['log'], q['updated_utc']) == set(range(job['ranks']))
    return jobs


def require_capacity(root, runner, requested_ranks=4):
    available = next(int(s.split()[1])/2**20 for s in Path('/proc/meminfo').read_text().splitlines()
                     if s.startswith('MemAvailable:'))
    jobs = snapshot(Path(root), Path(runner))
    result = decision(available, jobs, requested_ranks)
    result['jobs'] = jobs
    result['updated_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
    if not result['allowed']:
        raise OSError('HOST_MEMORY_ADMISSION_WAIT ' + json.dumps(result, sort_keys=True))
    return result
