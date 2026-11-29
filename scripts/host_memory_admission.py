"""Project-only CPU-offload admission; called under the GPU scheduler lock.

This module never signals processes or changes inference settings. Reservations
are conservative estimates, not a guarantee against later external allocations.
"""
import json
import os
from pathlib import Path
import subprocess

GIB = 2**30
MAX_JOBS = 3
RESERVE_PER_RANK_GIB = 256
HOST_HEADROOM_GIB = 160


def decision(available_gib, jobs, requested_ranks=2):
    growth = sum(max(0, job['ranks'] * RESERVE_PER_RANK_GIB - job['rss_gib'])
                 for job in jobs)
    needed = growth + requested_ranks * RESERVE_PER_RANK_GIB + HOST_HEADROOM_GIB
    return dict(allowed=len(jobs) < MAX_JOBS and available_gib >= needed,
                active_jobs=len(jobs), max_jobs=MAX_JOBS,
                available_gib=available_gib, reserved_growth_gib=growth,
                candidate_reserve_gib=requested_ranks * RESERVE_PER_RANK_GIB,
                host_headroom_gib=HOST_HEADROOM_GIB, required_available_gib=needed)


def process_rows():
    raw = subprocess.check_output(['ps', '-eo', 'pid=,ppid=,rss='], text=True, timeout=10)
    return {int(p): (int(parent), int(rss) / 2**20)
            for p, parent, rss in (line.split() for line in raw.splitlines())}


def jobs_snapshot(root, processes, proc_root=Path('/proc'), uid=None):
    uid = os.getuid() if uid is None else uid
    jobs = []
    expected = str(root/'scripts/queue_h3.py').encode()
    for path in (root/'logs').glob('*_queue.json'):
        try:
            q = json.loads(path.read_text())
            # Historical migration audits also end in _queue.json but are not
            # queue state records. Only active queue states need PID validation.
            if q.get('status') not in {'running', 'resource_reserved'}:
                continue
            pid = q['queue_pid']; proc = proc_root/str(pid)
            args = (proc/'cmdline').read_bytes().split(b'\0')
            stat = (proc/'stat').read_text().split(') ', 1)[1].split()
            if (proc.stat().st_uid != uid or (proc/'cwd').resolve() != root
                    or expected not in args or q['name'].encode() not in args or stat[0] == 'Z'):
                continue
            child = q.get('child_pid')
            if q['status'] == 'running' and (child not in processes or processes[child][0] != pid):
                continue
            ranks = len(q['gpus'])
            if ranks not in {2, 3, 4}:
                raise ValueError('Unrecognized active H3 group size')
            members = {pid}
            for _ in range(12):
                added = {p for p, (parent, _) in processes.items() if parent in members} - members
                if not added:
                    break
                members |= added
            rss = sum(processes.get(p, (0, 0))[1] for p in members)
            jobs.append(dict(name=q['name'], queue_pid=pid, ranks=ranks, rss_gib=rss,
                             status=q['status']))
        except (FileNotFoundError, ProcessLookupError):
            continue  # Exited process; MemAvailable still accounts for any orphan.
        except (KeyError, ValueError, PermissionError) as exc:
            raise OSError(f'Host admission cannot verify active queue {path.name}: {exc}') from exc
    return jobs


def require_capacity(root, requested_ranks=2):
    root = Path(root).resolve()
    values = dict((line.split(':')[0], int(line.split()[1]))
                  for line in Path('/proc/meminfo').read_text().splitlines()
                  if line.startswith('MemAvailable:'))
    available = values['MemAvailable'] / 2**20
    jobs = jobs_snapshot(root, process_rows())
    result = decision(available, jobs, requested_ranks)
    if not result['allowed']:
        raise OSError('HOST_MEMORY_ADMISSION_WAIT ' + json.dumps(result, sort_keys=True))
    return result
