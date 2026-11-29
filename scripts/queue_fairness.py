"""Protect usable GPU slots for an older live project waiter; permit backfill."""
import json
import os
from pathlib import Path

WAITING = {'waiting_for_vram', 'waiting_for_gpu_query', 'waiting_for_older_queue'}


def protected_for_older(waiters, current_started, effective, cooling, age_seconds=600, now_seconds=None):
    now_seconds = current_started if now_seconds is None else now_seconds
    for q in sorted(waiters, key=lambda item: item['started']):
        if q['started'] >= current_started or now_seconds - q['started'] < age_seconds:
            continue
        usable = sorted((g for g in q['pool'] if g not in cooling
                         and effective.get(g, float('-inf')) >= q['required_gib']),
                        key=lambda g: effective[g], reverse=True)
        # Reserve only the minimum viable group. With one eligible GPU, keep it
        # available while a second frees up, instead of letting small jobs take
        # every newly available slot. Other GPUs can still be backfilled.
        selected = usable[:q['minimum_count']]
        if selected:
            return set(selected), dict(name=q['name'], pid=q['pid'],
                                       protected_gpus=selected,
                                       minimum_count=q['minimum_count'],
                                       required_gib=q['required_gib'])
    return set(), None


def older_waiter_reservations(root, current_pid, effective, cooling, proc=Path('/proc')):
    ticks = os.sysconf('SC_CLK_TCK')
    def started(p):
        return float((p/'stat').read_text().split(') ', 1)[1].split()[19]) / ticks
    current_started = started(proc/str(current_pid))
    waiters = []
    for file in (root/'logs').glob('*_queue.json'):
        try:
            q = json.loads(file.read_text()); pid = int(q['queue_pid'])
            if pid == current_pid or q.get('status') not in WAITING:
                continue
            p = proc/str(pid)
            if p.stat().st_uid != os.getuid() or (p/'cwd').resolve() != root.resolve():
                continue
            args = [x.decode() for x in (p/'cmdline').read_bytes().split(b'\0') if x]
            if str(root/'scripts/queue_h3.py') not in args:
                continue
            def arg(flag, default=None):
                return args[args.index(flag)+1] if flag in args else default
            if arg('--name') != q['name'] or q.get('reserved_gpus'):
                continue
            pool = [int(x) for x in arg('--gpus').split(',')]
            count = int(arg('--gpu-count', str(len(pool))))
            minimum = int(arg('--minimum-gpu-count', '2'))
            available = [count]
            if '--allow-ring3-fallback' in args: available.append(3)
            if '--allow-ulysses2-fallback' in args: available.append(2)
            minimum = max(minimum, int(q.get('minimum_gpu_count', 2)))
            available = [n for n in available if n >= minimum]
            if not available: continue
            waiters.append(dict(name=q['name'], pid=pid, started=started(p), pool=pool,
                                required_gib=float(arg('--memory-gib'))+5.5,
                                minimum_count=min(available)))
        except (OSError, ValueError, KeyError, IndexError, json.JSONDecodeError):
            continue
    try: now_seconds = float((proc/'uptime').read_text().split()[0])
    except (OSError, ValueError, IndexError): now_seconds = current_started
    return protected_for_older(waiters, current_started, effective, cooling, now_seconds=now_seconds)
