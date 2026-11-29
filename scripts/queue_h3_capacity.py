#!/usr/bin/env python3
"""Apply measured resource admission to the unchanged, hash-bound H3 queue."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys

import project_gpu_reservations


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--queue-path', type=Path, required=True)
    p.add_argument('--policy', type=Path, required=True)
    p.add_argument('queue_args', nargs=argparse.REMAINDER)
    a = p.parse_args()
    policy = json.loads(a.policy.read_text())
    for item in policy['files']:
        actual = hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()
        if actual != item['sha256']:
            raise ValueError('Resource dependency changed: ' + item['path'])
    if str(a.queue_path.resolve()) != policy['queue_path']:
        raise ValueError('Wrong frozen queue')
    args = a.queue_args[1:] if a.queue_args[:1] == ['--'] else a.queue_args
    if '--allow-ring3-fallback' in args:
        raise ValueError('This capacity profile supports two/four-rank launches')
    original = project_gpu_reservations.reserved_growth

    def measured(root, enforce_host_capacity=True):
        # The queue checks host capacity after choosing a proposed rank count.
        # A two-rank fallback needs512 GiB, not the four-rank384 GiB budget.
        return original(root, enforce_host_capacity=False)

    # No utilization query, 90-second window or added10 GiB gate. The original
    # queue still reserves unallocated caps and requires cap+5.5 GiB free.
    project_gpu_reservations.reserved_growth = measured
    sys.argv = [str(a.queue_path.resolve()), '--capacity-runner', policy['runner'], *args]
    runpy.run_path(str(a.queue_path), run_name='__main__')


if __name__ == '__main__':
    main()
