#!/usr/bin/env python3
"""Run the frozen queue with explicit, process-local sustained VRAM admission.

--queue-path stays in /proc/cmdline so existing project ownership/accounting
can verify the exact frozen queue path. No frozen source is edited. The only
injected dependency is reserved_growth; inference/model settings are unchanged.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys

from stable_vram_admission import StableWindow
import project_gpu_reservations

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--queue-path',type=Path,required=True)
p.add_argument('--policy',type=Path,required=True)
p.add_argument('queue_args',nargs=argparse.REMAINDER)
a=p.parse_args();policy=json.loads(a.policy.read_text())
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
assert str(a.queue_path.resolve())==policy['queue_path']
assert sha(a.queue_path)==policy['queue_sha256']
for item in policy['dependencies']:
    assert sha(item['path'])==item['sha256']
args=a.queue_args
if args and args[0]=='--':args=args[1:]
value=lambda key:args[args.index(key)+1]
cap=float(value('--memory-gib'));pool=[int(g) for g in value('--gpus').split(',')]
assert cap==policy['memory_cap_gib']
assert int(value('--retry-oom'))<=policy['maximum_retry_oom']
window=StableWindow(policy['stable_seconds'],policy['maximum_sample_gap_seconds'])
original=project_gpu_reservations.reserved_growth

def guarded(root,enforce_host_capacity=True):
    growth,details=original(root,enforce_host_capacity)
    return window.filter_growth(growth,details,pool,cap,policy['extra_headroom_gib'])

project_gpu_reservations.reserved_growth=guarded
sys.argv=[str(a.queue_path.resolve()),*args]
runpy.run_path(str(a.queue_path),run_name='__main__')
