"""Account for unallocated GPU caps of this project's live queues only."""
import json
from pathlib import Path
import subprocess
import sys

def reserved_growth(root, enforce_host_capacity=True):
    # queue_h3 calls here under its scheduler lock before reserving a GPU group.
    # Keep the frozen runner/queue unchanged; this is an admission-only guard.
    if enforce_host_capacity:
        from host_memory_admission import require_capacity
        # Reserve the requested maximum group, including queues with fallbacks.
        ranks = int(sys.argv[sys.argv.index('--gpu-count')+1]) if '--gpu-count' in sys.argv else 2
        require_capacity(root, requested_ranks=ranks)
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader,nounits'],text=True,timeout=20)
    uuids={r.split(',')[1].strip():int(r.split(',')[0]) for r in rows.strip().splitlines()}
    rows=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=20)
    used={}
    for r in rows.strip().splitlines():
        fields=[x.strip() for x in r.split(',')]
        if len(fields)==3 and fields[0].isdigit() and fields[1] in uuids:
            try:used[(int(fields[0]),uuids[fields[1]])]=float(fields[2])/1024
            except ValueError:pass
    rows=subprocess.check_output(['ps','-eo','pid=,ppid='],text=True,timeout=20)
    parents={int(p):int(q) for p,q in (r.split() for r in rows.splitlines())}
    def under(pid,ancestor):
        for _ in range(12):
            if pid==ancestor:return True
            pid=parents.get(pid,0)
            if pid<=1:return False
        return False
    growth={i:0.0 for i in uuids.values()};details=[]
    for path in (root/'logs').glob('*_queue.json'):
        try:
            q=json.loads(path.read_text());pid=q['queue_pid']
            cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
            if q.get('name','') not in cmd or 'queue_h3.py' not in cmd:continue
            if q['status'] not in ['running','resource_reserved']:continue
            command=q.get('command',[])
            cap=q.get('memory_gib')
            if cap is None:cap=float(command[command.index('--memory-gib')+1])
            child=q.get('child_pid')
            if q['status']=='running' and not Path(f'/proc/{child}').exists():continue
            for gpu in q['gpus']:
                allocated=sum(v for (p,g),v in used.items() if g==gpu and child and under(p,child))
                # The PyTorch cap excludes the CUDA context/NCCL workspace.
                remaining=max(0.0,cap+3.0-allocated)
                growth[gpu]+=remaining
                details.append({'queue':q['name'],'gpu':gpu,'cap_gib':cap,'allocated_gib':allocated,'reserved_growth_gib':remaining})
        except (OSError,ValueError,KeyError,json.JSONDecodeError):continue
    return growth,details
