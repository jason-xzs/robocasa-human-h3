"""Opt-in sustained VRAM admission, without allocating or signalling processes."""
import subprocess
import time

class StableWindow:
    def __init__(self, seconds=90, max_gap=45):
        self.seconds=seconds
        self.max_gap=max_gap
        self.seen={}

    def update(self, now, effective, required):
        ready=[]
        for gpu, free in effective.items():
            prior=self.seen.get(gpu)
            if free < required:
                self.seen.pop(gpu,None)
                continue
            start=prior[0] if prior and 0 <= now-prior[1] <= self.max_gap else now
            self.seen[gpu]=(start,now)
            if now-start >= self.seconds:
                ready.append(gpu)
        self.seen={g:v for g,v in self.seen.items() if g in effective}
        return ready

    def filter_growth(self, growth, details, pool, cap, margin):
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True,timeout=20)
        free={int(a):float(b)/1024 for a,b in (line.split(',') for line in raw.strip().splitlines())}
        effective={g:free[g]-growth.get(g,0) for g in pool}
        ready=set(self.update(time.monotonic(),effective,cap+margin))
        filtered=dict(growth)
        # The original queue still performs leases, fairness and host admission.
        # Suppress unstable GPUs from its unchanged eligibility calculation.
        for gpu in set(pool)-ready:
            filtered[gpu]=max(filtered.get(gpu,0),free[gpu]+1)
        return filtered,details+[dict(admission_policy='stable_vram_v1',stable_seconds=self.seconds,
                                     required_effective_gib=cap+margin,stable_gpus=sorted(ready),
                                     effective_free_gib=effective)]
