"""Classify reported CUDA failures without querying or changing other processes."""
import re


def gib(value, unit):
    return float(value) / (1024 if unit == 'MiB' else 1)


def physical_shortage(line):
    pattern = r'Tried to allocate ([\d.]+) (GiB|MiB).*?of which ([\d.]+) (GiB|MiB) is free'
    match = re.search(pattern, line)
    if not match:
        return False
    requested, unit, free, free_unit = match.groups()
    requested, free = gib(requested, unit), gib(free, free_unit)
    if free < requested:
        return True
    # CUDA allocation segments/rounding and concurrent allocations can require
    # more device memory than the tensor request. A nearly empty device with
    # ample allocator-cap headroom is not evidence that more ranks are needed.
    # Keep this narrow: require both cap/allocated/cache evidence and <=256 MiB
    # free. CUDA may need a segment larger than the requested tensor; do not
    # compare free bytes to a fixed multiple of tensor size. Large caches
    # remain a fragmentation case.
    cap = re.search(r'([\d.]+) (GiB|MiB) allowed;', line)
    allocated = re.search(r'([\d.]+) (GiB|MiB) is allocated by PyTorch', line)
    cached = re.search(r'([\d.]+) (GiB|MiB) is reserved by PyTorch but unallocated', line)
    if not all([cap, allocated, cached]):
        return False
    cap, allocated, cached = [gib(*m.groups()) for m in (cap, allocated, cached)]
    return (free <= 0.25
            and cached <= 0.25
            and cap - allocated - cached >= requested + 1.0)


def exhausted_physical_gpus(log, selected):
    """Map CUDA-visible indices in physical-exhaustion errors to host GPUs."""
    indices = set()
    for line in log.splitlines():
        if 'CUDA out of memory' not in line:
            continue
        if memory_failure_mode(line) != 'physical_vram_shortage':
            continue
        match = re.search(r'GPU (\d+) has a total capacity', line)
        if match and int(match[1]) < len(selected):
            indices.add(selected[int(match[1])])
    return sorted(indices)


def memory_failure_mode(log):
    if 'below cap + 5 GiB reserve' in log:
        return 'initial_headroom_shortage'
    if re.search(r'Failed to CUDA (?:calloc|malloc) \d+ bytes', log):
        return 'nccl_allocation_shortage'
    if 'CUDA out of memory' not in log:
        return None
    pattern = r'Tried to allocate ([\d.]+) (GiB|MiB).*?of which ([\d.]+) (GiB|MiB) is free'
    matches = re.findall(pattern, log)
    if any(physical_shortage(line) for line in log.splitlines() if 'CUDA out of memory' in line):
        return 'physical_vram_shortage'
    if matches:
        return 'allocator_or_fragmentation_limit'
    return 'unclassified_cuda_oom'
