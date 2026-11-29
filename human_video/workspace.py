"""Initialize a clean checkout and record portable, per-machine batch settings."""
import datetime as dt
import hashlib
from pathlib import Path
from .batches import TASKS, read, write


def initialize(root):
    root = Path(root).resolve()
    for name in ('runs', 'logs', 'outputs', 'datasets/gr1', 'checkpoints/MiniMax-H3', 'references'):
        (root/name).mkdir(parents=True, exist_ok=True)
    inventory = root/read(root/'config/pipeline.json')['accepted_inventory']
    if not inventory.exists():
        write(inventory, dict(selected=[], unique_episodes=0, counts={t:0 for t in TASKS}))
    return dict(root=str(root), inventory=str(inventory), preserved_existing=True)


def freeze_batch(root, batch_path, gpu_string, ranks=4):
    root, batch_path = Path(root).resolve(), Path(batch_path).resolve()
    if ranks not in (2, 4):
        raise ValueError('Only two- and four-rank profiles have been measured')
    gpus = [int(x.strip()) for x in gpu_string.split(',')]
    if len(set(gpus)) != len(gpus) or min(gpus) < 0 or len(gpus) < ranks:
        raise ValueError('Use distinct nonnegative physical GPU indices, at least as many as ranks')
    batch = read(batch_path)
    if batch_path.parent.parent != root/'runs':
        raise ValueError('Use runs/<batch-name>/batch.json inside this checkout')
    policy_path = batch_path.parent/'resources_capacity.json'
    frozen_path = batch_path.parent/'frozen_pipeline.json'
    if policy_path.exists() or frozen_path.exists():
        raise ValueError('Batch already frozen; never overwrite its source or resource settings')
    initialize(root)
    sources = sorted({p for folder in ('human_video','scripts','third_party/VideoX-Fun')
                      for p in (root/folder).rglob('*.py')} |
                     {root/'config'/name for name in ('pipeline.json','acceptance.json','acceptance_current.json')})
    files = [dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources]
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    write(frozen_path, dict(frozen_utc=now, recipe=batch['recipe'], files=files))
    write(policy_path, dict(policy='memory_capacity_v2_actual_rank_count', created_utc=now,
                           files=files, queue_path=str(root/'scripts/queue_h3.py'),
                           runner=str(root/'scripts/run_h3_keyframe_sp.py'), gpu_pool=gpus,
                           preferred_ranks=ranks, gpu_memory_cap_gib=28,
                           utilization_filter=False, hard_job_count_limit=None,
                           host_headroom_gib=128, new_four_rank_cold_reserve_gib=384,
                           new_two_rank_cold_reserve_gib=512, automatic_chat=False))
    return dict(frozen=str(frozen_path), resources=str(policy_path), files=len(files), gpus=gpus)
