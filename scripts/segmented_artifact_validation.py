"""Select the matching immutable segment policy, without relabeling artifacts."""
from assemble_bottle_segments import validate_derivation as validate_v8
from assemble_bottle_segments import validate_seam_review
from assemble_bottle_segments_v2 import validate_derivation as validate_v9


def validate_derivation(candidate, metadata):
    policy = metadata['job_snapshot'].get('motion_policy')
    assert metadata.get('motion_policy') == policy, 'Top-level and job policy differ'
    if policy == 'fixed_batch_segmented_v1':
        from pathlib import Path
        import sys
        root = str(Path(__file__).resolve().parents[1])
        if root not in sys.path:
            sys.path.insert(0, root)
        from human_video.assembly import validate_derivation as validate_batch
        return validate_batch(candidate, metadata)
    if policy == 'natural_task_v9_rigid_segmented':
        return validate_v9(candidate, metadata)
    assert policy == 'natural_task_v8_segmented', 'Unknown derived-video policy'
    return validate_v8(candidate, metadata)
