"""Adapter to the pinned inference/review backend during pipeline migration.

Only modules named here are exposed. No model load occurs when importing the
package. The frozen experiment binds backend source hashes separately.
"""

import importlib
from pathlib import Path
import sys

# A frozen copy may live below experiments/<round>/code/human_video. Resolve
# the real project by its acceptance schema instead of assuming one depth.
ROOT = next(parent for parent in Path(__file__).resolve().parents
            if (parent / "config/acceptance.json").is_file())
_ALLOWED = {"run_batch_round", "prepare_batch_round", "record_bottle_resource_segment_v1",
            "export_paired_episodes", "prepare_complete_prefix", "record_visual_review", "record_derived_visual_review"}


def module(name):
    if name not in _ALLOWED:
        raise ValueError("Unknown backend module")
    scripts = str(ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    return importlib.import_module(name)
