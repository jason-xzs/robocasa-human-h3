#!/usr/bin/env python3
"""Fetch the official GR1 subset with pinned provenance and resumable curl."""
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REPO = 'nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim'
REV = 'ea7ac0b68f87da62f1e726771bba0fe74300802f'
TASKS = {
    'bottle_cabinet': 'gr1_unified.PnPBottleToCabinetClose_GR1ArmsAndWaistFourierHands_1000',
    'cup_drawer': 'gr1_unified.PnPCupToDrawerClose_GR1ArmsAndWaistFourierHands_1000',
    'plate_bowl': 'gr1_unified.PosttrainPnPNovelFromPlateToBowlSplitA_GR1ArmsAndWaistFourierHands_1000',
    'tray_plate': 'gr1_unified.PosttrainPnPNovelFromTrayToPlateSplitA_GR1ArmsAndWaistFourierHands_1000',
}
DEST = ROOT / 'datasets/gr1'

def fetch(rel):
    dest = DEST / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        part = dest.with_name(dest.name + '.partial')
        subprocess.run(['curl', '-L', '--fail', '--retry', '3', '--retry-all-errors', '--continue-at', '-', '--connect-timeout', '30',
                        '--max-time', '240', '-sS', '-o', str(part),
                        f'https://huggingface.co/datasets/{REPO}/resolve/{REV}/{rel}'], check=True)
        part.rename(dest)
    print(json.dumps({'file': str(dest.relative_to(ROOT)), 'bytes': dest.stat().st_size,
                      'sha256': hashlib.sha256(dest.read_bytes()).hexdigest()}), flush=True)
    return dest

def main():
    records = []
    with cf.ThreadPoolExecutor(max_workers=5) as ex:
        rels = [f'{folder}/meta/{name}' for folder in TASKS.values()
                for name in ['info.json', 'modality.json', 'tasks.jsonl', 'episodes.jsonl', 'stats.json']]
        for p in ex.map(fetch, rels):
            records.append(str(p.relative_to(DEST)))
    (DEST / 'provenance.json').write_text(json.dumps({'repo': REPO, 'revision': REV,
        'tasks': TASKS, 'files': records}, indent=2) + '\n')

if __name__ == '__main__':
    main()
