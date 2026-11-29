#!/usr/bin/env python3
"""Flag decode faults and near-total black frames; never judge semantic quality."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

VERSION = 'technical_screen_v1'


def frame_stats(frame):
    # Area downsampling is solely for statistics; the delivered video is untouched.
    small = cv2.resize(frame, (192, 128), interpolation=cv2.INTER_AREA)
    return dict(dark_fraction=float(np.mean(np.max(small, axis=2) <= 12)),
                mean_channel_value=float(np.mean(small)))


def classify(rows):
    # Includes even a single internal frame; normal dark hardware does not cover90%.
    return [r['frame'] for r in rows[1:-1] if r['dark_fraction'] >= .90]


def screen(candidate, output):
    cv2.setNumThreads(1)
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    if output.exists():
        old = json.loads(output.read_text())
        if old.get('candidate_sha256') == digest and old.get('version') == VERSION:
            return old
        raise ValueError('Existing screen is for different bytes/version; preserve it before rerunning')
    cap = cv2.VideoCapture(str(candidate))
    if not cap.isOpened():
        raise ValueError(f'Cannot decode {candidate}')
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
    rows = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rows.append(dict(frame=len(rows), time_seconds=len(rows)/fps, **frame_stats(frame)))
    cap.release()
    black = classify(rows)
    hints = []
    if len(rows) != expected or not rows:
        hints.append('decode_count_mismatch')
    if black:
        hints.append('internal_near_total_black_frames')
    result = dict(version=VERSION, updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  candidate=str(candidate), candidate_sha256=digest, expected_frames=expected,
                  decoded_frames=len(rows), fps=fps, flagged_frames=black, review_hints=hints,
                  dark_pixel_channel_max=12, dark_fraction_threshold=.90, frame_statistics=rows,
                  visual_decision='not_performed',
                  scope='Technical triage only. No hint is not a pass. Cannot detect hand defects, contact failures, object identity changes or all occlusions. No video edits or automatic acceptance/rejection.')
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(output)
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=screen(a.candidate.resolve(),a.output)
    print(json.dumps({k:r[k] for k in ['decoded_frames','review_hints','flagged_frames']}))
