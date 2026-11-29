#!/usr/bin/env python3
"""Extract timestamped review sheets; sheets do not constitute a quality decision."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageOps

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--video', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--stride', type=int, default=1)
p.add_argument('--width', type=int, default=512)
p.add_argument('--columns', type=int, default=4)
p.add_argument('--rows', type=int, default=4)
a = p.parse_args()
assert min(a.stride, a.width, a.columns, a.rows) > 0
a.output.mkdir(parents=True, exist_ok=True)
cap = cv2.VideoCapture(str(a.video))
if not cap.isOpened(): raise ValueError(a.video)
fps = cap.get(cv2.CAP_PROP_FPS)
width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cell_height = round(height * a.width / width) + 24
per_sheet = a.columns * a.rows
index = 0
selected = 0
sheet = None
pages = []
while True:
    ok, frame = cap.read()
    if not ok: break
    if index % a.stride == 0:
        if selected % per_sheet == 0:
            if sheet is not None: sheet.save(path, quality=95)
            path = a.output / f'frames_{selected // per_sheet:03d}.jpg'
            pages.append({'path': str(path), 'frames': []})
            sheet = Image.new('RGB', (a.width * a.columns, cell_height * a.rows), '#eeeeee')
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image = ImageOps.contain(image, (a.width, cell_height - 24))
        slot = selected % per_sheet
        x, y = slot % a.columns * a.width, slot // a.columns * cell_height
        sheet.paste(image, (x, y))
        ImageDraw.Draw(sheet).text((x + 4, y + cell_height - 20), f'frame {index} | {index/fps:.3f}s', fill='black')
        pages[-1]['frames'].append({'index': index, 'time_seconds': index / fps})
        selected += 1
    index += 1
cap.release()
if sheet is not None: sheet.save(path, quality=95)
report = dict(video=str(a.video.resolve()), sha256=hashlib.sha256(a.video.read_bytes()).hexdigest(),
              decoded_frames=index, fps=fps, width=width, height=height, stride=a.stride,
              all_frames_included=a.stride == 1, pages=pages, review_decision='pending')
(a.output / 'index.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({'frames': index, 'sheets': len(pages), 'output': str(a.output)}))
