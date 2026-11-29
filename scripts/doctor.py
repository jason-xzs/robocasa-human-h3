#!/usr/bin/env python3
"""Check installation without loading H3 weights or allocating an inference job."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inference', action='store_true', help='Also import the GPU inference dependencies')
    args = parser.parse_args()
    failures=[]
    for command in ('ffmpeg','ffprobe','curl'):
        if not shutil.which(command): failures.append('Missing executable: '+command)
    third = ROOT/'third_party/VideoX-Fun'
    for entry in json.loads((third/'SOURCE.json').read_text())['files']:
        p=third/entry['path']
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=entry['sha256']:
            failures.append('Changed/missing H3 backend file: '+entry['path'])
    modules=['numpy','PIL','cv2','pyarrow']
    if args.inference:
        sys.path.insert(0,str(third))
        modules += ['torch','torchvision','transformers','diffusers','accelerate',
                    'flash_attn_interface','xfuser','yunchang','videox_fun.models','videox_fun.pipeline']
    for name in modules:
        try: importlib.import_module(name)
        except Exception as exc: failures.append(f'{name}: {type(exc).__name__}: {exc}')
    if args.inference and not failures:
        import torch
        if not torch.cuda.is_available(): failures.append('CUDA is unavailable in this process')
    print(json.dumps({'python':sys.executable,'root':str(ROOT),'checks':'inference' if args.inference else 'source_and_media',
                      'errors':failures,'weights_loaded':False},ensure_ascii=False,indent=2))
    raise SystemExit(bool(failures))


if __name__=='__main__': main()
