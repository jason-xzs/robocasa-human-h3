#!/usr/bin/env python3
"""Inspect staged Git blobs for large artifacts and likely credentials before push."""
import json
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[1]
BLOCKED_ROOTS={'runs','logs','datasets','checkpoints','models','outputs','inputs','deliveries',
               'archive','references','.cache','.venv','.venv-h3'}
BLOCKED_SUFFIXES={'.mp4','.mov','.png','.jpg','.jpeg','.webp','.pt','.pth','.bin','.safetensors',
                  '.ckpt','.parquet','.whl','.log','.zip','.tar','.npy','.npz'}
SECRET_PATTERNS=[re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
                 re.compile(rb'\bgh[pousr]_[A-Za-z0-9]{30,}\b'),
                 re.compile(rb'\bgithub_pat_[A-Za-z0-9_]{40,}\b'),
                 re.compile(rb'\bsk-(?:proj-)?[A-Za-z0-9_-]{32,}\b'),
                 re.compile(rb'\bAKIA[0-9A-Z]{16}\b')]


def main():
    names=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    errors=[];total=0;largest=[]
    for name in filter(None,names):
        p=Path(name)
        if p.parts[0] in BLOCKED_ROOTS or p.suffix in BLOCKED_SUFFIXES or p.name.startswith('.env'):
            errors.append({'path':name,'error':'runtime/media/secret file'})
        content=subprocess.check_output(['git','show',':'+name],cwd=ROOT)
        total+=len(content);largest.append((len(content),name))
        if len(content)>2*1024*1024:errors.append({'path':name,'error':'larger than 2MiB'})
        if any(pattern.search(content) for pattern in SECRET_PATTERNS):
            errors.append({'path':name,'error':'possible credential; value suppressed'})
        if re.search(rb'/data/[A-Za-z0-9_]+/robocasa_human_h3', content):
            errors.append({'path':name,'error':'old server absolute path'})
    print(json.dumps({'files':len(largest),'bytes':total,'largest':sorted(largest,reverse=True)[:5],
                      'errors':errors},indent=2))
    raise SystemExit(bool(errors))


if __name__=='__main__':main()
