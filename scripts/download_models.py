#!/usr/bin/env python3
"""Fetch only the published FL2VA manifest; check exact sizes and SHA256."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='Without this flag, verify existing files only')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    files = json.loads((ROOT/'config/model_files.json').read_text())['files']
    def one(row):
        relative = Path(row['Path'])
        if relative.is_absolute() or '..' in relative.parts or relative.parts[0] != 'FL2VA':
            raise ValueError('Unsafe model path')
        path = ROOT/'checkpoints/MiniMax-H3'/relative
        if path.exists():
            if path.stat().st_size != row['Size'] or sha(path) != row['Sha256']:
                raise ValueError(f'Existing checkpoint differs; inspect before replacing: {path}')
            return {'file':str(relative), 'status':'verified'}
        if not args.download:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name+'.partial')
        url = 'https://modelscope.cn/models/MiniMax/MiniMax-H3/resolve/master/'+quote(str(relative),safe='/')
        subprocess.run(['curl','-fL','--retry','4','--retry-all-errors','--connect-timeout','30',
                        '--continue-at','-','-sS','-o',str(partial),url],check=True)
        if partial.stat().st_size != row['Size'] or sha(partial) != row['Sha256']:
            raise ValueError(f'Download does not match recorded weights: {partial}')
        partial.replace(path)
        return {'file':str(relative), 'status':'downloaded_and_verified'}
    with ThreadPoolExecutor(max_workers=max(1,args.workers)) as pool:
        for result in pool.map(one,files): print(json.dumps(result),flush=True)


if __name__ == '__main__': main()
