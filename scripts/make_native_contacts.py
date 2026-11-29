#!/usr/bin/env python3
"""Extract selected full-resolution frames; never assign a quality verdict."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
from PIL import Image, ImageDraw


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--frames',type=int,nargs='+',required=True)
    a=p.parse_args(); frames=sorted(set(a.frames))
    if min(frames)<0: raise ValueError('Frame indices start at zero')
    cap=cv2.VideoCapture(str(a.video));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not cap.isOpened() or max(frames)>=count: raise ValueError('Invalid video or frame range')
    a.output.mkdir(parents=True,exist_ok=True);sheets=[]
    for index,frame in enumerate(frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,pixels=cap.read()
        if not ok: raise ValueError(f'Cannot decode frame{frame}')
        im=Image.fromarray(cv2.cvtColor(pixels,cv2.COLOR_BGR2RGB))
        sheet=Image.new('RGB',(im.width,im.height+24),'white');sheet.paste(im,(0,24))
        ImageDraw.Draw(sheet).text((4,4),f'frame {frame}; native pixels',fill='black')
        name=f'frame_{frame:06d}';sheet.save(a.output/(name+'.jpg'),quality=98)
        sheets.append({'name':name,'frames':[frame]})
    cap.release()
    with a.video.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    (a.output/'index.json').write_text(json.dumps({'sha256':digest,'resize':False,'sheets':sheets,
                                                'decision':'pending'},indent=2)+'\n')


if __name__=='__main__': main()
