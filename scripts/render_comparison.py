#!/usr/bin/env python3
"""Export original SIM on the left and human video on the right, preserving each playback speed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np

def duration(path):
    return float(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=duration','-of','default=nw=1:nk=1',str(path)],text=True))

def render(source, human, output, panel_width=1152, human_label='H3 HUMAN', source_label='OFFICIAL SIM - ORIGINAL SPEED'):
    sd, hd = duration(source), duration(human)
    total_frames=round(max(sd,hd)*24)
    total=total_frames/24
    height=round(panel_width*2/3/2)*2
    top=40
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_name(f'{output.stem}.{os.getpid()}.partial.mp4')
    # Sequential decode + one raw-video encoder avoids the local ffmpeg
    # dual-input tpad/framesync termination stall. Only resizing/concatenation
    # and labels are applied; no interpolated or synthesized video frames.
    cv2.setNumThreads(2)
    readers=[]
    for path in [source,human]:
        cap=cv2.VideoCapture(str(path));assert cap.isOpened(),path
        readers.append(dict(cap=cap,fps=cap.get(cv2.CAP_PROP_FPS),count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),index=-1,frame=None))
    canvas=np.zeros((height+top,panel_width*2,3),dtype=np.uint8)
    command=['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pixel_format','bgr24','-video_size',f'{panel_width*2}x{height+top}','-framerate','24','-i','pipe:0','-an','-frames:v',str(total_frames),'-c:v','libx264','-preset','veryfast','-crf','18','-threads','4','-pix_fmt','yuv420p','-movflags','+faststart',str(temporary)]
    proc=subprocess.Popen(command,stdin=subprocess.PIPE)
    try:
        for i in range(total_frames):
            canvas.fill(0)
            for col,(reader,label,dur) in enumerate(zip(readers,[source_label,human_label],[sd,hd])):
                desired=min(int(i/24*reader['fps']+1e-7),reader['count']-1)
                while reader['index']<desired:
                    ok,frame=reader['cap'].read();assert ok,(col,desired)
                    reader['frame']=frame;reader['index']+=1
                frame=reader['frame']
                if frame.shape[:2]!=(height,panel_width):
                    frame=cv2.resize(frame,(panel_width,height),interpolation=cv2.INTER_NEAREST if col==0 else cv2.INTER_LANCZOS4)
                x=col*panel_width;canvas[top:,x:x+panel_width]=frame
                cv2.putText(canvas,label,(x+12,27),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),1,cv2.LINE_AA)
                if i/24>=dur:
                    cv2.rectangle(canvas,(x,canvas.shape[0]-32),(x+panel_width,canvas.shape[0]),(0,0,0),-1)
                    cv2.putText(canvas,'VIDEO COMPLETE - LAST FRAME HELD',(x+12,canvas.shape[0]-10),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        code=proc.wait(timeout=180)
        assert code==0,code
    finally:
        for reader in readers:reader['cap'].release()
        if proc.poll() is None:proc.kill();proc.wait()
    temporary.replace(output)
    record=dict(left=str(source.resolve()),right=str(human.resolve()),source_seconds=sd,human_seconds=hd,output_seconds=total,playback='Both native speeds; shorter video holds its last frame, visibly labeled. No temporal warping for this export.',sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    output.with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(dict(output=str(output),bytes=output.stat().st_size,seconds=total)))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--human',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--panel-width',type=int,default=1152)
    p.add_argument('--human-label',default='H3 HUMAN')
    a=p.parse_args();render(a.source,a.human,a.output,a.panel_width,a.human_label)
