"""Guard final video paths against partial-file skips and changed-request overwrites."""
import json
from pathlib import Path
import subprocess
import time

def prepare_output(output,signature,frames,width,height):
    output=Path(output)
    if not output.exists():return dict(state='new')
    try:existing=json.loads(output.with_suffix('.json').read_text())
    except (FileNotFoundError,json.JSONDecodeError):existing={}
    if 'elapsed_seconds' in existing:
        if existing.get('request_signature')!=signature:
            raise ValueError('Completed output belongs to another request; use a new candidate tag')
        stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
            '-show_entries','stream=nb_frames,width,height','-of','json',str(output)],text=True))['streams'][0]
        if int(stream['nb_frames'])!=frames or stream['width']!=width or stream['height']!=height:
            raise ValueError('Completed output probe does not match metadata')
        return dict(state='skip_verified')
    incomplete=output.with_name(f'{output.stem}.incomplete_{time.time_ns()}.mp4')
    output.replace(incomplete)
    if output.with_suffix('.json').exists():output.with_suffix('.json').replace(incomplete.with_suffix('.json'))
    return dict(state='new',archived_incomplete=str(incomplete))
