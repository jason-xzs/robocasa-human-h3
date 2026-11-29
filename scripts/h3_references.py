"""Build only the references used by the selected Ref2VA conditioning mode."""
import hashlib
import math
from pathlib import Path

import numpy as np


def build_references(job, frames, video_type, image_type):
    mode = job.get('reference_mode', 'video_image')
    if mode in ('image_only', 'event_images'):
        refs = [image_type.from_file(job['human_first_frame'])]
        for event in job.get('event_images', []):
            if hashlib.sha256(Path(event['path']).read_bytes()).hexdigest() != event['sha256']:
                raise ValueError('Frozen event image changed')
            refs.append(image_type.from_file(event['path']))
        return refs, 0
    if mode != 'video_image':
        raise ValueError(f'Unknown reference mode: {mode}')

    video = video_type.from_file(job['source_video'])
    # Preserve legacy video timing and completed-final-state hold exactly.
    slots = np.floor(np.arange(len(video.frames))*24/video.fps+0.5).astype(np.int64)
    source = np.repeat(video.frames,
                       np.diff(slots, append=math.floor(len(video.frames)*24/video.fps+0.5)), axis=0)
    held_frames = frames-len(source)
    if held_frames < 0:
        raise ValueError('Target would truncate the source demonstration')
    if held_frames:
        source = np.concatenate([source, np.repeat(source[-1:], held_frames, axis=0)])
    return [video_type(frames=source, fps=24), image_type.from_file(job['human_first_frame'])], held_frames
