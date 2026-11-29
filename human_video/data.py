"""Download official episodes and prepare source frames; no quality decisions."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess

from .batches import read, write


def prepare(batch_path, workers=4):
    batch_path = Path(batch_path).resolve()
    root = batch_path.parents[2]
    batch = read(batch_path)

    def one(row):
        folder = batch_path.parent / row['id']
        if row['state'] == 'reused':
            return dict(id=row['id'], state='reused')
        folder.mkdir(parents=True, exist_ok=True)
        try:
            downloads = []
            for rel in row['files']:
                dest = root / 'datasets/gr1' / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    part = dest.with_suffix(dest.suffix + '.partial')
                    subprocess.run(['curl', '-fL', '--retry', '3', '--retry-all-errors',
                                    '--connect-timeout', '20', '--max-time', '180', '-sS',
                                    '--continue-at', '-', '-o', str(part),
                                    f"https://huggingface.co/datasets/{batch['repo']}/resolve/{batch['revision']}/{rel}"],
                                   check=True, capture_output=True)
                    part.replace(dest)
                downloads.append(dict(path=str(dest), sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
            source = folder / 'robot.mp4'
            if not source.exists():
                subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', row['source_video'],
                                '-vf', 'crop=256:170:0:43', '-an', '-c:v', 'libx264', '-crf', '12',
                                '-threads', '2', str(source)], check=True, capture_output=True)
            import cv2
            from PIL import Image, ImageDraw
            cap = cv2.VideoCapture(str(source))
            frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
            if frames <= 0 or fps <= 0:
                raise ValueError('Source video cannot be decoded')
            indices = sorted(set(round(i * (frames - 1) / 11) for i in range(12)))
            sheet = Image.new('RGB', (4 * 512, 3 * 370), '#eeeeee')
            for slot, index in enumerate(indices):
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f'Cannot decode frame {index}')
                im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                im.save(folder / f'source_{index:04d}.png')
                x, y = slot % 4 * 512, slot // 4 * 370
                sheet.paste(im.resize((512, 340)), (x, y + 25))
                ImageDraw.Draw(sheet).text((x + 4, y + 4), f"{row['id']} F{index} {index/fps:.2f}s", fill='black')
            cap.release()
            sheet.save(folder / 'source_overview.jpg', quality=95)
            proof = dict(sample_id=row['id'], downloads=downloads, source_video=str(source),
                         frames=frames, fps=fps, overview_frames=indices,
                         state='needs_source_review', quality_decision=None)
            write(folder / 'source.json', proof)
            return dict(id=row['id'], state='needs_source_review')
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            detail = (exc.stderr.decode(errors='replace')[-600:] if
                      isinstance(exc, subprocess.CalledProcessError) and exc.stderr else str(exc))
            write(folder / 'preparation_error.json', dict(error=detail, quality_decision=None))
            return dict(id=row['id'], state='download_or_decode_error', error=detail)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, batch['rows']))
    write(batch_path.parent / 'preparation.json', rows)
    return rows
