"""Create source/condition inspection sheets, never modify conditioning images."""
import argparse
from pathlib import Path
from .artifacts import sha
from .batches import write


def comparison(video, frame, condition, output):
    import cv2
    from PIL import Image, ImageDraw
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, pixels = cap.read()
    cap.release()
    if not ok:
        raise ValueError('Cannot decode requested source frame')
    source = Image.fromarray(cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB))
    human = Image.open(condition).convert('RGB')
    sheet = Image.new('RGB', (1536, 552), '#eeeeee')
    # Equal displayed field of view; originals and inference inputs stay untouched.
    for x, im, label in [(0, source, f'ROBOT frame {frame}'), (768, human, 'HUMAN CONDITION')]:
        sheet.paste(im.resize((768, 510)), (x, 32))
        ImageDraw.Draw(sheet).text((x + 8, 8), label, fill='black')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=95)
    record = dict(path=str(output.resolve()), sha256=sha(output), source_frame=frame,
                  source_video_sha256=sha(video), image_sha256=sha(condition),
                  source_dimensions=list(source.size), condition_dimensions=list(human.size),
                  quality_decision=None)
    write(output.with_suffix('.json'), record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', type=Path, required=True)
    p.add_argument('--frame', type=int, required=True)
    p.add_argument('--condition', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    comparison(a.video, a.frame, a.condition, a.output)


if __name__ == '__main__':
    main()
