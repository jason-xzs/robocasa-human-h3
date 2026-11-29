"""Validate review-sheet coverage/files without making a visual decision."""
import json
from pathlib import Path


def complete_sheets(index_path, candidate_sha256, expected_frames, stride=1):
    try:
        index = json.loads(Path(index_path).read_text())
        if (type(expected_frames) is not int or expected_frames <= 0
                or index.get('sha256') != candidate_sha256
                or index.get('decoded_frames') != expected_frames
                or index.get('stride') != stride
                or index.get('all_frames_included') is not (stride == 1)):
            return False
        seen = []
        paths = set()
        for page in index['pages']:
            path = Path(page['path'])
            if path in paths or not path.is_file() or path.stat().st_size == 0:
                return False
            paths.add(path)
            seen.extend(frame['index'] for frame in page['frames'])
        return seen == list(range(0, expected_frames, stride))
    except (OSError, ValueError, KeyError, TypeError):
        return False
