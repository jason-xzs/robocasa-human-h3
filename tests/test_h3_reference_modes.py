"""Robot video length/pixels must not gate image-reference inference."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from h3_references import build_references


class Image:
    @staticmethod
    def from_file(path):
        return ('image', path)


class ForbiddenVideo:
    @staticmethod
    def from_file(path):
        raise AssertionError('Image mode decoded unused robot video')


class Video:
    def __init__(self, frames, fps):
        self.frames, self.fps = frames, fps

    @classmethod
    def from_file(cls, path):
        return cls(np.arange(3).reshape(3, 1, 1, 1), 20)


class ReferenceModeTests(unittest.TestCase):
    def test_image_only_does_not_decode_or_compare_source_length(self):
        job = dict(reference_mode='image_only', source_video='unused_long_source.mp4', human_first_frame='first.png')
        self.assertEqual(build_references(job, 209, ForbiddenVideo, Image), ([('image', 'first.png')], 0))

    def test_event_images_keep_order_and_verify_hashes_without_video(self):
        with tempfile.TemporaryDirectory(prefix='h3_reference_test_') as temp:
            path = Path(temp)/'middle.png'; path.write_bytes(b'middle fixture')
            job = dict(reference_mode='event_images', human_first_frame='first.png',
                       event_images=[dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())])
            self.assertEqual(build_references(job, 209, ForbiddenVideo, Image),
                             ([('image', 'first.png'), ('image', str(path))], 0))
            path.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Frozen event image'):
                build_references(job, 209, ForbiddenVideo, Image)

    def test_legacy_video_resampling_and_hold_are_unchanged(self):
        refs, hold = build_references(dict(source_video='source.mp4', human_first_frame='first.png'), 7, Video, Image)
        np.testing.assert_array_equal(refs[0].frames[:, 0, 0, 0], [0, 1, 2, 2, 2, 2, 2])
        self.assertEqual((hold, refs[0].fps, refs[1]), (3, 24, ('image', 'first.png')))

    def test_video_mode_still_rejects_real_truncation(self):
        with self.assertRaisesRegex(ValueError, 'truncate'):
            build_references(dict(source_video='source.mp4', human_first_frame='first.png'), 2, Video, Image)

    def test_unknown_mode_rejected_before_decoding(self):
        with self.assertRaisesRegex(ValueError, 'Unknown reference mode'):
            build_references(dict(reference_mode='invalid'), 209, ForbiddenVideo, Image)


if __name__ == '__main__':
    unittest.main()
