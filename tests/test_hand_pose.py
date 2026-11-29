import unittest
from human_video.hand_pose import thumb_direction, describe


class AnatomicalOrientation(unittest.TestCase):
    def test_palmar_reference_and_its_half_turn(self):
        # Published right palmar anatomy: fingers down, thumb image-left.
        self.assertEqual(thumb_direction('right','palmar','down'),'left')
        self.assertEqual(thumb_direction('right','palmar','up'),'right')

    def test_dorsal_pose_is_not_reused_for_palmar(self):
        self.assertEqual(thumb_direction('right','dorsal'),'left')
        self.assertEqual(thumb_direction('left','dorsal'),'right')
        self.assertEqual(thumb_direction('left','palmar'),'left')

    def test_rotated_closing_hand(self):
        self.assertEqual(thumb_direction('right','dorsal','left'),'down')
        self.assertEqual(thumb_direction('right','palmar','left'),'up')
        self.assertIn('image-DOWN',describe('right','dorsal','left'))

    def test_unknown_surface_never_guesses(self):
        with self.assertRaises(ValueError):thumb_direction('right','uncertain')
