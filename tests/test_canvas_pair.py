import unittest
from human_video.source_contract import validate_canvas
from human_video.prompts import canvas_closure_prompt, visible_fist_opening_prompt


class CanvasPairTests(unittest.TestCase):
    def inputs(self):
        return dict(first=dict(sha256='first'), last=dict(sha256='last'),
                    canvas_review=dict(decision='pass', first_sha256='first', last_sha256='last',
                                       camera='same crop', stationary_props='cut cucumber unchanged',
                                       target_transition='inside closed drawer', hardware_transition='same bar/posts'),
                    opening_contact_posture=dict(visibility='visible_curled'))

    def test_edited_tail_invalidates_pair_review(self):
        inputs = self.inputs()
        validate_canvas(inputs, dict(task='cup_drawer'))
        inputs['last']['sha256'] = 'revised tail'
        with self.assertRaisesRegex(ValueError, 'same-canvas'):
            validate_canvas(inputs, dict(task='cup_drawer'))

    def test_hidden_fist_cannot_be_claimed_as_visible_constraint(self):
        inputs = self.inputs()
        inputs['opening_contact_posture']['visibility'] = 'outside_source_crop'
        with self.assertRaisesRegex(ValueError, 'visible empty'):
            validate_canvas(inputs, dict(task='bottle_cabinet'))

    def test_furniture_uses_human_canvas_and_separate_source_hand_roles(self):
        text = canvas_closure_prompt('cup_drawer', 'green cup', 'Same silver bar.',
                                     transport_hand='RIGHT', closing_hand='LEFT')
        self.assertIn('Edit Image 1, the approved HUMAN OPENING', text)
        self.assertIn('RIGHT is empty and withdrawn', text)
        self.assertIn('LEFT remains the SAME EMPTY FIST', text)
        with self.assertRaises(ValueError):
            canvas_closure_prompt('cup_drawer', 'cup', '', transport_hand='LEFT', closing_hand='LEFT')

    def test_visible_resting_hand_does_not_request_camera_change_or_early_contact(self):
        text = visible_fist_opening_prompt('Brown cabinet.', 'LEFT empty.')
        self.assertIn('no early task contact', text)
        self.assertIn('Do not widen or move the camera', text)


if __name__ == '__main__':
    unittest.main()
