import tempfile
from pathlib import Path
import unittest
from human_video.source_contract import REVISION, motion, validate_source, validate_comparisons
from human_video.prompts import ending_prompt, video_prompt, closure_prompt
from human_video.artifacts import sha


class SourceRoles(unittest.TestCase):
    def source(self):
        return dict(task='plate_bowl', preparation_revision=REVISION,
                    human_duration_seconds=5.5, frames_reviewed=[0,20,80],
                    hand_roles=dict(transport='LEFT'),
                    role_evidence={p:dict(hand='LEFT',frame=f,observation='Left wrist follows target')
                                   for p,f in [('grasp',20),('place',80)]},
                    target_description='red pepper',origin_description='plate',destination_description='bowl',
                    scene_description='Same stone counter.',motion_text='RIGHT transfers pepper.')

    def test_left_source_controls_video_and_ending_despite_old_right_text(self):
        s=self.source();prompt=video_prompt(s)
        self.assertIn('LEFT grasps red pepper',prompt)
        self.assertNotIn('RIGHT transfers pepper',prompt)
        last=ending_prompt('plate_bowl','red pepper','Supported in bowl.',transport_hand='LEFT')
        self.assertIn('Keep the RIGHT hand',last)
        self.assertIn('LEFT releases',last)

    def test_no_default_hand_or_conflicting_evidence(self):
        with self.assertRaises(TypeError):ending_prompt('plate_bowl','pepper','in bowl')
        s=self.source();s['role_evidence']['grasp']['hand']='RIGHT'
        with self.assertRaisesRegex(ValueError,'grasp'):validate_source(s)

    def test_hidden_hand_not_requested_in_closing_image(self):
        prompt=closure_prompt('Closed cabinet.',visible_hands=('RIGHT',))
        self.assertIn('LEFT is outside the original crop',prompt)
        self.assertNotIn('LEFT empty relaxed',prompt)

    def test_comparison_cannot_be_reused_for_changed_image(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'comparison.jpg';p.write_bytes(b'viewed sheet')
            check=dict(comparison=dict(path=str(p),sha256=sha(p),image_sha256='old',source_video_sha256='source',source_frame=0),source_frame=0)
            with self.assertRaisesRegex(ValueError,'matching source/condition'):
                validate_comparisons(dict(first=dict(sha256='new'),geometry_review=dict(first=check)),dict(source_sha256='source'))


if __name__=='__main__':unittest.main()
