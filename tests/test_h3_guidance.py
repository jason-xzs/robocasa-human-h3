import hashlib
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from h3_guidance import guidance_options, request_signature
from human_video.prompts import video_prompt
from human_video.source_contract import CANVAS_REVISION, CONTACT_CFG_REVISION


class GuidanceTests(unittest.TestCase):
    def test_legacy_checkpoint_keeps_its_signature(self):
        request = dict(prompt='supported placement', seed=20261026, steps=50)
        expected = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        self.assertEqual(request_signature(request, guidance_options({})), expected)

    def test_changed_guidance_or_negative_cannot_resume_old_latents(self):
        request = dict(prompt='push with curled finger backs', seed=20261026)
        options = [guidance_options(j) for j in ({},
            dict(guidance_scale=1.5, negative_prompt='handle grasp'),
            dict(guidance_scale=2, negative_prompt='handle grasp'),
            dict(guidance_scale=1.5, negative_prompt='hand penetration'))]
        self.assertEqual(len({request_signature(request, o) for o in options}), 4)

    def test_ignored_negative_and_invalid_guidance_are_rejected(self):
        for job in (dict(negative_prompt='grasp'), dict(guidance_scale=float('nan')),
                    dict(guidance_scale=0), dict(guidance_scale=4),
                    dict(guidance_scale=1.5, negative_prompt=[])):
            with self.assertRaises(ValueError):
                guidance_options(job)

    def test_food_prompt_is_unchanged_in_new_revision(self):
        for task in ('plate_bowl', 'tray_plate'):
            source = dict(task=task, preparation_revision=CANVAS_REVISION,
                human_duration_seconds=5.5, frames_reviewed=[0,20,80],
                hand_roles=dict(transport='LEFT'),
                role_evidence={p:dict(hand='LEFT', frame=f, observation='Left carries target')
                               for p,f in [('grasp',20),('place',80)]},
                target_description='red pepper',origin_description='plate',
                destination_description='bowl', scene_description='Stone counter.')
            self.assertEqual(video_prompt(source),
                             video_prompt(dict(source, preparation_revision=CONTACT_CFG_REVISION)))


if __name__ == '__main__':
    unittest.main()
