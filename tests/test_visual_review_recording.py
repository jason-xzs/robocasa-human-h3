import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import record_visual_review as record


class VisualReviewRecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        # The isolated two-check fixture must not read this machine's live
        # nineteen-check policy/revocations through batch_pipeline.ROOT.
        self.policy_root = patch('batch_pipeline.ROOT', self.root)
        self.policy_root.start(); self.addCleanup(self.policy_root.stop)
        self.video = self.root/'candidate.mp4'; self.video.write_bytes(b'video')
        self.source = self.root/'source.mp4'; self.source.write_bytes(b'source')
        self.folder = self.root/'outputs/reviews/sample/candidate'; self.folder.mkdir(parents=True)
        self.schema = dict(policy_version='test', checks=['anatomy', 'task'],
                           evidence_required=['source_time_seconds', 'human_time_seconds', 'observation'],
                           decision_values=['pending', 'pass', 'reject', 'uncertain'])
        (self.root/'config').mkdir()
        self.write(self.root/'config/acceptance.json', self.schema)
        self.write(self.video.with_suffix('.json'), dict(sample_id='sample', frames=2, fps=24,
                   width=1152, height=768, steps=50, elapsed_seconds=10, quantization=None,
                   checkpoint_precision='original mixed BF16/FP32',
                   job_snapshot=dict(id='sample', source_review_video=str(self.source),
                                     input_sha256=dict(source=record.sha(self.source)))))
        (self.folder/'all_frames').mkdir(); (self.folder/'native_contacts').mkdir()
        page = self.folder/'all_frames/page.jpg'; page.write_bytes(b'fixture image')
        self.write(self.folder/'all_frames/index.json', dict(sha256=record.sha(self.video),
                   decoded_frames=2, stride=1, all_frames_included=True,
                   pages=[dict(path=str(page), frames=[dict(index=0), dict(index=1)])]))
        self.write(self.folder/'native_contacts/index.json', dict(sha256=record.sha(self.video),
                   resize=False, sheets=[dict(name='contact', frames=[0, 1])]))
        (self.folder/'native_contacts/contact.jpg').write_bytes(b'fixture contact')
        evidence = dict(source_time_seconds=[0, .05], human_time_seconds=[0, .05],
                        observation='Explicit reviewer observation')
        self.review = dict(sample_id='sample', candidate_sha256=record.sha(self.video),
                    policy_version='test', decision='pass', reviewer='fixture reviewer',
                    reviewed_utc='2026-10-29T23:50:00+00:00', review_scope='fixture scope',
                    checks={k:dict(decision='pass', evidence=[copy.deepcopy(evidence)])
                            for k in self.schema['checks']}, failure_codes=[],
                    review_artifacts=[str(self.folder/'all_frames/index.json'),
                                      str(self.folder/'native_contacts/index.json')],
                    zero_wam_reference=dict(video=str(self.source), sha256=record.sha(self.source),
                                            evidence=str(page)))
        self.patch = patch.object(record, 'video_info', return_value=dict(
            frames=2, fps=24, duration=2/24, width=1152, height=768))
        self.patch.start(); self.addCleanup(self.patch.stop)

    def write(self, path, value):
        path.write_text(json.dumps(value))

    def check(self):
        return record.validate(self.review, self.video, self.folder, self.schema)

    def test_timestamp_copied_from_longer_source_is_rejected(self):
        self.review['checks']['task']['evidence'][0]['source_time_seconds'] = [0, 13.9]
        with self.assertRaisesRegex(ValueError, 'actual video duration'):
            self.check()

    def test_source_only_observation_needs_no_human_timestamp(self):
        self.schema['checks'].append('source_task_success')
        self.review['checks']['source_task_success'] = dict(decision='pass', evidence=[dict(
            source_time_seconds=[0, .05], human_time_seconds=None,
            observation='Observed supported endpoint in source, no claim about human')])
        self.assertFalse(self.check()['automatic_visual_acceptance'])

    def test_pending_anatomy_cannot_be_recorded_as_pass(self):
        self.review['checks']['anatomy'] = dict(decision='pending', evidence=[])
        with self.assertRaisesRegex(ValueError, 'Incomplete PASS'):
            self.check()

    def test_missing_native_page_cannot_be_pass(self):
        (self.folder/'native_contacts/contact.jpg').unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            self.check()

    def test_changed_candidate_or_source_is_rejected(self):
        self.video.write_bytes(b'changed candidate')
        with self.assertRaisesRegex(ValueError, 'Candidate hash'):
            self.check()
        self.video.write_bytes(b'video'); self.source.write_bytes(b'changed source')
        with self.assertRaisesRegex(ValueError, 'Changed source'):
            self.check()

    def test_early_observed_rejection_keeps_unseen_checks_pending(self):
        self.review.update(decision='reject', failure_codes=['extra_digit'])
        self.review['checks']['anatomy']['decision'] = 'reject'
        self.review['checks']['task'] = dict(decision='pending', evidence=[])
        proof = self.check()
        self.assertFalse(proof['automatic_visual_acceptance'])
        self.assertEqual(self.review['checks']['task']['decision'], 'pending')

    def test_commit_preserves_submission_and_forbids_terminal_overwrite(self):
        draft = self.root/'draft.json'; self.write(draft, self.review)
        output = self.folder/'acceptance.json'
        pending = dict(decision='pending', candidate_sha256=record.sha(self.video))
        self.write(output, pending); prior_bytes = output.read_bytes()
        with patch.object(record, 'ROOT', self.root):
            result = record.record(draft, self.video)
            self.assertFalse(result['committed'])
            self.assertEqual(output.read_bytes(), prior_bytes)
            self.assertTrue(record.record(draft, self.video, commit=True)['committed'])
            stored = record.read(output)
            archive = Path(stored['recording_proof']['submission'])
            self.assertEqual(archive.read_bytes(), draft.read_bytes())
            backup = list(self.folder.glob('acceptance_before_visual_*.json'))
            self.assertEqual(backup[0].read_bytes(), prior_bytes)
            with self.assertRaisesRegex(ValueError, 'terminal review'):
                record.record(draft, self.video, commit=True)

    def test_nan_or_reversed_timestamps_are_rejected(self):
        for bounds in ([0, float('nan')], [.05, 0]):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                record.time_range(bounds, .1, 'human')


if __name__ == '__main__':
    unittest.main()
