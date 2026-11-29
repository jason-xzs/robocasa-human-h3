import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from resource_capacity import decision, ready_ranks
from human_video.resource_worker import identity


class CapacityTests(unittest.TestCase):
    def test_ample_memory_admits_more_than_two_or_three_jobs(self):
        jobs = [dict(ranks=4, rss_gib=320, hwm_gib=325, profiled=True, warm=True)] * 4
        self.assertTrue(decision(1100, jobs)['allowed'])

    def test_loading_reservations_block_overlapping_loads_without_memory(self):
        jobs = [dict(ranks=4, rss_gib=10, hwm_gib=10, profiled=True, warm=False)] * 2
        self.assertFalse(decision(1100, jobs)['allowed'])

    def test_unknown_runner_retains_conservative_reservation(self):
        job = dict(ranks=4, rss_gib=320, hwm_gib=320, profiled=False, warm=True)
        self.assertFalse(decision(1100, [job])['allowed'])

    def test_larger_observed_peak_raises_future_loading_budget(self):
        job = dict(ranks=4, rss_gib=400, hwm_gib=500, profiled=True, warm=True)
        self.assertEqual(decision(1500, [job])['candidate_reserve_gib'], 564)
        self.assertEqual(decision(1500, [], 2)['candidate_reserve_gib'], 512)

    def test_stale_log_does_not_mark_new_attempt_loaded(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t)/'log';p.write_text('bad line\n50\nnull\n{"event":"pipeline_ready","rank":0,"time":"2026-11-18"}\n{"event":"pipeline_ready","rank":1,"time":"2026-11-20"}\n')
            self.assertEqual(ready_ranks(p, '2026-11-19'), {1})

    def test_adoption_checks_full_command_and_start_identity(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t).resolve();p=root/'proc'/'42';p.mkdir(parents=True)
            (p/'cwd').symlink_to(root)
            (p/'cmdline').write_bytes(b'/project/queue_h3.py\0--name\0job\0')
            (p/'stat').write_text('42 (name with spaces) S '+'0 '*18+'12345 '+'0 '*5)
            self.assertEqual(identity(42, ['/project/queue_h3.py','job'],root,root/'proc'),'12345')
            self.assertIsNone(identity(42, ['/other/queue_h3.py','job'],root,root/'proc'))
            self.assertIsNone(identity(42, ['/project/queue_h3.py','other-job'],root,root/'proc'))


if __name__ == '__main__':
    unittest.main()
