import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from host_memory_admission import decision, jobs_snapshot


class HostMemoryAdmissionTests(unittest.TestCase):
    def test_historical_migration_audit_is_not_an_active_queue(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); (root/'logs').mkdir()
            (root/'logs/ending_revision_split_queue.json').write_text(
                json.dumps({'old_idle_pid': 123, 'new_queues': {}}))
            self.assertEqual(jobs_snapshot(root, {}), [])

    def test_malformed_active_state_fails_closed(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); (root/'logs').mkdir()
            (root/'logs/broken_queue.json').write_text(
                json.dumps({'status': 'resource_reserved'}))
            with self.assertRaises(OSError):
                jobs_snapshot(root, {})

    def test_free_vram_cannot_override_three_job_limit(self):
        jobs = [dict(ranks=2, rss_gib=360)] * 3
        self.assertFalse(decision(1800, jobs)['allowed'])

    def test_future_cpu_loading_is_reserved(self):
        jobs = [dict(ranks=2, rss_gib=40)] * 2
        d = decision(1500, jobs)
        self.assertEqual(d['reserved_growth_gib'], 944)
        self.assertFalse(d['allowed'])
        self.assertTrue(decision(1700, jobs)['allowed'])

    def test_headroom_and_existing_high_memory(self):
        self.assertFalse(decision(671, [])['allowed'])
        self.assertTrue(decision(672, [])['allowed'])
        self.assertEqual(decision(1000, [dict(ranks=2, rss_gib=600)])['reserved_growth_gib'], 0)

    def test_reserved_before_worker_spawn_blocks_racing_admission(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t).resolve(); (root/'logs').mkdir(); proc_root=root/'proc';proc_root.mkdir()
            proc=proc_root/'100';proc.mkdir();(proc/'cwd').symlink_to(root)
            (proc/'cmdline').write_bytes((str(root/'scripts/queue_h3.py')+'\0--name\0sample\0').encode())
            (proc/'stat').write_text('100 (python) S 1 '+'0 '*24)
            p=root/'logs/sample_queue.json'
            p.write_text(json.dumps(dict(status='resource_reserved',queue_pid=100,name='sample',gpus=[0,1])))
            jobs=jobs_snapshot(root,{100:(1,0.01)},proc_root,os.getuid())
            self.assertEqual(len(jobs),1)
            self.assertFalse(decision(1000,jobs)['allowed'])
            q=json.loads(p.read_text());q.update(status='running',child_pid=200);p.write_text(json.dumps(q))
            self.assertEqual(jobs_snapshot(root,{100:(1,0.01),200:(999,100)},proc_root,os.getuid()),[])

    def test_live_children_rss_counted_and_foreign_queue_ignored(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t).resolve();(root/'logs').mkdir();pr=root/'proc';pr.mkdir();p=pr/'100';p.mkdir()
            (p/'cwd').symlink_to(root);(p/'stat').write_text('100 (python) S 1 '+'0 '*24)
            cmd=str(root/'scripts/queue_h3.py')+'\0--name\0sample\0';(p/'cmdline').write_bytes(cmd.encode())
            (root/'logs/sample_queue.json').write_text(json.dumps(dict(status='running',queue_pid=100,name='sample',gpus=[0,1],child_pid=200)))
            rows={100:(1,.01),200:(100,.5),201:(200,170),202:(200,175),999:(1,500)}
            jobs=jobs_snapshot(root,rows,pr,os.getuid());self.assertAlmostEqual(jobs[0]['rss_gib'],345.51)
            (p/'cmdline').write_bytes(b'/other/project/queue_h3.py\0sample\0')
            self.assertEqual(jobs_snapshot(root,rows,pr,os.getuid()),[])


if __name__ == '__main__':
    unittest.main()
