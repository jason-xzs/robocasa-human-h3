import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from queue_fairness import protected_for_older, older_waiter_reservations


def waiter(**kw):
    d=dict(name='older',pid=12,started=100,pool=[0,1,2,3],required_gib=37.5,minimum_count=2)
    d.update(kw);return d


class FairnessTests(unittest.TestCase):
    def test_accumulates_one_slot_and_leaves_backfill(self):
        protected, info=protected_for_older([waiter()],1000,{0:40,1:34,2:32,3:10},set())
        self.assertEqual(protected,{0});self.assertEqual(info['minimum_count'],2)
        self.assertEqual(set([1,2])-protected,{1,2})

    def test_only_minimum_group_reserved(self):
        self.assertEqual(protected_for_older([waiter()],1000,{0:50,1:48,2:46,3:44},set())[0],{0,1})

    def test_small_age_difference_does_not_block(self):
        self.assertEqual(protected_for_older([waiter()],600,{0:60,1:60},set()),(set(),None))

    def test_age_advances_for_closely_started_waiters(self):
        self.assertEqual(protected_for_older([waiter()],200,{0:60,1:60},set(),now_seconds=1000)[0],{0,1})

    def test_no_eligible_slot_does_not_block(self):
        self.assertEqual(protected_for_older([waiter()],1000,{0:37.49,1:30},set()),(set(),None))

    def test_cooling_and_pool_are_respected(self):
        self.assertEqual(protected_for_older([waiter(pool=[0,1])],1000,{0:50,1:45,2:60},{0})[0],{1})

    def test_oldest_usable_waiter_wins(self):
        qs=[waiter(name='later',started=200,pool=[2]),waiter(pool=[0,1])]
        self.assertEqual(protected_for_older(qs,1000,{0:50,1:40,2:60},set())[1]['name'],'older')

    def test_process_identity_and_completed_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'root';root.mkdir();(root/'logs').mkdir();proc=Path(tmp)/'proc';proc.mkdir()
            def process(pid, seconds, name):
                p=proc/str(pid);p.mkdir();(p/'cwd').symlink_to(root)
                fields=['S']+['0']*18+[str(int(seconds*os.sysconf('SC_CLK_TCK')))]
                (p/'stat').write_text(str(pid)+' (python) '+' '.join(fields))
                args=['python',str(root/'scripts/queue_h3.py'),'--name',name,'--gpus','0,1','--gpu-count','2','--memory-gib','32']
                (p/'cmdline').write_bytes(b'\0'.join(x.encode() for x in args)+b'\0')
            process(99,1000,'current');process(12,100,'older')
            f=root/'logs/older_queue.json';q=dict(queue_pid=12,name='older',status='waiting_for_vram')
            f.write_text(json.dumps(q));self.assertEqual(older_waiter_reservations(root,99,{0:40,1:42},set(),proc)[0],{0,1})
            q['name']='reused_pid';f.write_text(json.dumps(q));self.assertEqual(older_waiter_reservations(root,99,{0:40,1:42},set(),proc)[0],set())
            q.update(name='older',status='inference_finished_review_pending');f.write_text(json.dumps(q))
            self.assertEqual(older_waiter_reservations(root,99,{0:40,1:42},set(),proc)[0],set())

if __name__=='__main__':unittest.main()
