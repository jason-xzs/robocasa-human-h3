import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from stable_vram_admission import StableWindow

class AdmissionTests(unittest.TestCase):
    def test_transient_free_memory_does_not_admit(self):
        w=StableWindow(90,45)
        self.assertEqual(w.update(0,{0:40,1:40},32),[])
        self.assertEqual(w.update(30,{0:40,1:20},32),[])
        self.assertEqual(w.update(60,{0:40,1:40},32),[])
        self.assertEqual(w.update(90,{0:40,1:40},32),[0])
        self.assertEqual(w.update(120,{0:40,1:40},32),[0])
        self.assertEqual(w.update(150,{0:40,1:40},32),[0,1])
    def test_query_gap_resets_evidence(self):
        w=StableWindow(60,45)
        w.update(0,{2:40},32);w.update(30,{2:40},32)
        self.assertEqual(w.update(100,{2:40},32),[])
        w.update(130,{2:40},32)
        self.assertEqual(w.update(160,{2:40},32),[2])
    def test_drop_after_ready_revokes_admission(self):
        w=StableWindow(30,45);w.update(0,{0:32},32)
        self.assertEqual(w.update(30,{0:32},32),[0])
        self.assertEqual(w.update(31,{0:31.9},32),[])
        self.assertEqual(w.update(32,{0:40},32),[])

if __name__=='__main__':unittest.main()
