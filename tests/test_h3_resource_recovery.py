"""CPU-only regression tests for bounded GPU queue recovery; no GPU jobs launched."""
import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from h3_memory_failure import memory_failure_mode, exhausted_physical_gpus

NEAR_EMPTY = ('CUDA out of memory. Tried to allocate 52.00 MiB. GPU 0 has a total capacity '
              'of 95.08 GiB of which 58.94 MiB is free. 28.00 GiB allowed; '
              'Of the allocated memory 14.79 GiB is allocated by PyTorch, '
              'and 18.17 MiB is reserved by PyTorch but unallocated.')
CAP = ('CUDA out of memory. Tried to allocate 1.84 GiB. GPU 1 has a total capacity '
       'of 95.08 GiB of which 63.29 GiB is free. 32.00 GiB allowed; '
       'Of the allocated memory 30.03 GiB is allocated by PyTorch, '
       'and 232.46 MiB is reserved by PyTorch but unallocated.')


class MemoryFailureTests(unittest.TestCase):
    def test_real_bottle41_small_allocation_with_exhausted_shared_gpu(self):
        line = NEAR_EMPTY.replace('52.00 MiB', '16.00 MiB').replace('58.94 MiB', '25.88 MiB').replace('14.79 GiB', '11.37 GiB').replace('18.17 MiB', '29.13 MiB')
        self.assertEqual(memory_failure_mode(line), 'physical_vram_shortage')

    def test_near_empty_with_ample_cap(self):
        self.assertEqual(memory_failure_mode(NEAR_EMPTY), 'physical_vram_shortage')
        self.assertEqual(exhausted_physical_gpus(NEAR_EMPTY, [7, 6]), [7])

    def test_less_free_than_request(self):
        self.assertEqual(memory_failure_mode(NEAR_EMPTY.replace('58.94 MiB', '20.00 MiB')), 'physical_vram_shortage')

    def test_cap_and_large_cache_remain_distinct(self):
        for line in [CAP, NEAR_EMPTY.replace('18.17 MiB', '13.00 GiB'),
                     NEAR_EMPTY.replace('28.00 GiB allowed', '14.85 GiB allowed')]:
            self.assertEqual(memory_failure_mode(line), 'allocator_or_fragmentation_limit')

    def test_no_unsubstantiated_near_empty_classification(self):
        self.assertEqual(memory_failure_mode(NEAR_EMPTY.split('28.00')[0]), 'allocator_or_fragmentation_limit')
        self.assertEqual(memory_failure_mode(NEAR_EMPTY.replace('58.94 MiB', '1.00 GiB')), 'allocator_or_fragmentation_limit')

    def test_other_failures(self):
        self.assertEqual(memory_failure_mode('below cap + 5 GiB reserve'), 'initial_headroom_shortage')
        self.assertEqual(memory_failure_mode('Failed to CUDA malloc 1024 bytes'), 'nccl_allocation_shortage')
        self.assertIsNone(memory_failure_mode('ValueError: bad request'))


class QueueRecoveryTests(unittest.TestCase):
    def run_queue(self, failure=None, offset=0, retry=1, fixed_pool=False):
        with tempfile.TemporaryDirectory(prefix='h3_queue_cpu_test_') as d:
            root = Path(d)
            (root/'scripts').mkdir(); (root/'logs').mkdir(); (root/'config/jobs').mkdir(parents=True)
            script = root/'scripts/queue_h3.py'
            script.write_text((ROOT/'scripts/queue_h3.py').read_text())
            (root/'config/jobs/sample.json').write_text('{"model_variant":"FL2VA"}')
            launches=[]; queries=[]
            argv=[str(script), '--name','test', '--gpus','0,1,2,3', '--ids','sample',
                  '--memory-gib','28', '--ulysses-degree','4', '--candidate','test',
                  '--allow-ring3-fallback','--allow-ulysses2-fallback',
                  '--retry-oom',str(retry), '--attempt-offset',str(offset)]
            if not fixed_pool:
                argv += ['--gpu-count','4']
            def query(*args, **kwargs):
                queries.append(1)
                if len(queries)>3:
                    raise AssertionError('Queue failed to make bounded progress')
                # First launch: only GPUs2/3 have headroom. After failure GPU0
                # also becomes available; GPUs1 stays ineligible throughout.
                return '0, '+('45056' if launches else '1024')+'\n1, 1024\n2, 45056\n3, 45056\n'
            class Child:
                pid=99999999
                def __init__(self, command, **kwargs):
                    launches.append(dict(gpus=kwargs['env']['CUDA_VISIBLE_DEVICES'],command=command))
                    self.code=1 if failure and len(launches)==1 else 0
                    if self.code:
                        kwargs['stdout'].write(failure+'\n'); kwargs['stdout'].flush()
                def wait(self):
                    return self.code
            # The first physical failure cools GPU2; the next query exposes GPU0,
            # so recovery should still use two eligible GPUs, now0/3.
            with patch.object(sys,'argv',argv), patch('subprocess.check_output',side_effect=query), \
                 patch('subprocess.Popen',Child), patch('time.sleep'), \
                 patch('project_gpu_reservations.reserved_growth',return_value=({},[])), \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as result:
                    runpy.run_path(str(script),run_name='__main__')
            return launches,json.loads((root/'logs/test_queue.json').read_text()),result.exception.code

    def test_near_empty_retries_two_ranks(self):
        calls,state,code=self.run_queue(NEAR_EMPTY)
        self.assertEqual([len(c['gpus'].split(',')) for c in calls],[2,2])
        self.assertEqual(state['attempt'],1)
        self.assertEqual(code,0)

    def test_genuine_allocator_failure_increases_ranks(self):
        calls,state,code=self.run_queue(CAP)
        self.assertEqual([len(c['gpus'].split(',')) for c in calls],[2,3])
        self.assertEqual(code,0)

    def test_idle_restart_preserves_consumed_attempt(self):
        calls,state,code=self.run_queue(NEAR_EMPTY,offset=1,retry=1)
        self.assertEqual(len(calls),1)
        self.assertEqual(state['attempt'],1)
        self.assertEqual(state['status'],'inference_failed')
        self.assertEqual(code,1)

    def test_logic_error_not_retried(self):
        calls,state,code=self.run_queue('ValueError: incorrect source')
        self.assertEqual(len(calls),1)
        self.assertFalse(state['vram_shortage'])
        self.assertEqual(code,1)

    def test_fixed_pool_fallback_never_leases_ineligible_gpu(self):
        calls,state,code=self.run_queue(fixed_pool=True)
        self.assertEqual(set(calls[0]['gpus'].split(',')),{'2','3'})
        self.assertEqual(code,0)


if __name__=='__main__':
    unittest.main()
