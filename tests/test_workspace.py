import json
from pathlib import Path
import tempfile
import unittest
from human_video.workspace import initialize, freeze_batch


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root/'config').mkdir()
        for name, obj in [('pipeline.json', {'accepted_inventory':'runs/accepted.json'}),
                          ('acceptance.json', {}), ('acceptance_current.json', {})]:
            (self.root/'config'/name).write_text(json.dumps(obj))

    def test_init_preserves_existing_inventory(self):
        initialize(self.root)
        p = self.root/'runs/accepted.json'; p.write_text('{"selected":[{"id":"retained"}]}')
        initialize(self.root)
        self.assertEqual(json.loads(p.read_text())['selected'][0]['id'], 'retained')

    def test_two_card_freeze_and_no_overwrite(self):
        p = self.root/'runs/batch_000060/batch.json'; p.parent.mkdir(parents=True)
        p.write_text('{"recipe":"sequential_v6"}')
        result = freeze_batch(self.root, p, '2,5', 2)
        policy = json.loads(Path(result['resources']).read_text())
        self.assertEqual(policy['gpu_pool'], [2,5]); self.assertEqual(policy['preferred_ranks'], 2)
        self.assertTrue(all(Path(x['path']).is_relative_to(self.root) for x in policy['files']))
        with self.assertRaisesRegex(ValueError,'already frozen'):
            freeze_batch(self.root, p, '0,1', 2)

    def test_invalid_pool_does_not_write_policy(self):
        p = self.root/'runs/test/batch.json'; p.parent.mkdir(parents=True); p.write_text('{}')
        with self.assertRaises(ValueError): freeze_batch(self.root, p, '0,0', 2)
        self.assertFalse((p.parent/'resources_capacity.json').exists())

    def test_known_episode_registry_prevents_duplicate_generation(self):
        from human_video.batches import plan
        initialize(self.root)
        settings={'accepted_inventory':'runs/accepted.json','known_accepted_inventory':'config/known.json','recipe':'v6'}
        (self.root/'config/pipeline.json').write_text(json.dumps(settings))
        (self.root/'config/known.json').write_text(json.dumps({'selected':[{'id':'cup_drawer_ep000000','task':'cup_drawer','artifact_location':'original_server'}]}))
        base=self.root/'datasets/gr1/cups/meta';base.mkdir(parents=True)
        (base.parent.parent/'provenance.json').write_text(json.dumps({'repo':'example/data','revision':'fixed','tasks':{'cup_drawer':'cups'}}))
        (base/'info.json').write_text(json.dumps({'chunks_size':1000,'video_path':'videos/{episode_index}.mp4','data_path':'data/{episode_index}.parquet'}))
        (base/'episodes.jsonl').write_text('\n'.join(json.dumps({'episode_index':i}) for i in range(10)))
        batch=json.loads(plan(self.root,0,tasks=['cup_drawer']).read_text())
        self.assertEqual(batch['rows'][0]['state'],'reused')
        self.assertEqual(batch['rows'][1]['state'],'pending_source')
        self.assertEqual(json.loads((self.root/'runs/accepted.json').read_text())['selected'],[])
