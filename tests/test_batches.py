import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from human_video import batches, generation


class SequentialWorkflow(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.write('config/pipeline.json',dict(recipe='v1',accepted_inventory='accepted.json'))
        self.write('accepted.json',dict(selected=[dict(id='plate_bowl_ep000001',task='plate_bowl',candidate='old-pass.mp4')]))
        self.write('datasets/gr1/provenance.json',dict(repo='official',revision='pinned',tasks={'plate_bowl':'plate'}))
        self.write('datasets/gr1/plate/meta/info.json',dict(chunks_size=1000,video_path='videos/{episode_index:06d}.mp4',data_path='data/{episode_index:06d}.parquet'))
        p=self.root/'datasets/gr1/plate/meta/episodes.jsonl'
        p.write_text('\n'.join(json.dumps(dict(episode_index=i,length=1 if i==2 else 200,tasks=['varied'])) for i in range(30)))
    def write(self,path,value):
        p=self.root/path; batches.write(p,value); return p
    def plan(self,start):
        return batches.plan(self.root,start,tasks=['plate_bowl'])
    def finish(self,path,passed):
        for r in batches.read(path)['rows']:
            if r['state']!='reused':
                batches.write(path.parent/r['id']/'result.json',dict(sample_id=r['id'],state='pass' if r['episode_index'] in passed else 'video_failed'))
    def test_consecutive_including_short_source_and_reuse(self):
        first=self.plan(0); rows=batches.read(first)['rows']
        self.assertEqual([r['episode_index'] for r in rows],list(range(10)))
        self.assertEqual(rows[1]['state'],'reused')
        self.assertEqual(rows[2]['official_episode']['length'],1) # no duration filtering
        self.assertEqual([r['episode_index'] for r in batches.read(self.plan(10))['rows']],list(range(10,20)))
        self.assertEqual(self.plan(0),first)
    def test_actual_new_rate_excludes_reused_and_pending_not_failure(self):
        first=self.plan(0)
        stats=batches.status(first)['tasks']['plate_bowl']
        self.assertEqual((stats['reused'],stats['pending']),(1,9))
        self.assertIsNone(stats['new_generation_success_rate'])
        self.finish(first,{0,2,3,4,5,6,7,8})
        stats=batches.status(first)['tasks']['plate_bowl']
        self.assertAlmostEqual(stats['batch_success_rate'],.9)
        self.assertAlmostEqual(stats['new_generation_success_rate'],8/9)
    def test_retry_only_failed_and_only_after_improvement(self):
        old,new=self.plan(0),self.plan(10)
        self.finish(old,{0,2,3,4,5,6,7});self.finish(new,set(range(10,19)))
        out=self.root/'runs/retry/batch.json';batches.retry_plan(old,new,out)
        self.assertEqual([r['episode_index'] for r in batches.read(out)['rows']],[8,9])
        self.assertEqual(batches.read(out)['rows'][0]['state'],'pending_source')
        self.assertEqual(batches.status(old)['tasks']['plate_bowl']['failed'],2)
        self.finish(new,set(range(10,14)))
        other=self.root/'runs/declined/batch.json';batches.retry_plan(old,new,other)
        self.assertEqual(batches.read(other)['rows'],[])
    def test_incomplete_new_batch_cannot_trigger_retry(self):
        old,new=self.plan(0),self.plan(10);self.finish(old,set())
        out=self.root/'runs/retry/batch.json';batches.retry_plan(old,new,out)
        self.assertEqual(batches.read(out)['rows'],[])

    def test_retry_inherits_preparation_and_rejects_old_input_contract(self):
        old,new=self.plan(0),self.plan(10)
        self.finish(old,set());self.finish(new,set(range(10,20)))
        batch=batches.read(new)
        batch.update(recipe='sequential_v6',preparation_revision='source_pose_contact_cfg_20261124')
        batches.write(new,batch)
        out=self.root/'runs/retry/batch.json';batches.retry_plan(old,new,out)
        retry=batches.read(out)
        self.assertEqual(retry['preparation_revision'],batch['preparation_revision'])
        self.assertEqual(retry['recipe'],batch['recipe'])
        sid=retry['rows'][0]['id'];d=out.parent/sid;d.mkdir()
        (d/'robot.mp4').write_bytes(b'video')
        batches.write(d/'source_review.json',dict(sample_id=sid,task='plate_bowl',decision='pass',
            source_sha256=generation.sha(d/'robot.mp4'),frames_reviewed=[0,10],
            contact_observation='Viewed original grasp and release',prompt_format='h3_shot_v1',
            preparation_revision='shared_canvas_visible_fist_20261123'))
        batches.write(d/'inputs.json',dict(preparation_revision='shared_canvas_visible_fist_20261123'))
        with patch.object(generation,'ROOT',self.root),self.assertRaisesRegex(ValueError,'preparation recipe'):
            generation.compile_job(out,sid)
    def test_duplicate_blocked_even_if_inventory_updated_after_planning(self):
        path=self.plan(0)
        self.write('accepted.json',dict(selected=[dict(id='plate_bowl_ep000000')]))
        with patch.object(generation,'ROOT',self.root),self.assertRaisesRegex(ValueError,'accepted video'):
            generation.compile_job(path,'plate_bowl_ep000000')
    def test_withdrawn_input_cannot_be_reused_for_gpu_request(self):
        path=self.plan(0);sid='plate_bowl_ep000000'
        self.write(str((path.parent/sid/'inputs_withdrawn.json').relative_to(self.root)),
                   dict(reason='Hand anatomy and furniture mismatch discovered after approval'))
        with patch.object(generation,'ROOT',self.root),self.assertRaisesRegex(ValueError,'withdrawn'):
            generation.compile_job(path,sid)
    def test_input_hash_and_review_are_required_before_gpu_request(self):
        path=self.plan(0);sid='plate_bowl_ep000000';d=path.parent/sid;d.mkdir()
        video=d/'robot.mp4';video.write_bytes(b'video')
        image=d/'first.png';image.write_bytes(b'first')
        batches.write(d/'source_review.json',dict(sample_id=sid,decision='pass',frames_reviewed=[0,10],contact_observation='RIGHT grasps fruit',source_sha256=generation.sha(video),motion_text='RIGHT transfers fruit',human_duration_seconds=6))
        item=dict(path=str(image),sha256=generation.sha(image),decision='pass',observation='Viewed exact image')
        batches.write(d/'inputs.json',dict(first=item,last=item))
        with patch.object(generation,'ROOT',self.root):
            job=generation.compile_job(path,sid)
            self.assertTrue(job.exists())
            image.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'unreviewed first'):
                generation.compile_job(path,sid)

    def test_adding_success_preserves_existing_and_deduplicates(self):
        d=self.root/'runs/batch_000000/plate_bowl_ep000000';d.mkdir(parents=True)
        for name in ['robot.mp4','comparison.mp4','human.mp4','review.json']:
            (d/name).write_bytes(name.encode())
        batches.write(d/'human.json',dict(frames=141))
        with patch.object(generation,'ROOT',self.root):
            for _ in range(2):
                generation.add_accepted(dict(id='plate_bowl_ep000000',task='plate_bowl'),d/'human.mp4',d/'review.json',d)
        inventory=batches.read(self.root/'runs/accepted.json')
        self.assertEqual(inventory['unique_episodes'],2)
        self.assertEqual(inventory['selected'][0]['candidate'],'old-pass.mp4')
        self.assertEqual(batches.read(self.root/'accepted.json')['selected'][0]['id'],'plate_bowl_ep000001')

    def test_contact_image_is_consumed_and_invalidated_if_changed(self):
        path=self.plan(0);sid='plate_bowl_ep000000';d=path.parent/sid;d.mkdir()
        (d/'robot.mp4').write_bytes(b'video')
        source=dict(sample_id=sid,decision='pass',frames_reviewed=[0,50,100],
                    contact_observation='Viewed push50',source_sha256=generation.sha(d/'robot.mp4'),
                    motion_text='RIGHT pushes with finger backs.',human_duration_seconds=8,
                    reference_mode='event_images',prompt_format='h3_shot_v1',preparation_revision='test')
        batches.write(d/'source_review.json',source)
        inputs={}
        for state in ['first','contact','last']:
            image=d/(state+'.png');image.write_bytes(state.encode())
            inputs[state]=dict(path=str(image),sha256=generation.sha(image),decision='pass',observation='Viewed')
        inputs['contact'].update(source_frame=50,time_seconds=5)
        inputs['pair_review']=dict(decision='pass',observation='Compared scene and hands')
        batches.write(d/'inputs.json',inputs)
        with patch.object(generation,'ROOT',self.root):
            job=batches.read(generation.compile_job(path,sid))
            self.assertEqual(job['model_variant'],'Ref2VA')
            self.assertEqual([e['path'] for e in job['event_images']],
                             [str(d/'contact.png'),str(d/'last.png')])
            self.assertIn('Picture 3',Path(job['prompt_file']).read_text())
            (d/'contact.png').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'unreviewed contact'):
                generation.compile_job(path,sid)

    def test_anchored_batch_rejects_reference_mode_and_unchecked_opening_pose(self):
        path=self.plan(0); batch=batches.read(path);sid='plate_bowl_ep000000'
        row=next(r for r in batch['rows'] if r['id']==sid);row['task']='cup_drawer'
        batch['preparation_revision']='anchored_fist_20261118';batches.write(path,batch)
        d=path.parent/sid;d.mkdir();(d/'robot.mp4').write_bytes(b'video')
        source=dict(sample_id=sid,task='cup_drawer',decision='pass',frames_reviewed=[0,100],
                    contact_observation='Observed dorsal push',source_sha256=generation.sha(d/'robot.mp4'),
                    motion_text='LEFT places cup, RIGHT pushes.',human_duration_seconds=8,
                    reference_mode='event_images',prompt_format='h3_shot_v1',
                    preparation_revision=batch['preparation_revision'])
        inputs=dict(preparation_revision=batch['preparation_revision'],
                    pair_review=dict(decision='pass',observation='Same scene, original camera'))
        for name in ['first','last']:
            image=d/(name+'.png');image.write_bytes(name.encode())
            inputs[name]=dict(path=str(image),sha256=generation.sha(image),decision='pass',observation='Inspected')
        batches.write(d/'source_review.json',source);batches.write(d/'inputs.json',inputs)
        with patch.object(generation,'ROOT',self.root):
            with self.assertRaisesRegex(ValueError,'first/last anchoring'):
                generation.compile_job(path,sid)
            source['reference_mode']='first_last_frame';batches.write(d/'source_review.json',source)
            with self.assertRaisesRegex(ValueError,'opening RIGHT empty fist'):
                generation.compile_job(path,sid)
            inputs['opening_contact_posture']=dict(decision='pass',observation='RIGHT already curled, no grasp',
                                                   first_sha256=inputs['first']['sha256'],visibility='visible_curled')
            batches.write(d/'inputs.json',inputs)
            job=batches.read(generation.compile_job(path,sid))
            self.assertEqual(job['model_variant'],'FL2VA')
            self.assertNotIn('event_images',job)
            # Changing a compiled first-frame pose requires a new attempt, never silent mutation.
            inputs['opening_contact_posture']['first_sha256']='stale'
            batches.write(d/'inputs.json',inputs)
            with self.assertRaisesRegex(ValueError,'opening RIGHT empty fist'):
                generation.compile_job(path,sid)

if __name__=='__main__':unittest.main()
