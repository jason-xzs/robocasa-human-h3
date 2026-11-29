import copy
import tempfile
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from human_video import segments, generation
from human_video.batches import read, write
from human_video.artifacts import sha


class ContactSegments(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.batch = self.root/'runs/batch_000020/batch.json'
        self.sid = 'bottle_cabinet_ep000020'; self.folder = self.batch.parent/self.sid
        self.folder.mkdir(parents=True)
        write(self.root/'config/pipeline.json',dict(accepted_inventory='accepted.json'))
        write(self.root/'accepted.json',dict(selected=[]))
        row=dict(id=self.sid,task='bottle_cabinet',state='pending_source')
        write(self.batch,dict(recipe='v3',preparation_revision='contact_boundary_20261119',rows=[row]))
        (self.folder/'robot.mp4').write_bytes(b'source fixture')
        source=dict(sample_id=self.sid,task='bottle_cabinet',decision='pass',frames_reviewed=[0,50,100],
                    contact_observation='Observed dorsal first contact50',source_sha256=sha(self.folder/'robot.mp4'),
                    motion_text='Complete task',scene_description='Thin cabinet door; red bottle.',
                    human_duration_seconds=247/24,reference_mode='segmented_first_last',prompt_format='h3_shot_v1',
                    preparation_revision='contact_boundary_20261119')
        write(self.folder/'source_review.json',source); self.source=source
        inputs=dict(preparation_revision=source['preparation_revision'],
                    pair_review=dict(decision='pass',observation='Compared all three states'),geometry_review={})
        for state,frame in [('first',0),('contact',50),('last',100)]:
            image=self.folder/(state+'.png'); image.write_bytes(state.encode())
            inputs[state]=dict(path=str(image),sha256=sha(image),decision='pass',observation='Fixture observation')
            inputs['geometry_review'][state]=dict(decision='pass',image_sha256=sha(image),source_frame=frame,
                camera_and_crop='Original crop',furniture_and_hardware='Same door and two mounts',
                object_inventory_and_scale='All object sizes retained')
        inputs['opening_contact_posture']=dict(decision='pass',observation='RIGHT outside source crop',
                first_sha256=inputs['first']['sha256'],visibility='outside_source_crop')
        inputs['contact_boundary']=dict(decision='pass',observation='Supported bottle, cleared LEFT, dorsal RIGHT',
                image_sha256=inputs['contact']['sha256'],source_frame=50,bottle_supported=True,
                left_clear=True,right_dorsal_contact=True,door_pose_matches_source=True,door_still_open=True)
        self.inputs=inputs; write(self.folder/'inputs.json',inputs)

    def compile(self):
        with patch.object(generation,'ROOT',self.root):
            return read(generation.compile_job(self.batch,self.sid))

    def test_contact_really_is_last_of_place_and_first_of_close(self):
        parent=self.compile();a,b=[read(r['job']) for r in parent['segments']]
        self.assertEqual(a['human_last_frame'],b['human_first_frame'])
        self.assertEqual(a['input_sha256']['human_last_frame'],parent['shared_boundary_sha256'])
        self.assertNotIn('Complete task',Path(a['prompt_file']).read_text())
        self.assertEqual(a['model_variant'],'FL2VA')
        self.assertEqual(b['model_variant'],'FL2VA')
        self.assertEqual(parent,self.compile())
        (self.folder/'contact.png').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'unreviewed contact'): self.compile()

    def test_changed_geometry_review_or_wrong_boundary_is_blocked(self):
        for key in ['camera_and_crop','furniture_and_hardware','object_inventory_and_scale']:
            bad=copy.deepcopy(self.inputs);bad['geometry_review']['last'].pop(key)
            write(self.folder/'inputs.json',bad)
            with self.assertRaisesRegex(ValueError,'geometry'): self.compile()
        bad=copy.deepcopy(self.inputs);bad['contact_boundary']['left_clear']=False
        write(self.folder/'inputs.json',bad)
        with self.assertRaisesRegex(ValueError,'shared boundary'): self.compile()

    def test_unseen_source_frame_and_stale_image_approval_are_blocked(self):
        for key,value in [('source_frame',999),('image_sha256','stale')]:
            bad=copy.deepcopy(self.inputs);bad['geometry_review']['contact'][key]=value
            write(self.folder/'inputs.json',bad)
            with self.assertRaisesRegex(ValueError,'geometry'): self.compile()

    def test_recompile_does_not_change_frozen_prompts(self):
        self.compile(); source=copy.deepcopy(self.source);source['scene_description']='Changed scene'
        write(self.folder/'source_review.json',source)
        with self.assertRaisesRegex(ValueError,'Compiled segment changed'): self.compile()

    def test_lossless_assembly_retains247_frames_and_rejects_changed_segment(self):
        parent=self.compile();videos=[]
        for entry,color in zip(parent['segments'],['blue','green']):
            path=self.folder/(entry['phase']+'.mp4')
            subprocess.run(['ffmpeg','-v','error','-nostdin','-f','lavfi','-i',
                f'color=c={color}:s=1152x768:r=24','-frames:v','124','-c:v','libx264',
                '-threads','2','-preset','ultrafast','-pix_fmt','yuv420p',str(path)],check=True)
            write(path.with_suffix('.json'),dict(sample_id=self.sid,job_snapshot=read(entry['job']),
                steps=50,elapsed_seconds=1,frames=124,fps=24,width=1152,height=768,seed=1,
                quantization=None,checkpoint_precision='original mixed BF16/FP32',fixture_only=True))
            videos.append(path)
        output=self.folder/'joined.mp4';segments.assemble(parent,videos,output)
        meta=read(output.with_suffix('.json'))
        self.assertEqual(meta['frames'],247)
        self.assertEqual(meta['acceptance'],'pending')
        self.assertEqual(meta['source_segment_steps'],[50,50])
        with self.assertRaisesRegex(ValueError,'overwrite'):segments.assemble(parent,videos,output)
        videos[0].write_bytes(b'changed fixture')
        with self.assertRaisesRegex(ValueError,'Changed segment'):segments.validate_derivation(output,meta)

    def test_seam_observation_is_required_beyond_normal_full_video_review(self):
        self.compile(); video=self.folder/'joined.mp4'; video.write_bytes(b'joined fixture')
        write(video.with_suffix('.json'),dict(derivation=dict(proof='pixel_proof.json')))
        supplied=dict(decision='pass',review_artifacts=['pixel_proof.json'])
        with patch('human_video.segments.module') as adapter:
            adapter.return_value.validate.return_value={'ordinary_review_valid':True}
            with self.assertRaisesRegex(ValueError,'seam'): segments.validate_review(supplied,video,self.folder,{})
            supplied['seam_review']=dict(decision='pass',observation='Inspected continuous contact and scene',
                frames_reviewed=list(range(116,133)),candidate_sha256=sha(video),checks={k:'pass' for k in
                ('hand_anatomy_continuous','object_and_scene_continuous','no_jump_cut_or_blend',
                 'support_release_before_closure','natural_pause_and_motion')})
            self.assertTrue(segments.validate_review(supplied,video,self.folder,{})['ordinary_review_valid'])
            supplied['seam_review']['checks']['no_jump_cut_or_blend']='reject'
            with self.assertRaisesRegex(ValueError,'seam quality'): segments.validate_review(supplied,video,self.folder,{})


if __name__=='__main__': unittest.main()
