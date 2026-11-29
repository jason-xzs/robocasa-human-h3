#!/usr/bin/env python3
"""Create a lossless, pending continuous completed-task prefix; never auto-pass."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def hashes(video,frames):
    out=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-threads','2','-i',str(video),'-map','0:v:0','-an','-frames:v',str(frames),'-pix_fmt','yuv420p','-f','framemd5','-'],text=True)
    return [r.rsplit(',',1)[1].strip() for r in out.splitlines() if r and not r.startswith('#')]

def validate_boundary(boundary,meta,review,policy):
    assert review['decision']=='reject'
    assert set(review['failure_codes']) and set(review['failure_codes'])<=set(policy['eligible_parent_failure_codes'])
    exempt={'left_hand_action_sequence_matches_source','right_hand_action_sequence_matches_source','no_failed_operations_or_extra_task_actions','natural_human_motion_without_empty_grasp'}
    for name,check in review['checks'].items():
        assert name in exempt or check['decision']=='pass',f'Unresolved non-tail quality: {name}'
    completed=boundary['completed_frame_inclusive'];end=boundary['end_frame_exclusive'];bad=boundary['first_bad_gesture_frame']
    assert 0<=completed<end<=bad<meta['frames']
    assert (end-1-completed)/meta['fps']>=policy['minimum_stable_completed_seconds']
    assert boundary['decision']=='eligible_for_postprocess_pilot' and boundary['reviewer'] and boundary['observation']
    assert meta['steps']==50 and meta['elapsed_seconds']>0
    return end

def validate_derivation(candidate,meta):
    assert meta['artifact_kind']=='completed_task_prefix'
    d=meta['derivation'];parent=Path(d['parent']);pm=read(parent.with_suffix('.json'))
    assert sha(candidate)==d['derived_sha256'] and sha(parent)==d['parent_sha256']
    assert pm['steps']==50 and pm['elapsed_seconds']>0
    assert pm['sample_id']==meta['sample_id'] and d['additional_h3_inferences']==0
    for key in ('parent_review','policy','boundary'):
        assert sha(d[key])==d[key+'_sha256'],f'Changed derivation {key}'
    pr=read(d['parent_review']);boundary=read(d['boundary']);policy=read(d['policy'])
    assert pr['candidate_sha256']==d['parent_sha256']
    assert validate_boundary(boundary,pm,pr,policy)==meta['frames']
    assert d['frame_mapping']=={'start':0,'end_exclusive':meta['frames'],'stride':1,'speed':1.0}
    proof=read(d['proof']);assert sha(d['proof'])==d['proof_sha256']
    assert proof['parent_sha256']==d['parent_sha256'] and proof['derived_sha256']==d['derived_sha256']
    assert proof['decoded_pixel_equality'] is True and len(proof['frame_md5'])==meta['frames']
    return True

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--boundary',type=Path,required=True);p.add_argument('--policy',type=Path,default=ROOT/'config/postprocess/complete_prefix_v1.json');a=p.parse_args()
    boundary=read(a.boundary);policy=read(a.policy);parent=ROOT/boundary['parent'];rp=ROOT/boundary['parent_review'];review=read(rp);meta=read(parent.with_suffix('.json'))
    assert boundary['sample_id']==meta['sample_id']==review['sample_id'] and review['candidate_sha256']==sha(parent)
    end=validate_boundary(boundary,meta,review,policy)
    output=ROOT/'outputs/derived'/meta['sample_id']/f'{policy["name"]}_from_{parent.stem}.mp4'
    assert not output.exists(),'Never overwrite a derived experiment'
    output.parent.mkdir(parents=True,exist_ok=True);temporary=output.with_name(output.stem+'.writing.mp4');start=time.monotonic()
    subprocess.run(['ffmpeg','-nostdin','-v','error','-n','-threads','2','-i',str(parent),'-map','0:v:0','-map','0:a?','-c:v','libx264','-preset','veryfast','-qp','0','-threads','4','-frames:v',str(end),'-c:a','aac','-t',f'{end/meta["fps"]:.9f}','-movflags','+faststart',str(temporary)],check=True)
    original_hashes=hashes(parent,end);derived_hashes=hashes(temporary,end+1)
    assert len(original_hashes)==end and original_hashes==derived_hashes,'Derived pixels differ or wrong frame count'
    temporary.replace(output)
    proof={'parent_sha256':sha(parent),'derived_sha256':sha(output),'decoded_pixel_equality':True,'pixel_format':'yuv420p','frame_md5':derived_hashes,'comparison':'Every retained decoded frame exactly equals parent frame with same index; no time warp or interior edits.'}
    proof_path=output.with_suffix('.pixel_proof.json');proof_path.write_text(json.dumps(proof,indent=2)+'\n')
    d={'parent':str(parent),'parent_sha256':sha(parent),'parent_review':str(rp),'parent_review_sha256':sha(rp),'policy':str(a.policy.resolve()),'policy_sha256':sha(a.policy),'boundary':str(a.boundary.resolve()),'boundary_sha256':sha(a.boundary),'parent_generation_steps':50,'parent_generated_frames':meta['frames'],'additional_h3_inferences':0,'frame_mapping':{'start':0,'end_exclusive':end,'stride':1,'speed':1.0},'proof':str(proof_path),'proof_sha256':sha(proof_path),'derived_sha256':sha(output)}
    result={k:meta[k] for k in ['sample_id','source_video','source_review_video','human_first_frame','fps','height','width','job_snapshot']}
    result.update(artifact_kind='completed_task_prefix',motion_policy='complete_prefix_v1',frames=end,output=str(output),acceptance='pending',derivation=d,postprocess_seconds=time.monotonic()-start,created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    validate_derivation(output,result)
    output.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'output':str(output),'frames':end,'parent_frames':meta['frames'],'pixel_equality':True,'additional_h3_inferences':0,'decision':'pending'}))

if __name__=='__main__':main()
