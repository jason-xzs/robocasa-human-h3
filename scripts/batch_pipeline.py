#!/usr/bin/env python3
"""Resume reviewed requests, classify bounded retries, export only exact-file quality passes."""
import argparse
from collections import Counter
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
SEEDS=[20261026,20261043,20261060]

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def acceptance_errors(report,candidate,schema):
    from quality_policy import effective_schema, policy_withdrawal
    schema=effective_schema(ROOT,schema)
    errors=[]
    if (ROOT/'config/QUALITY_HOLD.json').exists():errors.append('user quality hold: publication suspended')
    if policy_withdrawal(ROOT,sha(candidate),report):errors.append('prior acceptance withdrawn; strict re-review required')
    if report.get('decision')!='pass':errors.append('decision is not pass')
    if report.get('diagnostic'):errors.append('diagnostic is not a final output')
    if report.get('policy_version')!=schema['policy_version']:errors.append('obsolete or missing policy')
    if report.get('candidate_sha256')!=sha(candidate):errors.append('candidate hash mismatch')
    for key in schema['checks']:
        c=report.get('checks',{}).get(key,{})
        if c.get('decision')!='pass':errors.append(f'{key}: not pass')
        evidence=c.get('evidence',[])
        if not evidence or not all(all(k in e for k in schema['evidence_required']) and e['observation'] for e in evidence):
            errors.append(f'{key}: missing time-indexed evidence')
    return errors

def route(report):
    if report.get('decision')=='uncertain':
        # An unresolved viewpoint/geometry comparison is not evidence that the
        # approved first frame is wrong. Do not spend another generation on it.
        return 'needs_review'
    checks=report.get('checks',{})
    bad={k for k,v in checks.items() if v.get('decision') in ['reject','uncertain','fail']}
    if set(report.get('failure_codes', [])) & {'target_side_silhouette_not_preserved', 'abrupt_black_occlusion_during_closure', 'invented_hardware_during_furniture_closure', 'invented_intermediate_furniture_grille'}:
        return 'repair_source_geometry_and_action_phases'
    if 'premature_release_before_supported_placement' in report.get('failure_codes', []):
        return 'review_contact_and_motion_conditioning'
    if set(report.get('failure_codes', [])) & {'unseen_background_hallucination', 'unnecessary_post_task_presentation_gesture', 'incomplete_release_and_withdrawal_at_clip_end'}:
        return 'repair_keyframe_coverage'
    # A clean approved opening cannot repair robot pixels reintroduced later by
    # the video reference. Route this failure to conditioning, not another image.
    if set(report.get('failure_codes',[])) & {'robot_remnant_reintroduced','empty_pinch_before_drawer_contact','unsupported_release_before_drawer_floor_contact','distractor_collision_copied_from_source','abrupt_uncontrolled_transfer_at_release'}:
        return 'repair_conditioning_reference'
    if bad & {'object_color_material_opacity_shape_preserved','object_identity_and_count_preserved','initial_state_matches_source'}:
        return 'repair_first_frame_or_contract'
    if bad & {'anatomical_left_right_mapping_preserved','left_hand_action_sequence_matches_source','right_hand_action_sequence_matches_source','natural_human_motion_without_empty_grasp'}:
        return 'review_source_contract_or_motion_policy'
    if report.get('decision')=='reject' and bad:
        return 'retry_seed'
    return 'needs_review'

def inspect(job_path,tag,schema,max_attempts=3):
    job=json.loads(job_path.read_text());sid=job['id'];attempts=[]
    for n,seed in enumerate(SEEDS[:max_attempts],1):
        stem=f'{tag}_a{n}_seed{seed}';candidate=ROOT/f'outputs/candidates/{sid}/{stem}.mp4'
        review=ROOT/f'outputs/reviews/{sid}/{stem}/acceptance.json'
        queue_name=f'batch_{sid}_{tag}_a{n}'
        queue=ROOT/f'logs/{queue_name}_queue.json'
        item=dict(attempt=n,seed=seed,candidate=str(candidate),queue_name=queue_name,review=str(review))
        if candidate.exists() and candidate.with_suffix('.json').exists():
            meta=json.loads(candidate.with_suffix('.json').read_text())
            if 'elapsed_seconds' not in meta:item['state']='incomplete_artifact'
            elif meta.get('steps')!=50 or meta.get('job_snapshot')!=job:
                item.update(state='needs_runtime_review',reason='Candidate is not a complete 50-step output of this exact frozen request')
            elif review.exists():
                report=json.loads(review.read_text());errors=acceptance_errors(report,candidate,schema)
                current=(report.get('candidate_sha256')==sha(candidate)
                         and report.get('policy_version')==schema['policy_version']
                         and report.get('sample_id')==sid and not report.get('diagnostic'))
                item.update(state='accepted' if not errors and current else (route(report) if current else 'needs_review'),acceptance_errors=errors,
                            generation_seconds=meta['elapsed_seconds'])
            else:item['state']='needs_review'
        elif queue.exists():
            q=json.loads(queue.read_text());pid=q.get('queue_pid',0)
            # Verify command belongs to this exact queue before treating a reused PID as live.
            try:cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
            except FileNotFoundError:cmd=''
            if 'queue_h3.py' in cmd and queue_name in cmd:
                item['state']='running_or_waiting'
            elif q.get('requires_memory_review'):
                item['state']='needs_runtime_review'
            elif q.get('vram_shortage'):
                # This launcher has always used five resource retries. Older
                # terminal records omitted retry_limit; retain their budget too.
                limit=q.get('retry_limit',5)
                item['state']=('resource_retry_budget_exhausted' if q.get('attempt',0)>=limit
                               else 'resource_retry_available')
            else:
                item['state']='needs_runtime_review'
        else:item['state']='ready'
        attempts.append(item)
        if item['state']!='retry_seed':break
    final=attempts[-1]
    state='retry_budget_exhausted' if final['state']=='retry_seed' and len(attempts)==max_attempts else final['state']
    return dict(id=sid,job=str(job_path),job_sha256=sha(job_path),state=state,attempts=attempts)

def publish(row,schema):
    a=row['attempts'][-1];candidate=Path(a['candidate']);report=json.loads(Path(a['review']).read_text())
    assert not acceptance_errors(report,candidate,schema)
    # One publication gate and one versioned delivery format for pilots/batches.
    subprocess.run([sys.executable,str(ROOT/'scripts/publish_candidate.py'),'--candidate',str(candidate)],check=True)
    return json.loads(candidate.with_suffix('.json').read_text())['delivery']

def balance_tasks(rows):
    """Interleave ready inputs by task without choosing according to quality outcome."""
    task=lambda r:r['id'].rsplit('_ep',1)[0]
    ready_states={'ready','resource_retry_available'}
    started=Counter(task(r) for r in rows if r['state'] not in ready_states)
    pending=[r for r in rows if r['state'] in ready_states]
    ordered=[]
    while pending:
        row=min(pending,key=lambda r:(started[task(r)],task(r),r['id']))
        pending.remove(row);ordered.append(row);started[task(row)]+=1
    return ordered+[r for r in rows if r['state'] not in ready_states]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job-dir',type=Path,required=True);p.add_argument('--tag',required=True)
    p.add_argument('--launch-ready',action='store_true');p.add_argument('--publish',action='store_true')
    p.add_argument('--gpus',default='0,1,2,3,4,5,6,7');p.add_argument('--memory-gib',type=float,default=32)
    p.add_argument('--gpu-count',type=int,choices=[2,4],default=4,help='Measured two-GPU profile, or four GPUs with3/2-rank fallback')
    p.add_argument('--max-concurrent',type=int,default=2)
    p.add_argument('--share-project-gpus',action='store_true',help='Allow shared project slots when full memory caps and launch headroom fit')
    p.add_argument('--balance-tasks',action='store_true',help='Interleave ready tasks by number already started, independent of quality results')
    p.add_argument('--max-attempts',type=int,choices=[1,2,3],default=3,help='Limit quality attempts; use 1 for first-attempt evaluation')
    a=p.parse_args();assert a.tag.replace('_','').isalnum()
    if a.launch_ready or a.publish:
        from quality_policy import assert_release_open
        assert_release_open(ROOT)
    lock_path=ROOT/f'.cache/batch_{a.tag}.lock';lock_path.parent.mkdir(parents=True,exist_ok=True)
    with lock_path.open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        schema=json.loads((ROOT/'config/acceptance.json').read_text())
        jobs=sorted(a.job_dir.glob('*.json'));rows=[inspect(p,a.tag,schema,a.max_attempts) for p in jobs]
        if a.balance_tasks:rows=balance_tasks(rows)
        live=sum(x['state']=='running_or_waiting' for x in rows)
        for row in rows:
            if a.publish and row['state']=='accepted':row['delivery']=publish(row,schema)
            if a.launch_ready and row['state'] in ['ready','resource_retry_available'] and live<a.max_concurrent:
                job=json.loads(Path(row['job']).read_text())
                for key,field in [('conditioning','source_video'),('source','source_review_video'),('human_first_frame','human_first_frame'),('prompt','prompt_file')]:
                    assert sha(job[field])==job['input_sha256'][key],f"Changed frozen input: {row['id']} {field}"
                attempt=row['attempts'][-1];name=attempt['queue_name']
                cmd=[sys.executable,'-u',str(ROOT/'scripts/queue_h3.py'),'--name',name,'--gpus',a.gpus,'--gpu-count',str(a.gpu_count),
                     '--ids',row['id'],'--memory-gib',str(a.memory_gib),'--ulysses-degree',str(a.gpu_count),
                     '--candidate',f"{a.tag}_a{attempt['attempt']}",
                     '--seed',str(attempt['seed']),'--job-dir',str(a.job_dir.resolve()),'--retry-oom','5']
                if a.gpu_count==4:cmd.extend(['--allow-ring3-fallback','--allow-ulysses2-fallback'])
                if row['state']=='resource_retry_available':
                    previous=json.loads((ROOT/f'logs/{name}_queue.json').read_text())
                    # The failed child consumed the attempt at its recorded
                    # index. A new queue must begin at the next index.
                    cmd.extend(['--attempt-offset',str(previous.get('attempt',0)+1),
                                '--minimum-gpu-count',str(previous.get('minimum_gpu_count',2))])
                    cmd[cmd.index('--retry-oom')+1]=str(previous.get('retry_limit',5))
                if a.share_project_gpus:cmd.append('--share-project-gpus')
                with (ROOT/f'logs/{name}_monitor.log').open('a') as log:
                    child=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                row.update(state='launched',queue_pid=child.pid);live+=1
        counts=dict(Counter(x['state'] for x in rows))
        result=dict(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),tag=a.tag,seeds=SEEDS[:a.max_attempts],max_attempts=a.max_attempts,
                    states=counts,rows=rows,quality_note='Success rates require completed reviewed attempts; pending/running attempts are not quality failures. No high-success claim is inferred from this ledger.')
        output=ROOT/f'logs/batch_{a.tag}_ledger.json';tmp=output.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(output)
        print(json.dumps(dict(ledger=str(output),states=counts)))

if __name__=='__main__':main()
