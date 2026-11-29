"""Bottle FL2VA stages with one shared contact image and an explicit seam review.

Assembly only makes a candidate. Every frame of the joined video, native contact
frames and the seam still require an actual visual review before acceptance.
"""
import argparse
from pathlib import Path
import subprocess
import sys

from .backend import ROOT, module
from .batches import read, write
from .artifacts import sha

KIND = 'contact_boundary_sequence'
PHASES = ('place', 'close')


def require(value, message):
    if not value:
        raise ValueError(message)


def validate_input_geometry(inputs, source, states):
    for state in states:
        check = inputs.get('geometry_review', {}).get(state, {})
        require(check.get('decision') == 'pass' and
                check.get('image_sha256') == inputs[state]['sha256'] and
                check.get('source_frame') in source['frames_reviewed'] and
                all(check.get(k) for k in ('camera_and_crop', 'furniture_and_hardware',
                                          'object_inventory_and_scale')),
                'Inspect source-matched geometry and all object sizes for ' + state)


def compile_pair(batch_path, row, source, inputs):
    folder = batch_path.parent / row['id']
    boundary = inputs.get('contact_boundary', {})
    require(boundary.get('decision') == 'pass' and boundary.get('observation') and
            boundary.get('image_sha256') == inputs['contact']['sha256'] and
            boundary.get('source_frame') in source['frames_reviewed'] and
            all(boundary.get(k) is True for k in ('bottle_supported', 'left_clear',
                'right_dorsal_contact', 'door_pose_matches_source', 'door_still_open')),
            'Inspect the shared boundary: placed bottle, LEFT clear, RIGHT dorsal contact, source-matched partly open door')
    require(inputs.get('pair_review', {}).get('decision') == 'pass' and
            inputs['pair_review'].get('observation'), 'Compare all three conditioning images')
    from .prompts import segment_prompt
    common = dict(id=row['id'], task=row['task'], model_variant='FL2VA',
                  source_video=str(folder/'robot.mp4'), source_review_video=str(folder/'robot.mp4'),
                  width=1152, height=768, recipe=read(batch_path)['recipe'],
                  source_success_review=dict(evidence=str(folder/'source_review.json')),
                  source_review=str(folder/'source_review.json'),
                  preparation_revision=source['preparation_revision'],
                  motion_policy='source_faithful_contact_boundary_v1')
    parent = dict(**common, reference_mode='segmented_first_last',
                  human_first_frame=inputs['first']['path'], human_last_frame=inputs['last']['path'],
                  duration_seconds=247/24, input_sha256=dict(source=sha(folder/'robot.mp4'),
                    human_first_frame=inputs['first']['sha256'], human_last_frame=inputs['last']['sha256']),
                  source_review_sha256=sha(folder/'source_review.json'), inputs_sha256=sha(folder/'inputs.json'),
                  shared_boundary_sha256=inputs['contact']['sha256'], segments=[])
    require(source.get('scene_description'), 'Describe the fixed scene separately from whole-task motion')
    for phase, first, last in [('place', 'first', 'contact'), ('close', 'contact', 'last')]:
        prompt = segment_prompt(phase, source['scene_description'])
        pp = folder/(phase+'_prompt.txt')
        job = dict(**common, reference_mode='first_last_frame', duration_seconds=5,
                   human_first_frame=inputs[first]['path'], human_last_frame=inputs[last]['path'],
                   last_frame_review=inputs[last], prompt_file=str(pp),
                   task_segment=dict(phase=phase, incomplete_task=True, publication_allowed=False,
                                     shared_boundary_sha256=inputs['contact']['sha256']),
                   input_sha256=dict(source=sha(folder/'robot.mp4'), conditioning=sha(folder/'robot.mp4'),
                     human_first_frame=inputs[first]['sha256'], human_last_frame=inputs[last]['sha256']))
        import hashlib
        job['input_sha256']['prompt'] = hashlib.sha256(prompt.encode()).hexdigest()
        jp = batch_path.parent/'jobs'/phase/(row['id']+'.json')
        if jp.exists():
            require(read(jp) == job and pp.read_text() == prompt, 'Compiled segment changed; preserve the attempt')
        else:
            pp.write_text(prompt); write(jp, job)
        parent['segments'].append(dict(phase=phase, job=str(jp), job_sha256=sha(jp)))
    path = batch_path.parent/'jobs'/(row['id']+'.json')
    if path.exists():
        require(read(path) == parent, 'Compiled segment pair changed; preserve the attempt')
    else:
        write(path, parent)
    return path


def validate_pair(parent, videos):
    require(len(videos) == 2 and len(parent['segments']) == 2, 'Two complete segments required')
    source_review = Path(parent['source_review'])
    require(sha(source_review) == parent['source_review_sha256'] and
            sha(source_review.parent/'inputs.json') == parent['inputs_sha256'], 'Changed source/input review')
    metas = []
    for phase, record, video in zip(PHASES, parent['segments'], videos):
        require(record['phase'] == phase and sha(record['job']) == record['job_sha256'], 'Frozen segment changed')
        m = read(Path(video).with_suffix('.json')); j = m['job_snapshot']
        require(j == read(record['job']), 'Segment is from another request')
        require(j['model_variant'] == 'FL2VA' and j['reference_mode'] == 'first_last_frame' and
                j['task_segment']['incomplete_task'] is True and
                j['task_segment']['publication_allowed'] is False, 'Invalid segment conditioning or scope')
        require(m['sample_id'] == j['id'] == parent['id'] and j['task_segment']['phase'] == phase,
                'Segment episode or phase differs')
        require(m['steps'] == 50 and m['elapsed_seconds'] > 0 and m['frames'] == 124 and
                (m['fps'], m['width'], m['height']) == (24, 1152, 768) and
                m['quantization'] is None and m['checkpoint_precision'] == 'original mixed BF16/FP32',
                'Only complete original-precision 50-step native segments are eligible')
        for key, field in [('source', 'source_review_video'), ('human_first_frame', 'human_first_frame'),
                           ('human_last_frame', 'human_last_frame'), ('prompt', 'prompt_file')]:
            require(sha(j[field]) == j['input_sha256'][key], 'Changed segment input: '+key)
        require(j['input_sha256']['source'] == parent['input_sha256']['source'], 'Different source')
        metas.append(m)
    a, b = [m['job_snapshot'] for m in metas]
    require(a['input_sha256']['human_last_frame'] == b['input_sha256']['human_first_frame'] ==
            parent['shared_boundary_sha256'] and a['human_last_frame'] == b['human_first_frame'],
            'The exact same contact image must join both segments')
    require(metas[0]['seed'] == metas[1]['seed'], 'Seeds differ')
    return metas


def assemble(parent, videos, output):
    metas = validate_pair(parent, videos)
    require(not output.exists() and not output.with_suffix('.json').exists(), 'Never overwrite a candidate')
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.stem+'.partial.mp4')
    subprocess.run(['ffmpeg','-v','error','-nostdin','-n','-threads','2','-i',str(videos[0]),
        '-threads','2','-i',str(videos[1]),'-filter_complex_threads','1','-filter_complex',
        '[0:v]trim=start_frame=0:end_frame=124,setpts=PTS-STARTPTS[a];'
        '[1:v]trim=start_frame=1:end_frame=124,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1:a=0[v]',
        '-map','[v]','-an','-c:v','libx264','-preset','veryfast','-qp','0','-pix_fmt','yuv420p',
        '-threads','4','-movflags','+faststart',str(temp)], check=True)
    hashes = module('prepare_complete_prefix').hashes
    expected = hashes(videos[0], 125) + hashes(videos[1], 125)[1:]
    actual = hashes(temp, 248)
    require(len(actual) == 247 and actual == expected, 'Joined decoded pixels or order differ')
    temp.replace(output)
    records = [dict(phase=phase, video=str(v), video_sha256=sha(v),
                    metadata=str(v.with_suffix('.json')), metadata_sha256=sha(v.with_suffix('.json')))
               for phase, v in zip(PHASES, videos)]
    proof = output.with_suffix('.pixel_proof.json')
    write(proof, dict(decoded_pixel_equality=True, frame_md5=actual, derived_sha256=sha(output),
                      source_sha256=[r['video_sha256'] for r in records]))
    meta = dict(sample_id=parent['id'], artifact_kind=KIND, frames=247, fps=24, width=1152, height=768,
                source_video=parent['source_video'], source_review_video=parent['source_review_video'],
                human_first_frame=parent['human_first_frame'], job_snapshot=parent, output=str(output),
                elapsed_seconds=sum(m['elapsed_seconds'] for m in metas), steps=None,
                source_segment_steps=[50,50], quantization=None, checkpoint_precision='original mixed BF16/FP32',
                acceptance='pending', seam_review_required=True,
                derivation=dict(segments=records, proof=str(proof), proof_sha256=sha(proof),
                    derived_sha256=sha(output), source_h3_inferences=2, additional_h3_inferences=0,
                    frame_mapping=[dict(phase='place',start=0,end_exclusive=124),
                                   dict(phase='close',start=1,end_exclusive=124)],
                    audio='Omitted. No frame blending, interpolation or speed change.'))
    write(output.with_suffix('.json'), meta)
    validate_derivation(output, meta)


def validate_derivation(candidate, meta):
    require(meta.get('artifact_kind') == KIND and meta['frames'] == 247, 'Wrong derivation type')
    d = meta['derivation']; parent = meta['job_snapshot']
    require(sha(candidate) == d['derived_sha256'] and sha(d['proof']) == d['proof_sha256'], 'Changed joined output')
    proof = read(d['proof'])
    require(proof['decoded_pixel_equality'] is True and len(proof['frame_md5']) == 247 and
            proof['derived_sha256'] == d['derived_sha256'], 'Invalid decoded-pixel proof')
    require(d['frame_mapping'] == [dict(phase='place',start=0,end_exclusive=124),
                                  dict(phase='close',start=1,end_exclusive=124)], 'Invalid frame mapping')
    videos = []
    for r in d['segments']:
        require(sha(r['video']) == r['video_sha256'] and sha(r['metadata']) == r['metadata_sha256'], 'Changed segment')
        videos.append(Path(r['video']))
    require(proof['source_sha256'] == [r['video_sha256'] for r in d['segments']], 'Pixel proof sources differ')
    validate_pair(parent, videos)


def validate_review(review, candidate, folder, schema):
    meta = read(candidate.with_suffix('.json'))
    proof = module('record_visual_review').validate(review, candidate, folder, schema,
                                                     derived_check=validate_derivation)
    if review['decision'] == 'pass':
        seam = review.get('seam_review', {})
        require(seam.get('decision') == 'pass' and seam.get('observation') and
                set(range(116,133)).issubset(seam.get('frames_reviewed', [])) and
                seam.get('candidate_sha256') == sha(candidate), 'Inspect every seam frame116–132')
        require(all(seam.get('checks', {}).get(k) == 'pass' for k in
                    ('hand_anatomy_continuous','object_and_scene_continuous','no_jump_cut_or_blend',
                     'support_release_before_closure','natural_pause_and_motion')), 'Unresolved seam quality')
        require(meta['derivation']['proof'] in review['review_artifacts'], 'Cite the pixel derivation proof')
    return proof


def run(batch, sample):
    from .generation import compile_job
    batch = batch.resolve(); parent = read(compile_job(batch, sample))
    tag = read(batch)['recipe']+'_'+batch.parent.name
    videos = []
    for record in parent['segments']:
        require(not (batch.parent/'STOP').exists() and not (ROOT/'STOP').exists(), 'STOP requested')
        phase = record['phase']; phase_tag = tag+'_'+phase
        video = ROOT/'outputs/candidates'/sample/(phase_tag+'_seed20261026.mp4')
        if not (video.exists() and video.with_suffix('.json').exists() and
                read(video.with_suffix('.json')).get('elapsed_seconds',0) > 0):
            name = phase_tag+'_'+sample
            command = [sys.executable, str(ROOT/'scripts/queue_h3_stable.py'),
                '--queue-path',str(ROOT/'scripts/queue_h3.py'),'--policy',str(batch.parent/'resources.json'),'--',
                '--name',name,'--gpus','0,1,2,3,4,5,6,7','--gpu-count','4','--ulysses-degree','4',
                '--allow-ring3-fallback','--allow-ulysses2-fallback','--share-project-gpus','--memory-gib','28',
                '--retry-oom','1','--candidate',phase_tag,'--job-dir',str(Path(record['job']).parent),'--ids',sample]
            with (batch.parent/sample/(phase+'_queue.log')).open('a') as log:
                subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        videos.append(video)
    output = ROOT/'outputs/candidates'/sample/(tag+'_seed20261026.mp4')
    assemble(parent, videos, output)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path,required=True);p.add_argument('--sample',required=True)
    a=p.parse_args();run(a.batch,a.sample)
