#!/usr/bin/env python3
"""Join audited v9 rigid-door segments without relabeling them as the R1 policy."""
import argparse
import copy
import datetime
import json
from pathlib import Path
import subprocess
import time

from prepare_complete_prefix import sha, read, hashes

ROOT = Path(__file__).resolve().parents[1]


def validate_pair(metas):
    a, b = metas
    jobs = [m['job_snapshot'] for m in metas]
    for m, j, phase in zip(metas, jobs, ['place', 'close']):
        assert m['sample_id'] == a['sample_id'] == j['id']
        assert m['steps'] == 50 and m['elapsed_seconds'] > 0
        assert (m['frames'], m['fps'], m['width'], m['height']) == (124, 24, 1152, 768)
        assert j['model_variant'] == 'FL2VA' and j['reference_mode'] == 'first_last_frame'
        assert j['motion_policy'] == 'natural_task_v9_rigid_segmented', 'V2 only accepts the frozen v9 segment policy'
        assert j['task_segment']['phase'] == phase and j['task_segment']['incomplete_task']
        assert not j['task_segment']['publication_allowed']
        assert m['quantization'] is None and m['checkpoint_precision'] == 'original mixed BF16/FP32'
    for key in ['source', 'conditioning']:
        assert jobs[0]['input_sha256'][key] == jobs[1]['input_sha256'][key], 'Different source'
    for key in ['contract_sha256', 'contract', 'source_review_video']:
        assert jobs[0][key] == jobs[1][key], 'Different source contract'
    for key in ['parent_request', 'parent_request_sha256']:
        assert jobs[0]['segment_provenance'][key] == jobs[1]['segment_provenance'][key]
    shared = jobs[0]['task_segment']['shared_boundary_sha256']
    assert shared == jobs[1]['task_segment']['shared_boundary_sha256']
    assert jobs[0]['input_sha256']['human_last_frame'] == shared == jobs[1]['input_sha256']['human_first_frame']
    assert jobs[0]['human_last_frame'] == jobs[1]['human_first_frame']
    assert a['seed'] == b['seed']


def validate_inputs(video, meta, review_path):
    review = read(review_path)
    assert review['decision'] == 'pass' and review['reviewer']
    assert review['sample_id'] == meta['sample_id']
    assert review['phase'] == meta['job_snapshot']['task_segment']['phase']
    assert review['candidate_sha256'] == sha(video)
    assert review['frames_reviewed'] == list(range(meta['frames']))
    assert review['checks'] and all(x['decision'] == 'pass' for x in review['checks'].values())
    assert not review['complete_task_acceptance'] and not review['publication_allowed']
    for proof in review['artifacts']:
        assert sha(proof['path']) == proof['sha256']
    j = meta['job_snapshot']
    for key, field in [('source', 'source_review_video'), ('human_first_frame', 'human_first_frame'),
                       ('human_last_frame', 'human_last_frame'), ('prompt', 'prompt_file')]:
        assert sha(j[field]) == j['input_sha256'][key]
    assert sha(j['contract']) == j['contract_sha256']
    parent = j['segment_provenance']
    assert sha(parent['parent_request']) == parent['parent_request_sha256']


def validate_derivation(candidate, meta):
    assert meta['artifact_kind'] == 'segmented_task' and meta['frames'] == 247
    d = meta['derivation']
    assert sha(candidate) == d['derived_sha256']
    assert d['additional_h3_inferences'] == 0 and d['source_h3_inferences'] == 2
    assert d['frame_mapping'] == [dict(phase='place', start=0, end_exclusive=124),
                                  dict(phase='close', start=1, end_exclusive=124)]
    metas = []
    for record in d['segments']:
        assert sha(record['video']) == record['video_sha256']
        assert sha(record['metadata']) == record['metadata_sha256']
        assert sha(record['review']) == record['review_sha256']
        m = read(record['metadata'])
        validate_inputs(Path(record['video']), m, record['review'])
        metas.append(m)
    validate_pair(metas)
    assert meta['sample_id'] == metas[0]['sample_id']
    proof = read(d['proof'])
    assert sha(d['proof']) == d['proof_sha256'] and proof['derived_sha256'] == d['derived_sha256']
    assert proof['decoded_pixel_equality'] is True and len(proof['frame_md5']) == 247
    assert proof['source_video_sha256'] == [r['video_sha256'] for r in d['segments']]
    return True


def validate_seam_review(candidate, meta, path):
    r = read(path)
    assert r['sample_id'] == meta['sample_id'] and r['candidate_sha256'] == sha(candidate)
    assert r['decision'] == 'pass' and r['reviewer'] and r['observation']
    assert set(range(116, 133)).issubset(r['frames_reviewed'])
    required = {'hand_anatomy_continuous', 'object_and_scene_continuous', 'no_jump_cut_or_blend',
                'support_release_before_closure', 'natural_pause_and_motion'}
    assert required <= set(r['checks']) and all(r['checks'][k] == 'pass' for k in required)
    assert r['artifacts']
    for proof in r['artifacts']:
        assert sha(proof['path']) == proof['sha256']


def assemble(place, close, output):
    assert not output.exists() and not output.with_suffix('.json').exists(), 'Never overwrite a candidate'
    videos = [place.resolve(), close.resolve()]
    metas = [read(v.with_suffix('.json')) for v in videos]
    validate_pair(metas)
    records = []
    for v, m in zip(videos, metas):
        rp = ROOT/'outputs/reviews'/m['sample_id']/v.stem/'segment_review.json'
        validate_inputs(v, m, rp)
        records.append(dict(video=str(v), video_sha256=sha(v), metadata=str(v.with_suffix('.json')),
                            metadata_sha256=sha(v.with_suffix('.json')), review=str(rp), review_sha256=sha(rp)))
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.stem+'.writing.mp4')
    start = time.monotonic()
    # Drop only the duplicate shared-state first frame of the second segment.
    # No blending, time warp, interpolation or generated replacement pixels.
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-n', '-threads', '2', '-i', str(place),
                    '-threads', '2', '-i', str(close), '-filter_complex_threads', '1',
                    '-filter_complex', '[0:v]trim=start_frame=0:end_frame=124,setpts=PTS-STARTPTS[a];'
                    '[1:v]trim=start_frame=1:end_frame=124,setpts=PTS-STARTPTS[b];[a][b]concat=n=2:v=1:a=0[v]',
                    '-map', '[v]', '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-qp', '0',
                    '-pix_fmt', 'yuv420p', '-threads', '4', '-movflags', '+faststart', str(temp)], check=True)
    expected = hashes(place, 125) + hashes(close, 125)[1:]
    actual = hashes(temp, 248)
    assert len(expected) == 247 and actual == expected, 'Retained decoded pixels or frame order differ'
    temp.replace(output)
    proof = dict(source_video_sha256=[r['video_sha256'] for r in records], derived_sha256=sha(output),
                 decoded_pixel_equality=True, pixel_format='yuv420p', frame_md5=actual,
                 observation='Every retained decoded frame equals its original segment frame. This does not prove seam quality.')
    pp = output.with_suffix('.pixel_proof.json'); pp.write_text(json.dumps(proof, indent=2)+'\n')
    job = copy.deepcopy(metas[0]['job_snapshot'])
    job.pop('task_segment'); job.pop('segment_provenance')
    job.pop('prompt_file'); job['input_sha256'].pop('prompt')
    job['human_last_frame'] = metas[1]['job_snapshot']['human_last_frame']
    job['input_sha256']['human_last_frame'] = metas[1]['job_snapshot']['input_sha256']['human_last_frame']
    job['last_frame_review'] = metas[1]['job_snapshot']['last_frame_review']
    job.update(duration_seconds=247/24, reference_mode='assembled_reviewed_segments',
               motion_policy='natural_task_v9_rigid_segmented', assembled_from=records)
    result = {k: metas[0][k] for k in ['sample_id', 'source_video', 'human_first_frame', 'fps', 'height', 'width']}
    result.update(artifact_kind='segmented_task', source_review_video=job['source_review_video'],
                  motion_policy='natural_task_v9_rigid_segmented', job_snapshot=job, frames=247,
                  output=str(output.resolve()), acceptance='pending', seam_review_required=True,
                  source_segment_steps=[50, 50], postprocess_seconds=time.monotonic()-start,
                  created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  derivation=dict(segments=records, frame_mapping=[dict(phase='place', start=0, end_exclusive=124),
                                  dict(phase='close', start=1, end_exclusive=124)], additional_h3_inferences=0,
                                  source_h3_inferences=2, proof=str(pp.resolve()), proof_sha256=sha(pp),
                                  derived_sha256=sha(output), audio='Omitted; manipulation review is visual.'))
    validate_derivation(output, result)
    output.with_suffix('.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(output=str(output), decision='pending', frames=247, seam_frame=124)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--place', type=Path, required=True); p.add_argument('--close', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); assemble(a.place, a.close, a.output)
