#!/usr/bin/env python3
"""Validate explicitly authored visual observations; never infer a quality verdict.

Default: check only. --commit records a supplied review over a pending template,
with the prior template and exact submitted evidence preserved. Single complete
H3 videos only; bottle segment/seam workflows keep their separate review gates.
"""
import argparse
import copy
import datetime as dt
import fcntl
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

from batch_pipeline import acceptance_errors
from review_packet_integrity import complete_sheets

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def video_info(path):
    streams = json.loads(subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_streams',
        '-of', 'json', str(path)], text=True))['streams']
    stream = streams[0]
    fps = float(Fraction(stream['avg_frame_rate']))
    frames = int(stream['nb_frames'])
    return dict(frames=frames, fps=fps, duration=frames/fps,
                width=stream['width'], height=stream['height'])


def time_range(value, duration, label):
    require(isinstance(value, list) and len(value) == 2, f'{label}: range required')
    require(all(type(x) in (int, float) and math.isfinite(x) for x in value),
            f'{label}: finite numeric timestamps required')
    require(0 <= value[0] <= value[1] <= duration + 1e-6,
            f'{label}: range exceeds actual video duration {duration}')


def validate(review, candidate, folder, schema, *, derived_check=None):
    candidate = Path(candidate).resolve()
    metadata = read(candidate.with_suffix('.json'))
    job = metadata['job_snapshot']
    if derived_check is not None:
        require(metadata.get('artifact_kind') == 'contact_boundary_sequence', 'Unknown derived video')
        derived_check(candidate, metadata)
    else:
        require(not job.get('task_segment') and not metadata.get('artifact_kind'),
                'Use dedicated segment/derived-video review gates')
        require(metadata.get('elapsed_seconds', 0) > 0 and metadata['steps'] == 50,
                'Only complete 50-step videos are eligible')
    require(metadata.get('quantization') is None and
            metadata.get('checkpoint_precision') == 'original mixed BF16/FP32',
            'Unexpected precision')
    digest = sha(candidate)
    require(review['candidate_sha256'] == digest, 'Candidate hash mismatch')
    require(review['sample_id'] == job['id'] == metadata['sample_id'], 'Sample mismatch')
    require(review.get('policy_version') == schema['policy_version'] and
            not review.get('diagnostic'), 'Obsolete policy or diagnostic review')
    decision = review.get('decision')
    require(decision in {'pass', 'reject', 'uncertain'}, 'Explicit final decision required')
    require(review.get('reviewer') and review.get('reviewed_utc') and review.get('review_scope'),
            'Reviewer, timestamp and actual observation scope required')
    source = Path(job['source_review_video'])
    require(sha(source) == job['input_sha256']['source'], 'Changed source video')
    human_info, source_info = video_info(candidate), video_info(source)
    require(all(human_info[k] == metadata[k] for k in ['frames', 'fps', 'width', 'height']),
            'Video metadata disagrees with actual stream')
    checks = review['checks']
    require(set(checks) == set(schema['checks']), 'All schema check slots required')
    for name, check in checks.items():
        require(check['decision'] in schema['decision_values'], f'{name}: invalid decision')
        if check['decision'] == 'pending':
            continue
        require(check.get('evidence'), f'{name}: actual observations required')
        for evidence in check['evidence']:
            require(isinstance(evidence.get('observation'), str) and evidence['observation'].strip(),
                    f'{name}: empty observation')
            time_range(evidence.get('source_time_seconds'), source_info['duration'], name+' source')
            # A source-only success observation legitimately has no human time.
            if not (name == 'source_task_success' and evidence.get('human_time_seconds') is None):
                time_range(evidence.get('human_time_seconds'), human_info['duration'], name+' human')
    if decision != 'pass':
        require(any(c['decision'] == decision for c in checks.values()),
                'Verdict lacks corresponding observed failing/uncertain check')
        require(review.get('failure_codes'), 'Explicit failure/uncertainty codes required')
    else:
        require(not review.get('failure_codes'), 'PASS conflicts with failure codes')
        require(not acceptance_errors(review, candidate, schema), 'Incomplete PASS evidence')
        require(complete_sheets(folder/'all_frames/index.json', digest, metadata['frames']),
                'Missing/stale/incomplete all-frame packet')
        native = read(folder/'native_contacts/index.json')
        require(native['sha256'] == digest and native['resize'] is False and native['sheets'],
                'Missing/stale/native-pixel contact evidence')
        for sheet in native['sheets']:
            require(sheet['frames'] and all(type(f) is int and 0 <= f < metadata['frames']
                                           for f in sheet['frames']), 'Invalid native crop frame')
            require((folder/'native_contacts'/f"{sheet['name']}.jpg").stat().st_size > 0,
                    'Missing native crop sheet')
        reference = review['zero_wam_reference']
        require(sha(reference['video']) == reference['sha256'] and
                Path(reference['evidence']).stat().st_size > 0, 'Changed/missing quality reference')
    evidence_paths = review.get('review_artifacts', [])
    require(evidence_paths and all(Path(p).is_file() for p in evidence_paths),
            'Recorded review artifacts missing')
    return dict(candidate_sha256=digest, source_video=str(source), source_sha256=sha(source),
                human_stream=human_info, source_stream=source_info,
                evidence_sha256={str(p): sha(p) for p in evidence_paths},
                automatic_visual_acceptance=False)


def record(review_path, candidate, commit=False):
    review_path, candidate = Path(review_path).resolve(), Path(candidate).resolve()
    supplied = read(review_path)
    folder = ROOT/'outputs/reviews'/supplied['sample_id']/candidate.stem
    schema = read(ROOT/'config/acceptance.json')
    proof = validate(supplied, candidate, folder, schema)
    if not commit:
        return dict(valid=True, committed=False, decision=supplied['decision'], **proof)
    with (folder/'.visual_review.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        output = folder/'acceptance.json'
        prior = read(output)
        require(prior['decision'] == 'pending', 'Never replace a terminal review')
        require(prior['candidate_sha256'] == proof['candidate_sha256'], 'Stale pending template')
        draft_hash = sha(review_path)
        archive = folder/f'visual_submission_{draft_hash}.json'
        require(not archive.exists(), 'Submission already archived; inspect before retrying')
        with archive.open('xb') as handle:
            handle.write(review_path.read_bytes())
        backup = folder/f'acceptance_before_visual_{draft_hash}.json'
        with backup.open('xb') as handle:
            handle.write(output.read_bytes())
        result = copy.deepcopy(supplied)
        result['recording_proof'] = dict(**proof, submission=str(archive), submission_sha256=draft_hash,
                                        recorder_sha256=sha(__file__),
                                        recorded_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        temporary = output.with_name(f'acceptance.{os.getpid()}.tmp')
        with temporary.open('x') as handle:
            handle.write(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
        temporary.replace(output)
    return dict(valid=True, committed=True, decision=result['decision'], review=str(output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', type=Path, required=True, help='Explicit manually authored observations')
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--commit', action='store_true', help='Record over pending only; preserve all evidence')
    args = parser.parse_args()
    print(json.dumps(record(args.review, args.candidate, args.commit), ensure_ascii=False))
