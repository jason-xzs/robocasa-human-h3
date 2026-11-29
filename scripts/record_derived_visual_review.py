#!/usr/bin/env python3
"""Record an explicitly authored full-task review after segment and seam gates.

This checks evidence integrity; it never supplies a visual verdict. Original
segment pixels may be reviewed in the segments, with the joined seam reviewed
separately. The validated decoded-frame proof binds those observations to output.
"""
import argparse
import copy
import datetime as dt
import fcntl
import json
import os
from pathlib import Path

from segmented_artifact_validation import validate_derivation, validate_seam_review
from batch_pipeline import acceptance_errors
from record_visual_review import ROOT, read, require, sha, time_range, video_info
from review_packet_integrity import complete_sheets


def validate(review, candidate, folder, schema):
    candidate = Path(candidate).resolve()
    meta = read(candidate.with_suffix('.json'))
    validate_derivation(candidate, meta)
    validate_seam_review(candidate, meta, folder/'seam_review.json')
    require(review['sample_id'] == meta['sample_id'], 'Sample mismatch')
    require(review.get('reviewer') and review.get('reviewed_utc') and review.get('review_scope'),
            'Explicit reviewer, time and actual observation scope required')
    require(not review.get('failure_codes'), 'PASS conflicts with failure codes')
    require(set(review['checks']) == set(schema['checks']), 'All schema slots required')
    require(not acceptance_errors(review, candidate, schema), 'Full-task PASS evidence incomplete')
    source = Path(meta['job_snapshot']['source_review_video'])
    require(sha(source) == meta['job_snapshot']['input_sha256']['source'], 'Source changed')
    human_info, source_info = video_info(candidate), video_info(source)
    require(all(human_info[k] == meta[k] for k in ['frames', 'fps', 'width', 'height']),
            'Stream disagrees with metadata')
    for name, check in review['checks'].items():
        for evidence in check['evidence']:
            time_range(evidence['source_time_seconds'], source_info['duration'], name+' source')
            if not (name == 'source_task_success' and evidence['human_time_seconds'] is None):
                time_range(evidence['human_time_seconds'], human_info['duration'], name+' human')
    require(complete_sheets(folder/'all_frames/index.json', sha(candidate), meta['frames']),
            'Incomplete/stale joined frame packet')
    ref = review['zero_wam_reference']
    require(sha(ref['video']) == ref['sha256'] and Path(ref['evidence']).is_file(),
            'Reference missing or changed')
    paths = review.get('review_artifacts', [])
    require(paths and all(Path(p).is_file() for p in paths), 'Evidence files missing')
    required = [folder/'seam_review.json', Path(meta['derivation']['proof'])]
    required += [Path(s['review']) for s in meta['derivation']['segments']]
    require(set(map(str, required)) <= set(paths), 'Segment, seam or pixel proof not cited')
    return dict(candidate_sha256=sha(candidate), source_video=str(source), source_sha256=sha(source),
                human_stream=human_info, source_stream=source_info,
                evidence_sha256={p: sha(p) for p in paths}, automatic_visual_acceptance=False)


def record(review_path, candidate, commit=False):
    review_path, candidate = Path(review_path).resolve(), Path(candidate).resolve()
    supplied = read(review_path)
    folder = ROOT/'outputs/reviews'/supplied['sample_id']/candidate.stem
    proof = validate(supplied, candidate, folder, read(ROOT/'config/acceptance.json'))
    if not commit:
        return dict(valid=True, committed=False, **proof)
    with (folder/'.visual_review.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        output = folder/'acceptance.json'
        prior = read(output)
        require(prior['decision'] == 'pending', 'Never replace a terminal review')
        require(prior['candidate_sha256'] == proof['candidate_sha256'], 'Stale pending template')
        digest = sha(review_path)
        archive = folder/f'visual_submission_{digest}.json'
        with archive.open('xb') as handle:
            handle.write(review_path.read_bytes())
        with (folder/f'acceptance_before_visual_{digest}.json').open('xb') as handle:
            handle.write(output.read_bytes())
        result = copy.deepcopy(supplied)
        result['recording_proof'] = dict(**proof, submission=str(archive), submission_sha256=digest,
            recorder_sha256=sha(__file__), recorded_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        tmp = output.with_name(f'acceptance.{os.getpid()}.tmp')
        with tmp.open('x') as handle:
            handle.write(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
        tmp.replace(output)
    return dict(valid=True, committed=True, decision=result['decision'], review=str(output))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--review', type=Path, required=True)
    p.add_argument('--commit', action='store_true')
    args = p.parse_args()
    print(json.dumps(record(args.review, args.candidate, args.commit), ensure_ascii=False))
