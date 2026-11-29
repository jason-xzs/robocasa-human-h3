"""Append-only withdrawal of an earlier visual PASS; never upgrade an outcome."""
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def candidate_adjudication(root, candidate, sample_id=None):
    """Validate an append-only withdrawal for status and publication consumers."""
    root, candidate = Path(root), Path(candidate).resolve()
    from quality_policy import policy_withdrawal
    review_path = root/'outputs/reviews'/(sample_id or candidate.parent.name)/candidate.stem/'acceptance.json'
    withdrawal = policy_withdrawal(root, sha(candidate), read(review_path) if review_path.exists() else None)
    if withdrawal:
        return withdrawal
    sid = sample_id or read(candidate.with_suffix('.json'))['sample_id']
    folder = root/'outputs/reviews'/sid/candidate.stem
    path = folder/'adjudication.json'
    if not path.exists():
        return None
    a = read(path)
    original = folder/'acceptance.json'
    row = dict(id=sid, state='pass', candidate=str(candidate), review=str(original),
               review_sha256=sha(original), failure_codes=[])
    return apply_adjudication(root, a['round'], row)


def apply_adjudication(root, number, row):
    if not row.get('candidate'):
        return row
    candidate = Path(row['candidate']).resolve()
    path = root/'outputs/reviews'/row['id']/candidate.stem/'adjudication.json'
    if not path.exists():
        return row
    a = read(path)
    assert a['schema'] == 'visual_pass_withdrawal_v1'
    assert a['round'] == number and a['sample_id'] == row['id']
    assert a['decision'] in ('reject', 'uncertain') and a['withdraws_publication'] is True
    assert a['reviewer'] and a['reviewed_utc'] and a['observation'] and a['failure_codes']
    assert row['state'] == 'pass', 'Withdrawal only applies to the recorded original PASS'
    assert Path(a['candidate']).resolve() == candidate and a['candidate_sha256'] == sha(candidate)
    original = a['supersedes']
    assert Path(original['path']).resolve() == Path(row['review']).resolve()
    assert original['sha256'] == row['review_sha256'] == sha(original['path'])
    old = read(original['path'])
    assert old['decision'] == 'pass' and old['candidate_sha256'] == a['candidate_sha256']
    meta = read(candidate.with_suffix('.json')); job = meta['job_snapshot']
    assert Path(a['source_video']).resolve() == Path(job['source_review_video']).resolve()
    assert a['source_video_sha256'] == job['input_sha256']['source'] == sha(a['source_video'])
    assert a['candidate_frames_reinspected'] and all(
        type(i) is int and 0 <= i < meta['frames'] for i in a['candidate_frames_reinspected'])
    assert a['affected_checks'] and set(a['affected_checks']) <= set(old['checks'])
    for c in a['affected_checks'].values():
        assert c['decision'] == a['decision'] and c['observation']
    assert a['evidence']
    for e in a['evidence']:
        assert sha(e['path']) == e['sha256'], 'Changed adjudication evidence'
    return dict(row, original_state='pass', state='quality_'+a['decision'],
                adjudication=str(path), adjudication_sha256=sha(path),
                failure_codes=sorted(set(row.get('failure_codes', [])+a['failure_codes'])),
                publication_withdrawn=True)


def package_adjudication(root, row):
    if not row.get('adjudication'):
        return {}
    path = Path(row['adjudication']); assert sha(path) == row['adjudication_sha256']
    a = read(path); video = Path(row['candidate']); assert sha(video) == a['candidate_sha256']
    assert row['state'] == 'quality_'+a['decision'] and a['withdraws_publication']
    prefix = f"nonaccepted/{row['id']}/withdrawn_full"
    files = {f'{prefix}/human.mp4': video, f'{prefix}/adjudication.json': path,
             f'{prefix}/original_acceptance_superseded.json': Path(a['supersedes']['path'])}
    for e in a['evidence']:
        p = Path(e['path']).resolve(); assert sha(p) == e['sha256']
        files[f'{prefix}/evidence/{p.relative_to(root)}'] = p
    pair = Path(row['comparison']); proof = read(pair.with_suffix('.json'))
    assert proof['sha256'] == sha(pair) and Path(proof['right']).resolve() == video.resolve()
    assert Path(proof['left']).resolve() == Path(a['source_video']).resolve()
    files[f'{prefix}/SIM_left_H3_right.mp4'] = pair
    files[f'{prefix}/comparison.json'] = pair.with_suffix('.json')
    return files
