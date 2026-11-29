"""Live, content-addressed withdrawal checks. No visual verdicts are inferred."""
import hashlib
import json
from pathlib import Path


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def segment_withdrawal(root, candidate):
    candidate = Path(candidate).resolve()
    digest = sha(candidate)
    for path in (Path(root) / 'outputs/reviews').glob('*/*/segment_adjudication.json'):
        a = read(path)
        if a.get('candidate_sha256') != digest:
            continue
        assert a['schema'] == 'segment_pass_withdrawal_v1', 'Invalid withdrawal schema'
        assert a['decision'] in ('reject', 'uncertain'), 'Invalid withdrawal decision'
        assert a.get('withdraws_reuse') is True or a.get('blocks_future_assembly') is True
        assert a['reviewer'] and a['reviewed_utc'] and a['observation'] and a['failure_codes']
        assert sha(a['candidate']) == digest, 'Changed withdrawn segment'
        old = a['supersedes']
        assert sha(old['path']) == old['sha256'], 'Changed superseded segment review'
        previous = read(old['path'])
        assert previous['decision'] == 'pass' and previous['candidate_sha256'] == digest
        assert a['frames_reinspected'] and a['affected_checks'] and a['evidence']
        for e in a['evidence']:
            assert sha(e['path']) == e['sha256'], 'Changed withdrawal evidence'
        return dict(path=str(path), sha256=sha(path), decision=a['decision'],
                    candidate_sha256=digest, failure_codes=a['failure_codes'])
    return None


def assert_segment_reusable(root, candidate):
    withdrawal = segment_withdrawal(root, candidate)
    assert withdrawal is None, 'Segment withdrawn: ' + str(withdrawal)


def assert_derivation_reusable(root, meta):
    for part in meta.get('derivation', {}).get('segments', []):
        assert_segment_reusable(root, part['video'])


def assert_publishable(root, candidate):
    from visual_adjudication import candidate_adjudication
    candidate = Path(candidate).resolve()
    meta = read(candidate.with_suffix('.json'))
    assert not candidate_adjudication(Path(root), candidate, meta['sample_id']), 'Candidate withdrawn'
    assert_derivation_reusable(root, meta)
