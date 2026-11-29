"""Live release policy overrides historical PASS without altering frozen records."""
import json
from pathlib import Path


def effective_schema(root, historical):
    path = Path(root) / 'config/acceptance_current.json'
    return json.loads(path.read_text()) if path.exists() else historical


def assert_release_open(root):
    path = Path(root) / 'config/QUALITY_HOLD.json'
    if path.exists():
        raise ValueError('Quality hold: ' + json.loads(path.read_text())['reason'])


def policy_withdrawal(root, candidate_digest, report=None):
    """A policy withdrawal is pending re-review, not an invented visual failure."""
    root = Path(root)
    for path in sorted((root / 'config/quality_revocations').glob('*.json')):
        record = json.loads(path.read_text())
        entry = record.get('candidates', {}).get(candidate_digest)
        if not entry:
            continue
        # A new policy review may supersede the withdrawal. Its checks/evidence
        # are still validated independently by the publication gate.
        current = effective_schema(root, {})
        if (report and report.get('policy_version') == current.get('policy_version')
                and report.get('reviewed_utc', '') > record['withdrawn_utc']
                and report.get('decision') == 'pass'
                and report.get('candidate_sha256') == candidate_digest):
            continue
        return dict(state='quality_withdrawn_pending_strict_review',
                    publication_withdrawn=True, visual_failure_established=False,
                    candidate_sha256=candidate_digest, reason=record['reason'],
                    policy_revocation=str(path), **entry)
    return None
