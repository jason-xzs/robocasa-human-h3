"""Record current-policy observations without rewriting historical validators."""
import datetime
import fcntl
import json
from pathlib import Path

from .artifacts import bound, once, read, sha
from .backend import ROOT, module


def record(review_path, candidate, commit=False):
    candidate, review_path = Path(candidate).resolve(), Path(review_path).resolve()
    supplied = read(review_path)
    folder = ROOT / 'outputs/reviews' / supplied['sample_id'] / candidate.stem
    validator = module('record_derived_visual_review' if
        read(candidate.with_suffix('.json')).get('artifact_kind') == 'segmented_task'
        else 'record_visual_review')
    if read(candidate.with_suffix('.json')).get('artifact_kind') == 'contact_boundary_sequence':
        from . import segments as validator
    schema = read(ROOT / 'config/acceptance_current.json')
    validate = getattr(validator, 'validate_review', None) or validator.validate
    proof = validate(supplied, candidate, folder, schema)
    if not commit:
        return dict(valid=True, committed=False, decision=supplied['decision'])
    with (folder / '.visual_review.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        output = folder / 'acceptance.json'
        prior = read(output)
        if prior['decision'] != 'pending' or prior['candidate_sha256'] != sha(candidate):
            raise ValueError('Never replace a terminal or stale review; historical re-audits need a separate record')
        submission = once(folder / ('strict_submission_' + sha(review_path) + '.json'), review_path.read_bytes())
        once(folder / ('acceptance_before_strict_' + sha(review_path) + '.json'), output.read_bytes())
        supplied['recording_proof'] = dict(**proof, submission=bound(submission), recorder=bound(__file__),
            validator=bound(validator.__file__), recorded_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        temporary = output.with_suffix('.strict.tmp')
        temporary.write_text(json.dumps(supplied, ensure_ascii=False, indent=2) + '\n')
        temporary.replace(output)
    return dict(valid=True, committed=True, decision=supplied['decision'], review=str(output))
