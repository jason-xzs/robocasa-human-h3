"""Validate CFG requests and bind them to resumable inference fingerprints."""
import hashlib
import json
import math


def guidance_options(job):
    scale = float(job.get('guidance_scale', 1.0))
    negative = job.get('negative_prompt', '')
    if not math.isfinite(scale) or not 1 <= scale <= 3:
        raise ValueError('FL2VA guidance_scale must be finite and between 1 and 3')
    if not isinstance(negative, str):
        raise ValueError('negative_prompt must be text')
    if negative and scale <= 1:
        raise ValueError('Negative text would be ignored at guidance_scale=1')
    return dict(guidance_scale=scale, negative_prompt=negative or None)


def request_signature(payload, options):
    payload = dict(payload)
    # Preserve existing signatures when the original one-pass branch is used.
    if options['guidance_scale'] != 1 or options['negative_prompt']:
        payload['guidance'] = options
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
