"""Compile reviewed inputs and run the existing H3 backend without a chat worker."""
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .backend import ROOT
from .batches import read, write


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compile_job(batch_path, sample):
    batch_path = Path(batch_path).resolve()
    frozen = batch_path.parent/'frozen_pipeline.json'
    if frozen.exists():
        for item in read(frozen)['files']:
            if sha(item['path']) != item['sha256']:
                raise ValueError('Frozen batch code changed: '+item['path'])
    batch = read(batch_path)
    row = next(r for r in batch['rows'] if r['id'] == sample)
    # Recheck the current inventory as well as the original batch selection.
    settings = read(ROOT / 'config/pipeline.json')
    inventory = read(ROOT / settings['accepted_inventory'])['selected']
    if row['state'] == 'reused' or any(r['id'] == sample for r in inventory):
        raise ValueError('This episode already has an accepted video; reuse it')
    folder = batch_path.parent / sample
    if (folder / 'result.json').exists():
        raise ValueError('Episode already completed; retries require a separate retry plan')
    if (folder / 'inputs_withdrawn.json').exists():
        raise ValueError('Input approval was withdrawn; preserve this attempt and prepare a revision')
    source = read(folder / 'source_review.json')
    inputs = read(folder / 'inputs.json')
    if source.get('sample_id') != sample or source.get('decision') != 'pass':
        raise ValueError('An actual source review is required')
    if not source.get('frames_reviewed') or not source.get('contact_observation'):
        raise ValueError('Source observations are missing')
    video = folder / 'robot.mp4'
    if source['source_sha256'] != sha(video):
        raise ValueError('Source video changed after review')
    mode = source.get('reference_mode', 'first_last_frame')
    revision = batch.get('preparation_revision')
    from .source_contract import REVISION as SOURCE_REVISION, CANVAS_REVISION, CONTACT_CFG_REVISION, validate_source, validate_comparisons, validate_canvas
    source_revision = revision in (SOURCE_REVISION, CANVAS_REVISION, CONTACT_CFG_REVISION)
    contact_revision = revision == 'contact_boundary_20261119'
    if revision in ('anchored_fist_20261118', 'contact_boundary_20261119', SOURCE_REVISION, CANVAS_REVISION, CONTACT_CFG_REVISION):
        if (source.get('preparation_revision') != batch['preparation_revision'] or
                inputs.get('preparation_revision') != batch['preparation_revision'] or
                source.get('prompt_format') != 'h3_shot_v1' or source.get('task') != row['task']):
            raise ValueError('Inputs do not match the batch preparation recipe')
        expected_mode = 'segmented_first_last' if contact_revision and row['task'] == 'bottle_cabinet' else 'first_last_frame'
        if mode != expected_mode:
            raise ValueError('This batch requires FL2VA first/last anchoring, not reference-only images')
        if row['task'] in ('bottle_cabinet', 'cup_drawer'):
            posture = inputs.get('opening_contact_posture', {})
            if (posture.get('decision') != 'pass' or not posture.get('observation') or
                    posture.get('first_sha256') != inputs['first']['sha256'] or
                    posture.get('visibility') not in ('visible_curled', 'outside_source_crop')):
                raise ValueError('Actually inspect the opening RIGHT empty fist before generation')
    if mode not in ('first_last_frame', 'event_images', 'segmented_first_last'):
        raise ValueError('Unsupported reference mode')
    states = ('first', 'contact', 'last') if mode in ('event_images', 'segmented_first_last') else ('first', 'last')
    for state in states:
        image = inputs[state]
        if image['decision'] != 'pass' or not image.get('observation') or sha(image['path']) != image['sha256']:
            raise ValueError('Missing, changed or unreviewed ' + state + ' image')
    if contact_revision or source_revision:
        from .segments import validate_input_geometry
        validate_input_geometry(inputs, source, states)
    if source_revision:
        validate_source(source)
        validate_comparisons(inputs, source)
    if revision in (CANVAS_REVISION, CONTACT_CFG_REVISION):
        validate_canvas(inputs, source)
    if mode == 'segmented_first_last':
        if not contact_revision or row['task'] != 'bottle_cabinet':
            raise ValueError('Segmented mode requires the bottle contact-boundary recipe')
        from .segments import compile_pair
        return compile_pair(batch_path, row, source, inputs)
    events = []
    if mode == 'event_images':
        contact = inputs['contact']
        if (contact.get('source_frame') not in source['frames_reviewed'] or
                not 0 < contact.get('time_seconds', -1) < source['human_duration_seconds']):
            raise ValueError('Contact reference needs an inspected source frame and valid event time')
        events = [dict(path=contact['path'], sha256=contact['sha256'],
                       role='the already-curled RIGHT hand in dorsal-finger closing contact',
                       time_seconds=contact['time_seconds']),
                  dict(path=inputs['last']['path'], sha256=inputs['last']['sha256'],
                       role='the completed closed-furniture state',
                       time_seconds=source['human_duration_seconds'])]
    prompt = ('A continuous first-person human task demonstration. ' + source['motion_text'] +
              ' Keep the source camera projection, crop and furniture scale throughout; do not follow the moving hand with the camera. '
              'Natural human speed, one successful operation, no empty grasp or repeated attempt. '
              'Maintain object identity, supported placement, correct anatomical hands and realistic contact. '
              'No added props, extra limbs, cuts, zoom, or post-task gestures. End in the provided final state.')
    if source.get('prompt_format') == 'h3_shot_v1':
        from .prompts import video_prompt
        pair = inputs.get('pair_review', {})
        if pair.get('decision') != 'pass' or not pair.get('observation'):
            raise ValueError('Actually compare the conditioning images as a pair before generation')
        prompt = video_prompt(source, events)
    prompt_path = folder / 'prompt.txt'
    job_path = batch_path.parent / 'jobs' / (sample + '.json')
    job = dict(id=sample, task=row['task'], model_variant='Ref2VA' if events else 'FL2VA', reference_mode=mode,
               source_video=str(video), source_review_video=str(video), prompt_file=str(prompt_path),
               human_first_frame=inputs['first']['path'], human_last_frame=inputs['last']['path'],
               last_frame_review=inputs['last'], source_success_review=dict(evidence=str(folder / 'source_review.json')),
               duration_seconds=source['human_duration_seconds'], width=1152, height=768,
               motion_policy='source_faithful_natural_timing',
               input_sha256=dict(source=sha(video), conditioning=sha(video),
                                 human_first_frame=inputs['first']['sha256'], human_last_frame=inputs['last']['sha256'],
                                 prompt=hashlib.sha256(prompt.encode()).hexdigest()),
               recipe=batch['recipe'], source_review=str(folder / 'source_review.json'))
    if events:
        job['event_images'] = events
        job['contact_frame_review'] = inputs['contact']
    if revision == CONTACT_CFG_REVISION and row['task'] in ('bottle_cabinet', 'cup_drawer'):
        from .prompts import CLOSURE_NEGATIVE_PROMPT
        job.update(guidance_scale=1.5, negative_prompt=CLOSURE_NEGATIVE_PROMPT)
    if source.get('prompt_format'):
        job['prompt_format'] = source['prompt_format']
        job['preparation_revision'] = source['preparation_revision']
    if job_path.exists():
        if read(job_path) != job or prompt_path.read_text() != prompt:
            raise ValueError('Compiled request changed; keep the prior attempt and create a revision')
    else:
        prompt_path.write_text(prompt)
        write(job_path, job)
    return job_path


def start(batch_path):
    batch_path = Path(batch_path).resolve()
    # The worker also takes this lock for its complete lifetime.
    with (batch_path.parent / '.start.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        worker_lock = (batch_path.parent / '.worker.lock').open('a+')
        try:
            fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            worker_lock.close()
            return dict(status='already_running', state=str(batch_path.parent / 'worker.json'))
        if not list((batch_path.parent / 'jobs').glob('*.json')):
            raise ValueError('No reviewed, compiled jobs are ready')
        # Inherit the held lock: closes the parent/child startup race.
        with (batch_path.parent / 'worker.log').open('a') as log:
            command = [sys.executable, '-m', 'human_video', 'worker', '--batch', str(batch_path),
                       '--lock-fd', str(worker_lock.fileno())]
            proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, pass_fds=(worker_lock.fileno(),))
        worker_lock.close()
        return dict(status='started', pid=proc.pid, log=str(batch_path.parent / 'worker.log'))


def worker(batch_path, lock_fd):
    batch_path = Path(batch_path).resolve()
    folder = batch_path.parent
    batch = read(batch_path)
    lock = os.fdopen(lock_fd, 'a+')
    active = {}
    queue = ROOT / 'scripts/queue_h3.py'
    dependencies = ['queue_h3_stable.py', 'stable_vram_admission.py',
                    'project_gpu_reservations.py', 'host_memory_admission.py']
    policy = folder / 'resources.json'
    write(policy, dict(queue_path=str(queue), queue_sha256=sha(queue), memory_cap_gib=28,
                       extra_headroom_gib=10, stable_seconds=90, maximum_sample_gap_seconds=45,
                       maximum_retry_oom=1, dependencies=[dict(path=str(ROOT/'scripts'/x), sha256=sha(ROOT/'scripts'/x))
                                                       for x in dependencies]))
    tag = batch['recipe'] + '_' + folder.name
    while True:
        for sid, (proc, log) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            log.close()
            sample_dir = folder / sid
            candidate = ROOT / 'outputs/candidates' / sid / (tag + '_seed20261026.mp4')
            state = dict(sample_id=sid, exit_code=code, state='runtime_failed', candidate=str(candidate))
            try:
                if code == 0 and candidate.exists() and read(candidate.with_suffix('.json')).get('elapsed_seconds', 0) > 0:
                    subprocess.run([sys.executable, str(ROOT/'scripts/prepare_candidate_review.py'),
                                    '--candidate', str(candidate), '--sample', sid], check=True)
                    for name, target in [('human.mp4', candidate), ('human.json', candidate.with_suffix('.json')),
                                         ('comparison.mp4', ROOT/'outputs/reviews'/sid/candidate.stem/'sim_and_human.mp4')]:
                        link = sample_dir / name
                        if not link.exists():
                            link.symlink_to(os.path.relpath(target, sample_dir))
                    state['state'] = 'needs_video_review'
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                state['state'] = 'review_preparation_error'
                state['error'] = str(exc)
            write(sample_dir / 'run.json', state)
            if state['state'] == 'runtime_failed':
                write(sample_dir / 'result.json', state)
            del active[sid]
        stopping = (folder / 'STOP').exists() or (ROOT / 'STOP').exists()
        ready = []
        if not stopping:
            accepted = {r['id'] for r in read(ROOT/read(ROOT/'config/pipeline.json')['accepted_inventory'])['selected']}
            for row in batch['rows']:
                sid = row['id']
                if (sid in accepted or sid in active or row['state'] == 'reused' or
                        (folder/sid/'result.json').exists() or (folder/sid/'run.json').exists()):
                    continue
                if (folder/'jobs'/(sid+'.json')).exists():
                    ready.append(sid)
        for sid in ready[:max(0, 2-len(active))]:
            # Revalidate reviewed input hashes immediately before queuing.
            compile_job(batch_path, sid)
            name = tag + '_' + sid
            command = [sys.executable, str(ROOT/'scripts/queue_h3_stable.py'), '--queue-path', str(queue),
                       '--policy', str(policy), '--', '--name', name, '--gpus', '0,1,2,3,4,5,6,7',
                       '--gpu-count', '4', '--ulysses-degree', '4', '--allow-ring3-fallback',
                       '--allow-ulysses2-fallback', '--share-project-gpus', '--memory-gib', '28',
                       '--retry-oom', '1', '--candidate', tag, '--job-dir', str(folder/'jobs'), '--ids', sid]
            if read(folder/'jobs'/(sid+'.json')).get('reference_mode') == 'segmented_first_last':
                command = [sys.executable, '-m', 'human_video.segments', '--batch', str(batch_path), '--sample', sid]
            log = (folder/sid/'queue.log').open('a')
            proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            active[sid] = proc, log
            write(folder/sid/'run.json', dict(sample_id=sid, state='queued', queue_pid=proc.pid,
                                            queue_state=str(ROOT/'logs'/(name+'_queue.json'))))
        write(folder/'worker.json', dict(pid=os.getpid(), active=list(active),
              state='running' if active else 'stopped' if stopping else 'finished_ready_jobs',
              updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(), automatic_chat=False))
        if not active:
            break
        time.sleep(30)
    lock.close()


def record_result(batch_path, sample, review_path):
    """Record a real full-video review and update only this episode's batch outcome."""
    from .reviews import record
    batch_path = Path(batch_path).resolve()
    row = next(r for r in read(batch_path)['rows'] if r['id'] == sample)
    if row['state'] == 'reused':
        raise ValueError('Reuse is not a new video result')
    folder = batch_path.parent / sample
    run = read(folder/'run.json')
    review = read(review_path)
    if review['sample_id'] != sample or run['state'] != 'needs_video_review':
        raise ValueError('No matching completed video is ready for review')
    proof = record(review_path, Path(run['candidate']), commit=True)
    if review['decision'] == 'pass':
        add_accepted(row, run['candidate'], proof['review'], folder)
    write(folder/'result.json', dict(sample_id=sample, state='pass' if review['decision']=='pass' else 'video_failed',
          review=str(Path(review_path).resolve()), candidate=run['candidate'], recording=proof))
    return proof


def add_accepted(row, candidate, review_path, folder):
    """Preserve existing accepted episodes and add one newly reviewed unique episode."""
    candidate, review_path = Path(candidate), Path(review_path)
    inventory_path = ROOT/'runs/accepted.json'
    inventory_path.parent.mkdir(parents=True, exist_ok=True)
    with (inventory_path.parent/'.inventory.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        settings_path = ROOT/'config/pipeline.json'
        settings = read(settings_path)
        current = read(ROOT/settings['accepted_inventory'])
        selected = list(current['selected'])
        if not any(r['id'] == row['id'] for r in selected):
            source, comparison = folder/'robot.mp4', folder/'comparison.mp4'
            selected.append(dict(id=row['id'],task=row['task'],candidate=str(candidate),
                candidate_sha256=sha(candidate),review=str(review_path),review_sha256=sha(review_path),
                source=str(source),source_sha256=sha(source),comparison=str(comparison),
                comparison_sha256=sha(comparison),status='strict_source_fidelity_v3_sequential',
                frames=read(candidate.with_suffix('.json'))['frames'],batch=str(folder.parent/'batch.json')))
        write(inventory_path,dict(selected=selected,unique_episodes=len(selected),
              counts={t:sum(r['task']==t for r in selected) for t in ['bottle_cabinet','cup_drawer','plate_bowl','tray_plate']},
              updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
              original_inventory='outputs/strict_reaudit_20261110/strict_accepted_inventory_20261116.json'))
        settings['accepted_inventory'] = str(inventory_path.relative_to(ROOT))
        write(settings_path,settings)


def record_failure(batch_path, sample, stage, reason):
    batch_path = Path(batch_path).resolve()
    row = next(r for r in read(batch_path)['rows'] if r['id'] == sample)
    folder = batch_path.parent / sample
    if row['state'] == 'reused' or (folder/'run.json').exists() or (folder/'result.json').exists():
        raise ValueError('Cannot replace reused, running or completed work')
    if stage not in {'source', 'input'} or not reason.strip():
        raise ValueError('Source/input stage and actual observations are required')
    result = dict(sample_id=sample,state=stage+'_failed',observation=reason,
                  recorded_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    write(folder/'result.json',result)
    return result
