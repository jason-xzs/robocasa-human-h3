"""Sequential episode batches: reuse successes, generate missing videos, retry failures."""
import datetime as dt
import json
from pathlib import Path

TASKS = ('bottle_cabinet', 'cup_drawer', 'plate_bowl', 'tray_plate')
FAILURES = {'source_failed', 'input_failed', 'video_failed', 'runtime_failed'}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def plan(root, start=0, size=10, tasks=TASKS):
    root = Path(root).resolve()
    if start < 0 or size != 10 or not tasks or len(set(tasks)) != len(tasks) or not set(tasks) <= set(TASKS):
        raise ValueError('Use ten consecutive episodes and distinct supported tasks')
    settings = read(root / 'config/pipeline.json')
    accepted = {r['id']: r for r in read(root / settings['accepted_inventory'])['selected']}
    # A small migration registry prevents regenerating accepted episodes whose
    # media remain on the original server. It is not an exportable inventory.
    if settings.get('known_accepted_inventory'):
        for row in read(root/settings['known_accepted_inventory'])['selected']:
            accepted.setdefault(row['id'], row)
    provenance = read(root / 'datasets/gr1/provenance.json')
    folder = root / 'runs' / f'batch_{start:06d}'
    path = folder / 'batch.json'
    if path.exists():
        prior = read(path)
        if prior['start'] != start or prior['size'] != size or prior['tasks'] != list(tasks):
            raise ValueError('Existing batch has different selection')
        return path
    rows = []
    for task in tasks:
        dataset = provenance['tasks'][task]
        base = root / 'datasets/gr1' / dataset
        info = read(base / 'meta/info.json')
        episodes = {r['episode_index']: r for r in
                    (json.loads(line) for line in (base / 'meta/episodes.jsonl').read_text().splitlines())}
        for index in range(start, start + size):
            if index not in episodes:
                raise ValueError(f'{task}: official episode {index} is absent; no replacement selected')
            sid = f'{task}_ep{index:06d}'
            fields = dict(episode_index=index, episode_chunk=index // info['chunks_size'],
                          video_key='observation.images.ego_view')
            files = [f"{dataset}/{info[key].format(**fields)}" for key in ('video_path', 'data_path')]
            row = dict(id=sid, task=task, episode_index=index, official_episode=episodes[index],
                       files=files, source_video=str(root / 'datasets/gr1' / files[0]),
                       robot_episode=str(root / 'datasets/gr1' / files[1]),
                       state='reused' if sid in accepted else 'pending_source')
            if sid in accepted:
                row['accepted'] = accepted[sid]
            rows.append(row)
    write(path, dict(created_utc=dt.datetime.now(dt.timezone.utc).isoformat(), start=start,
                     size=size, tasks=list(tasks), repo=provenance['repo'], revision=provenance['revision'],
                     selection='consecutive official episode_index; no randomization or quality filtering',
                     recipe=settings['recipe'],
                     preparation_revision=settings.get('preparation_revision'), rows=rows))
    write(root / 'runs/current.json', dict(batch=str(path), next_start=start + size))
    return path


def status(path):
    path = Path(path).resolve()
    batch = read(path)
    rows = []
    for row in batch['rows']:
        value = dict(row)
        result = path.parent / row['id'] / 'result.json'
        if row['state'] != 'reused' and result.exists():
            recorded = read(result)
            if recorded.get('sample_id') != row['id'] or recorded.get('state') not in FAILURES | {'pass'}:
                raise ValueError('Invalid result: ' + str(result))
            value.update(state=recorded['state'], result=str(result))
        elif row['state'] != 'reused':
            folder = path.parent / row['id']
            if (folder / 'run.json').exists():
                run = read(folder / 'run.json')
                value['phase'] = run['state']
                if run.get('queue_state') and Path(run['queue_state']).exists():
                    value['queue_state'] = read(run['queue_state'])['status']
            elif (path.parent / 'jobs' / (row['id'] + '.json')).exists():
                value['phase'] = 'ready_for_generation'
            elif (folder / 'inputs.json').exists():
                value['phase'] = 'needs_compile'
            elif (folder / 'source_review.json').exists():
                value['phase'] = 'needs_human_images'
            elif (folder / 'source.json').exists():
                value['phase'] = 'needs_source_review'
        rows.append(value)
    counts = {}
    for task in batch['tasks']:
        group = [r for r in rows if r['task'] == task]
        reused = sum(r['state'] == 'reused' for r in group)
        passed = sum(r['state'] == 'pass' for r in group)
        failed = sum(r['state'] in FAILURES for r in group)
        pending = len(group) - reused - passed - failed
        input_failed = sum(r['state'] == 'input_failed' for r in group)
        source_failed = sum(r['state'] == 'source_failed' for r in group)
        video_failed = sum(r['state'] == 'video_failed' for r in group)
        runtime_failed = sum(r['state'] == 'runtime_failed' for r in group)
        generated = passed + video_failed
        counts[task] = dict(selected=len(group), reused=reused, newly_passed=passed,
                            failed=failed, pending=pending,
                            source_failed=source_failed, input_failed=input_failed,
                            video_failed=video_failed, runtime_failed=runtime_failed,
                            videos_reviewed=generated,
                            batch_success_rate=(reused + passed) / len(group) if not pending else None,
                            new_episode_success_rate=passed / (passed + failed)
                            if not pending and passed + failed else None,
                            generated_video_success_rate=passed / generated
                            if not pending and generated else None,
                            # Compatibility alias; includes pre-generation failures.
                            new_generation_success_rate=passed / (passed + failed)
                            if not pending and passed + failed else None)
    return dict(batch=str(path), tasks=counts, rows=rows)


def retry_plan(previous, current, output):
    """Only failed previous episodes of tasks whose completed new-batch rate improved."""
    before, after = status(previous), status(current)
    rows = []
    for task, old in before['tasks'].items():
        new = after['tasks'].get(task, {})
        a, b = old['new_episode_success_rate'], new.get('new_episode_success_rate')
        if old['pending'] or new.get('pending', 1) or a is None or b is None or b <= a:
            continue
        for row in before['rows']:
            if row['task'] == task and row['state'] in FAILURES:
                retry = {k: v for k, v in row.items() if k not in {'result', 'phase', 'queue_state'}}
                retry.update(previous_result=row['result'], prior_rate=a,
                             current_rate=b, state='pending_source')
                rows.append(retry)
    output = Path(output)
    if output.exists():
        raise ValueError('Retry plan already exists; do not overwrite results')
    current_batch = read(current)
    write(output, dict(previous=str(Path(previous).resolve()), current=str(Path(current).resolve()),
                       tasks=[t for t in current_batch['tasks'] if any(r['task']==t for r in rows)],
                       repo=current_batch['repo'], revision=current_batch['revision'],
                       recipe=current_batch['recipe'],
                       preparation_revision=current_batch.get('preparation_revision'),
                       kind='retry', rows=rows,
                       note='Only earlier failures after improvement. Re-prepare and review inputs with the current recipe; original results stay unchanged.'))
    return output
