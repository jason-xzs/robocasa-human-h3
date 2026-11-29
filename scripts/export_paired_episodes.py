#!/usr/bin/env python3
"""Export reviewed human videos with original GR1 episodes; never infer PASS.

All media are ordinary files. Re-running verifies existing bytes instead of
overwriting them. The manifest uses relative paths and can be checked after
moving the directory with --verify. Requires pyarrow and ffprobe.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import pyarrow.parquet as pq


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def require_digest(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f'Checksum mismatch: {path}')
    return actual


def media(path):
    result = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height,r_frame_rate,nb_frames,duration',
        '-of', 'json', str(path)], capture_output=True, text=True, check=True)
    stream = json.loads(result.stdout)['streams'][0]
    numerator, denominator = map(int, stream['r_frame_rate'].split('/'))
    return dict(width=int(stream['width']), height=int(stream['height']),
                fps=numerator / denominator, frames=int(stream['nb_frames']),
                duration_seconds=float(stream['duration']))


def assert_review_publishable(root, candidate, review):
    """A new strict review may resolve a blanket hold, never an actual failure."""
    from segment_reuse_guard import assert_derivation_reusable
    from quality_policy import policy_withdrawal
    from visual_adjudication import apply_adjudication
    candidate = Path(candidate).resolve()
    meta = read(candidate.with_suffix('.json'))
    assert not policy_withdrawal(root, sha(candidate), review), 'Strict re-review required'
    sid = meta['sample_id']
    folder = root/'outputs/reviews'/sid/candidate.stem
    adjudication = folder/'adjudication.json'
    if adjudication.exists():
        a=read(adjudication); old=folder/'acceptance.json'
        withdrawn=apply_adjudication(root,a['round'],dict(id=sid,state='pass',candidate=str(candidate),
            review=str(old),review_sha256=sha(old),failure_codes=[]))
        assert not withdrawn.get('publication_withdrawn'), 'Actual visual failure remains withdrawn'
    assert_derivation_reusable(root,meta)


def collect(root, inventory, rounds):
    selected = {}
    for row in read(inventory)['selected']:
        key = (row['task'], row['source_sha256'])
        if key in selected:
            raise ValueError(f'Duplicate source in selected inventory: {row["id"]}')
        selected[key] = dict(row)
    for folder in rounds:
        cohort = {r['id']: r for r in read(folder.parent / 'cohort.json')['samples']}
        for path in sorted((folder / 'outcomes').glob('*.json')):
            outcome = read(path)
            if outcome['state'] != 'pass':
                continue
            src = cohort[outcome['sample_id']]
            candidate = Path(outcome['candidate']['path'])
            review = outcome['full_video_review']
            require_digest(candidate, outcome['candidate']['sha256'])
            require_digest(review['path'], review['sha256'])
            comparison = root / 'outputs/delivery' / (src['id'] + '_' + candidate.stem + '_SIM_left_H3_right.mp4')
            selected[(src['task'], src['source_reference_sha256'])] = dict(
                id=src['id'], task=src['task'], candidate=str(candidate),
                candidate_sha256=sha(candidate), source=src['source_reference'],
                source_sha256=src['source_reference_sha256'], review=review['path'],
                review_sha256=review['sha256'], comparison=str(comparison),
                comparison_sha256=sha(comparison), status='current_round_full_video_pass')
    return sorted(selected.values(), key=lambda x: (x['task'], x['id']))


def official_plan(root, provenance, sid, task):
    """Resolve pairing directly from official metadata, independent of old sampled plans."""
    prefix = task + '_ep'
    if not sid.startswith(prefix) or not sid[len(prefix):].isdigit():
        raise ValueError('Invalid official episode ID: ' + sid)
    ep = int(sid[len(prefix):])
    dataset = root / 'datasets/gr1' / provenance['tasks'][task]
    info = read(dataset/'meta/info.json')
    episodes = (json.loads(line) for line in (dataset/'meta/episodes.jsonl').read_text().splitlines())
    episode = next((r for r in episodes if r['episode_index']==ep), None)
    if episode is None:
        raise ValueError('Episode absent from pinned metadata: ' + sid)
    fields = dict(episode_chunk=ep//info['chunks_size'], episode_index=ep,
                  video_key='observation.images.ego_view')
    return dict(task=task, source_episode=episode,
                source_video=str(dataset/info['video_path'].format(**fields)),
                source_action_metadata=str(dataset/info['data_path'].format(**fields)))


def export(root, destination, inventory, rounds):
    from quality_policy import assert_release_open
    assert_release_open(root)
    provenance = read(root / 'datasets/gr1/provenance.json')
    rows = collect(root, inventory, rounds)
    destination.mkdir(parents=True, exist_ok=True)
    assets = {}

    def copy(source, relative, expected=None):
        source, target = Path(source), destination / relative
        digest = require_digest(source, expected) if expected else sha(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            require_digest(target, digest)
        else:
            temporary = target.with_name(target.name + '.partial')
            shutil.copy2(source, temporary)
            require_digest(temporary, digest)
            temporary.rename(target)
        assets[str(relative)] = dict(sha256=digest, bytes=target.stat().st_size)
        return str(relative)

    for task, folder in provenance['tasks'].items():
        for name in ['info.json', 'modality.json', 'tasks.jsonl', 'stats.json']:
            copy(root / 'datasets/gr1' / folder / 'meta' / name, Path('metadata') / task / name)
    copy(root / 'datasets/gr1/provenance.json', Path('metadata/download_provenance.json'))
    card = root / 'tmp/gr1_pinned_dataset_card.md'
    if card.exists():
        copy(card, Path('metadata/original_dataset_card.md'))

    exported, seen_episodes = [], set()
    for row in rows:
        sid, task = row['id'], row['task']
        plan = official_plan(root, provenance, sid, task)
        assert plan['task'] == task
        ep = plan['source_episode']['episode_index']
        assert sid == f'{task}_ep{ep:06d}'
        assert (task, ep) not in seen_episodes, f'Duplicate episode: {sid}'
        seen_episodes.add((task, ep))
        folder = provenance['tasks'][task]
        dataset = root / 'datasets/gr1' / folder
        info = read(dataset / 'meta/info.json')
        chunk = ep // info['chunks_size']
        original = dataset / info['video_path'].format(episode_chunk=chunk,
            episode_index=ep, video_key='observation.images.ego_view')
        parquet = dataset / info['data_path'].format(episode_chunk=chunk, episode_index=ep)
        assert original.resolve() == Path(plan['source_video']).resolve()
        assert parquet.resolve() == Path(plan['source_action_metadata']).resolve()
        job = read(Path(row['candidate']).with_suffix('.json'))['job_snapshot']
        assert Path(row['source']).resolve() == Path(job['source_review_video']).resolve()
        review = read(row['review'])
        require_digest(row['candidate'], row['candidate_sha256'])
        require_digest(row['review'], row['review_sha256'])
        # A formerly accepted candidate or one of its component segments may
        # have been withdrawn after the inventory snapshot was created.
        assert_review_publishable(root, Path(row['candidate']), review)
        assert review['decision'] == 'pass' and not review.get('diagnostic', False)
        assert review['sample_id'] == sid and review['candidate_sha256'] == row['candidate_sha256']
        proof = review.get('recording_proof', {})
        assert proof.get('evidence_sha256'), 'Reviewed evidence must be bound'
        for evidence_path, digest in proof['evidence_sha256'].items():
            require_digest(evidence_path, digest)
        from batch_pipeline import acceptance_errors
        errors = acceptance_errors(review, Path(row['candidate']), read(root/'config/acceptance.json'))
        if errors:
            raise ValueError(f'Current release policy rejects {sid}: {errors}')
        robot_meta, human_meta = media(original), media(row['candidate'])
        table = pq.read_table(parquet)
        indices = set(table.column('episode_index').to_pylist())
        assert indices == {ep}, f'Wrong parquet episode: {sid}: {indices}'
        assert table.num_rows == robot_meta['frames'] == plan['source_episode']['length']
        assert robot_meta['fps'] == info['fps']
        for key in ['observation.state', 'action']:
            assert all(len(v) == info['features'][key]['shape'][0] for v in table[key].to_pylist())
        times = table['timestamp'].to_pylist()
        assert all(b > a for a, b in zip(times, times[1:])), f'Nonmonotonic time: {sid}'
        base = Path(task) / f'episode_{ep:06d}'
        files = {}
        for key, source, name, digest in [
            ('human', row['candidate'], 'human.mp4', row['candidate_sha256']),
            ('robot', original, 'robot.mp4', None),
            ('robot_actions', parquet, 'robot.parquet', None),
            ('robot_reference', row['source'], 'robot_reference.mp4', row['source_sha256']),
            ('comparison', row['comparison'], 'sim_left_human_right.mp4', row['comparison_sha256']),
            ('review', row['review'], 'review.json', row['review_sha256'])]:
            files[key] = copy(source, base / name, digest)
        entry = dict(sample_id=sid, task=task, episode_index=ep,
            trajectory_id=plan['source_episode'].get('trajectory_id'), files=files,
            robot=robot_meta, human=human_meta,
            source_episode=plan['source_episode'],
            source_dataset=dict(repo=provenance['repo'], revision=provenance['revision'],
                folder=folder, video_path=str(original.relative_to(root / 'datasets/gr1')),
                parquet_path=str(parquet.relative_to(root / 'datasets/gr1'))),
            pairing='same task and original episode; semantic event order; no frame alignment',
            human_action_labels_available=False, simulator_full_state_available=False,
            review_status=row['status'], review_scope=review.get('review_scope'),
            policy_version=review.get('policy_version'), historical_inventory_entry=row,
            final_robot_reward=table['next.reward'][-1].as_py(),
            final_robot_done=table['next.done'][-1].as_py())
        metadata = base / 'metadata.json'
        write(destination / metadata, entry)
        assets[str(metadata)] = dict(sha256=sha(destination / metadata), bytes=(destination / metadata).stat().st_size)
        entry['metadata'] = str(metadata)
        exported.append(entry)

    manifest = dict(schema='robocasa_human_robot_pairs_v1',
        created_utc=datetime.now(timezone.utc).isoformat(),
        counts=dict(Counter(r['task'] for r in exported)), total=len(exported),
        scope='One reviewed successful human candidate per distinct original robot episode; cross-version inventory, not a pipeline success-rate estimate.',
        files=assets, episodes=exported)
    write(destination / 'manifest.json', manifest)
    (destination / 'manifest.csv').write_text('task,episode_index,sample_id,human,robot,robot_actions,comparison\n' +
        ''.join(','.join([r['task'], str(r['episode_index']), r['sample_id'],
                         *[r['files'][k] for k in ['human', 'robot', 'robot_actions', 'comparison']]]) + '\n' for r in exported))
    (destination / 'README.md').write_text(f'''# RoboCasa human / robot 配对交付

共 {len(exported)} 个不同 robot episode，各任务数量：{manifest['counts']}。
这是跨版本审核通过库存，不代表固定流程的首试成功率；保留每条原审核范围。

每个 `任务/episode_编号/` 包含：
- `human.mp4`：已审核通过的人类视频。
- `robot.mp4`：官方原始 256×256、20fps 视频（含官方留边），原字节保留。
- `robot.parquet`：该 episode 全部原始 action/state、timestamp、reward/done 等字段；不是仅视频，也不是完整 MuJoCo 重放状态。
- `robot_reference.mp4`：生成和审核使用的去留边 SIM 视频。
- `sim_left_human_right.mp4`：左 SIM、右 human 的观看版本。
- `metadata.json`：任务、原 episode/trajectory、文件映射、帧数与出处。
- `review.json`：原通过审核，历史证据绝对路径仅作历史出处；观看/读取配对数据不依赖这些路径。

`manifest.json` / `manifest.csv` 使用相对路径，整个目录可直接搬走。metadata/ 保留原 feature/modality/tasks 和统计说明。
state/action 各44维；切片定义见各任务 modality.json。robot动作对应robot时间轴；human允许更快、自然放稳和省略空抓，**没有human逐帧动作标签或严格时间对齐**。

当前 GR1 数据没有 clean/random 官方分组；已有样本包含物体、容器、纹理与摆放差异。不要将其标注为固定场景 clean 数据。
原始来源：{provenance['repo']}，固定 revision `{provenance['revision']}`；下载时数据卡标注 CC BY 4.0，原文见 metadata/original_dataset_card.md。
不要混用另一个 Teleop-Sim 仓库的数据卡/许可。公开发布时保留 NVIDIA 署名、原始来源及生成/裁切等修改说明；代码和模型许可分别管理。

完整性检查：`python scripts/export_paired_episodes.py --verify /path/to/this_directory`。
''')
    return verify(destination)


def verify(destination):
    manifest = read(destination / 'manifest.json')
    for relative, record in manifest['files'].items():
        path = destination / relative
        if not path.resolve().is_relative_to(destination.resolve()):
            raise ValueError(f'Path escapes bundle: {relative}')
        require_digest(path, record['sha256'])
        assert path.stat().st_size == record['bytes']
    unique = {(x['task'], x['episode_index']) for x in manifest['episodes']}
    assert len(unique) == len(manifest['episodes']) == manifest['total']
    counts = dict(Counter(x['task'] for x in manifest['episodes']))
    assert counts == manifest['counts']
    result = dict(verified_utc=datetime.now(timezone.utc).isoformat(),
                  episodes=manifest['total'], counts=counts,
                  verified_files=len(manifest['files']), errors=0)
    result.update(validation_scope='File integrity and pairing; not visual quality acceptance',
                  release_status=manifest.get('release_status', 'historical_export'),
                  currently_accepted=manifest.get('currently_accepted', manifest['total']))
    write(destination / 'verification.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--inventory', type=Path)
    parser.add_argument('--round', action='append', type=Path, default=[])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--verify', type=Path)
    args = parser.parse_args()
    if args.verify:
        result = verify(args.verify.resolve())
    else:
        if not args.inventory or not args.output:
            parser.error('--inventory and --output are required for export')
        result = export(args.root.resolve(), args.output.resolve(), args.inventory.resolve(),
                        [p.resolve() for p in args.round])
    print(json.dumps(result, ensure_ascii=False, indent=2))
