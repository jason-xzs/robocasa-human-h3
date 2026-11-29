#!/usr/bin/env python3
"""Prepare source-aligned review artifacts without making a human-video quality decision."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--candidate',type=Path,required=True)
p.add_argument('--sample',required=True)
p.add_argument('--diagnostic',action='store_true')
a=p.parse_args()
candidate=a.candidate.resolve()
meta=json.loads(candidate.with_suffix('.json').read_text())
job=meta.get('job_snapshot') or json.loads((ROOT/'config/jobs'/f'{a.sample}.json').read_text())
source=Path(meta.get('source_review_video') or job.get('source_review_video') or job['source_video'])
outdir=ROOT/'outputs'/('diagnostic_reviews' if a.diagnostic else 'reviews')/a.sample/candidate.stem
outdir.mkdir(parents=True,exist_ok=True)
probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(candidate)],text=True))
stream=next(s for s in probe['streams'] if s['codec_type']=='video')
if not a.diagnostic:
    assert meta.get('frames')==int(stream['nb_frames'])
    assert meta.get('width')==stream['width'] and meta.get('height')==stream['height']
    assert stream['avg_frame_rate']=='24/1'
artifact=dict(sample_id=a.sample,candidate=str(candidate),sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
              source=str(source),video_probe=probe,diagnostic=a.diagnostic,acceptance='pending')
(outdir/'artifact.json').write_text(json.dumps(artifact,indent=2)+'\n')
from technical_video_screen import screen
screen(candidate, outdir/'technical_triage.json')
# Independent native playback; the shorter side holds its completed final frame.
comparison=outdir/'sim_and_human.mp4'
if not comparison.exists():
    from render_comparison import render
    label='INTERMEDIATE X0 - NOT FINAL' if a.diagnostic else ('H3 HUMAN - COMPLETE PREFIX / TAIL TRIMMED' if meta.get('artifact_kind')=='completed_task_prefix' else 'H3 HUMAN - NATIVE SPEED')
    if meta.get('artifact_kind') in ('segmented_task', 'contact_boundary_sequence'):
        label='H3 HUMAN - 2 GENERATED SEGMENTS / NATIVE SPEED'
    render(source,candidate,comparison,human_label=label)
stride=4 if a.diagnostic else 1
sheetdir=outdir/'all_frames'
from review_packet_integrity import complete_sheets
if not complete_sheets(sheetdir/'index.json',artifact['sha256'],int(stream['nb_frames']),stride):
    subprocess.run([sys.executable,str(ROOT/'scripts/make_review_sheets.py'),'--video',str(candidate),
                    '--output',str(sheetdir),'--stride',str(stride),'--width','576','--columns','3','--rows','4'],check=True)
report=outdir/'acceptance.json'
if not report.exists():
    schema=json.loads((ROOT/'config/acceptance.json').read_text())
    review=dict(sample_id=a.sample,candidate_sha256=artifact['sha256'],diagnostic=a.diagnostic,
                policy_version=schema.get('policy_version','strict_replay_v1'),
                motion_policy=meta.get('motion_policy','strict_replay_v1'),
                decision='not_eligible_for_acceptance' if a.diagnostic else 'pending',
                checks={k:dict(decision='pending',evidence=[]) for k in schema['checks']})
    from render_comparison import duration as comparison_duration
    source_duration = comparison_duration(source)
    audit=Path(job.get('source_success_review',{}).get('evidence') or ROOT/f'outputs/source_review/{a.sample}/temporal_review.json')
    source_audit=json.loads(audit.read_text()) if audit.exists() else {}
    source_pass=source_audit.get('source_semantics')=='pass'
    if source_pass:
        review['checks']['source_task_success']=dict(decision='pass',evidence=[dict(
            source_time_seconds=[0,source_duration],human_time_seconds=None,
            observation='Official source success metadata and documented source visual review; this check concerns only source. Review scope: '+source_audit.get('review_scope','see source audit'),
            audit=str(audit))])
    report.write_text(json.dumps(review,indent=2)+'\n')
print(json.dumps(dict(review_directory=str(outdir),decision='pending' if not a.diagnostic else 'diagnostic_only')))
