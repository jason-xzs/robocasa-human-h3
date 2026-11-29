"""Sequential RoboCasa human-video generation. No automatic chat or quality verdicts."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('init', help='Create local runtime directories and an empty inventory')
    freeze = sub.add_parser('freeze', help='Bind this batch to source hashes and a GPU pool')
    freeze.add_argument('--batch', type=Path, required=True)
    freeze.add_argument('--gpus', required=True, help='Physical indices, e.g. 0,1 or 0,1,2,3')
    freeze.add_argument('--ranks', type=int, choices=[2,4], default=4)
    plan = sub.add_parser('batch-plan', help='Select ten consecutive official episodes per task')
    plan.add_argument('--start', type=int, default=0)
    plan.add_argument('--tasks', nargs='+', default=['bottle_cabinet','cup_drawer','plate_bowl','tray_plate'])
    for name in ['batch-prepare','batch-status','batch-run','worker','compile','record-review','record-failure']:
        command = sub.add_parser(name)
        command.add_argument('--batch', type=Path, required=True)
        if name in ['compile','record-review','record-failure']:
            command.add_argument('--sample', required=True)
        if name == 'record-review':
            command.add_argument('--review', type=Path, required=True)
        if name == 'worker':
            command.add_argument('--lock-fd', type=int, required=True)
        if name == 'record-failure':
            command.add_argument('--stage', choices=['source','input'], required=True)
            command.add_argument('--reason', required=True)
    retries = sub.add_parser('retry-plan', help='Select prior failures only after the next batch improves')
    for name in ['previous','current','output']:
        retries.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    from .backend import ROOT
    from . import batches
    if args.action == 'init':
        from .workspace import initialize
        result = initialize(ROOT)
    elif args.action == 'freeze':
        from .workspace import freeze_batch
        result = freeze_batch(ROOT, args.batch, args.gpus, args.ranks)
    elif args.action == 'batch-plan':
        result = str(batches.plan(ROOT,args.start,tasks=args.tasks))
    elif args.action == 'batch-status':
        result = batches.status(args.batch)
    elif args.action == 'batch-prepare':
        from .data import prepare
        result = prepare(args.batch)
    elif args.action == 'retry-plan':
        result = str(batches.retry_plan(args.previous,args.current,args.output))
    else:
        from . import generation
        if args.action == 'compile':
            result = str(generation.compile_job(args.batch,args.sample))
        elif args.action == 'batch-run':
            result = generation.start(args.batch)
        elif args.action == 'worker':
            generation.worker(args.batch,args.lock_fd)
            return
        elif args.action == 'record-failure':
            result = generation.record_failure(args.batch,args.sample,args.stage,args.reason)
        else:
            result = generation.record_result(args.batch,args.sample,args.review)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
