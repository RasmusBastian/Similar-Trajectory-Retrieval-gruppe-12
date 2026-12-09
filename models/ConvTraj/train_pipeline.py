#!/usr/bin/env python3
"""
Run ConvTraj's whole pipeline for one dataset and measure, skipping steps that are already done.

    .venv/bin/python train_pipeline.py --dataset beijing
    .venv/bin/python train_pipeline.py --dataset beijing --from train --epochs 50
    .venv/bin/python train_pipeline.py --dataset beijing --measure hausdorff

Steps, in order (each one needs the output of the one before it); everything is read from and kept in the
project database (database/db/init/05_convtraj.sql):

    prepare   ConvTraj's row order over data.trajectory -> convtraj.input_row (prepare.py)
    train     train ConvTraj on the measure's ground truth in data.ground_truth -> convtraj.file
              exp/<run>/model/<flag>; also extracts the embeddings into exp/<run>/ (upstream train.py)
    embed     evaluate HR@5/HR@20/R5@20 on the test split, store the embeddings -> convtraj.embedding (embed.py)

A step counts as done when its output is in the database; --from always reruns from that step.
The training output is kept in convtraj.training_log. <run> is <prefix> for Frechet, <prefix>_<measure> otherwise.
"""
import argparse
import os
import subprocess
import sys

from embed import MEASURE, PREFIXES, run_dir, train_flag
from tools import db

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ['prepare', 'train', 'embed']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(PREFIXES))
    ap.add_argument('--measure', default=MEASURE, choices=['frechet', 'hausdorff', 'dtw'])
    ap.add_argument('--from', dest='start', choices=STEPS)
    ap.add_argument('--epochs', type=int, default=200, help='upstream used 200 in its experiments')
    ap.add_argument('--device', default='cuda:0', help='falls back to mps, then cpu')
    args = ap.parse_args()

    prefix, measure = PREFIXES[args.dataset], args.measure
    exp_dir = run_dir(prefix, measure)
    run = os.path.basename(exp_dir)
    flag = train_flag(prefix, measure)
    py = sys.executable
    steps = {
        'prepare': (lambda: db.has_input_rows(prefix), 'convtraj.input_row',
                    [py, 'prepare.py', '--dataset', args.dataset]),
        'train': (lambda: db.file_exists(db.model_path(run, flag)), 'convtraj.file ' + db.model_path(run, flag),
                  [py, '-u', 'train.py', '--dataset', prefix, '--train_flag', flag, '--dist_type', measure,
                   '--epoch_num', str(args.epochs), '--test_epoch', str(args.epochs), '--device', args.device,
                   '--root_write_path', exp_dir]),
        'embed': (lambda: db.embeddings_complete(prefix, flag), 'convtraj.embedding ' + flag,
                  [py, 'embed.py', '--dataset', args.dataset, '--measure', measure]),
    }
    forced = STEPS[STEPS.index(args.start):] if args.start else []
    for name in STEPS:
        done, out, cmd = steps[name]
        if name not in forced and done():
            print('[{}] done, skipping ({})'.format(name, out))
            continue
        print('[{}] {}'.format(name, ' '.join(cmd)), flush=True)
        if name == 'train':
            code = db.run_logged(cmd, HERE, db.log_name('train', run))
        else:
            code = subprocess.call(cmd, cwd=HERE)
        if code != 0:
            sys.exit('step {} failed'.format(name))
        forced = STEPS[STEPS.index(name) + 1:]  # later steps depend on this output, so redo them


if __name__ == '__main__':
    main()
