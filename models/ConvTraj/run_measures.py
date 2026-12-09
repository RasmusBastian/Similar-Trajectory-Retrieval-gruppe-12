#!/usr/bin/env python3
"""
Train ConvTraj on other ground truths than Frechet (Hausdorff, DTW) and collect the test scores,
the same comparison as TSMini (--trajsimi_measure_fn_name) and TrajCL.

    .venv/bin/python run_measures.py --dataset beijing
    .venv/bin/python run_measures.py --dataset beijing --measures dtw

Needs the measure's ground truth in the database (data.ground_truth_set / data.ground_truth, see
../scripts/compute_ground_truth.py) and convtraj.input_row (prepare.py, run here if it is missing). For every measure:
  - train.py --dataset reads the trajectories and the measure's ground truth from the data schema and runs with the
    same settings as the Frechet run (200 epochs, last epoch kept, seed 666), only --dist_type differs. Note: for dtw,
    upstream's code divides the training distances by their maximum once more (mynn/Traj_KNN.py), so the largest
    training distance becomes exactly 1;
  - the model goes to convtraj.file exp/<prefix>_<m>/model/<prefix>_<m>, so the Frechet model is not touched;
  - embed.py scores it on the same 2,000 test trajectories with the same hitting_ratio as TSMini and TrajCL and stores
    its embeddings in convtraj.embedding as model <prefix>_<m> (the same as train_pipeline.py --measure <m>);
  - the training output is kept in convtraj.training_log.
Results are appended to ../results/<prefix>/convtraj_measure_comparison.csv; measures already there are skipped.
"""
import argparse
import csv
import os
import subprocess
import sys
import time

from embed import PREFIXES, run_db, run_dir, train_flag
from tools import db

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ['measure', 'hr5', 'hr20', 'hr20in5', 'epochs', 'train_time_s', 'log']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, choices=list(PREFIXES))
    ap.add_argument('--measures', nargs='+', default=['hausdorff', 'dtw'], choices=['hausdorff', 'dtw', 'frechet'])
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    prefix = PREFIXES[args.dataset]
    if not db.has_input_rows(prefix):
        subprocess.run([sys.executable, 'prepare.py', '--dataset', args.dataset], cwd=HERE, check=True)

    os.makedirs(os.path.join(HERE, '..', 'results', prefix), exist_ok=True)
    out = os.path.join(HERE, '..', 'results', prefix, 'convtraj_measure_comparison.csv')
    done = set()
    if os.path.isfile(out):
        with open(out) as fh:
            done = {r['measure'] for r in csv.DictReader(fh)}

    for m in args.measures:
        if m in done:
            print('{}: already in {}, skipping'.format(m, out))
            continue
        exp_dir = run_dir(prefix, m)
        log_name = db.log_name('measure', os.path.basename(exp_dir))
        cmd = [sys.executable, '-u', 'train.py', '--dataset', prefix, '--train_flag', train_flag(prefix, m),
               '--dist_type', m, '--epoch_num', str(args.epochs), '--test_epoch', str(args.epochs),
               '--device', args.device, '--root_write_path', exp_dir]
        print('\n=== training on {}  ({})'.format(m, time.strftime('%H:%M:%S')), flush=True)

        t0 = time.time()
        code = db.run_logged(cmd, HERE, log_name)
        train_time = time.time() - t0
        if code != 0:
            sys.exit('\n{} FAILED (exit code {}), see convtraj.training_log {}'.format(m, code, log_name))

        metrics = run_db(prefix, exp_dir, m)
        row = {'measure': m, 'epochs': args.epochs, 'train_time_s': round(train_time), 'log': log_name}
        row.update({k: round(float(v), 6) for k, v in metrics.items()})

        new_file = not os.path.isfile(out)
        with open(out, 'a', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new_file:
                w.writeheader()
            w.writerow(row)
        print('=== {} done: test HR@5={} HR@20={} R5@20={}  ({} s)'.format(
            m, row['hr5'], row['hr20'], row['hr20in5'], row['train_time_s']), flush=True)

    print('\nresults: {}'.format(out))
    with open(out) as fh:
        print(fh.read())


if __name__ == '__main__':
    main()
