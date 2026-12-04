#!/usr/bin/env python3
"""
Train ConvTraj on 20, 40, 60, 80 and 100% of the 7,000 training trajectories and collect the test scores,
the same experiment as ../TSMini/run_fraction_experiment.py and ../TrajCL/run_fraction_experiment.py.

    python run_fraction_experiment.py --dataset beijing
    python run_fraction_experiment.py --dataset beijing --fractions 0.2 0.4

Reads the trajectories and the Frechet ground truth from the database's data schema through convtraj.input_row
(prepare.py, run here if it is missing). Every run:
  - uses upstream's --train_ratio, which keeps the first share of the training trajectories. prepare.py keeps
    TSMini's order, so these are the same trajectories as in the TSMini and TrajCL runs, and the subsets are nested;
  - has as many anchors (and batches) per epoch as the full training set (local change in mynn/Traj_KNN.py);
  - trains 200 epochs and keeps the last one, as upstream does, with the same seed (666);
  - is scored on the same 2,000 test trajectories with embed.py's hitting_ratio.
Each run's model goes to convtraj.file exp/<prefix>_frac<pct>/model/..., its scores to exp/<prefix>_frac<pct>/metrics.json
and its training output to convtraj.training_log, so the normal model is not touched. Its embeddings are not stored.
Results are appended to ../results/<prefix>/convtraj_fraction_experiment.csv; fractions already there are skipped.
"""
import argparse
import csv
import os
import subprocess
import sys
import time

from embed import MEASURE, PREFIXES, run_db, train_flag
from tools import db

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ['fraction', 'n_train', 'hr5', 'hr20', 'hr20in5', 'epochs', 'train_time_s', 'log']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, choices=list(PREFIXES))
    ap.add_argument('--fractions', type=float, nargs='+', default=[0.2, 0.4, 0.6, 0.8, 1.0])
    ap.add_argument('--epochs', type=int, default=200)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    prefix = PREFIXES[args.dataset]
    if not db.has_input_rows(prefix):
        subprocess.run([sys.executable, 'prepare.py', '--dataset', args.dataset], cwd=HERE, check=True)
    n_full = db.load_order(prefix)[1]['train_set']

    os.makedirs(os.path.join(HERE, '..', 'results', prefix), exist_ok=True)
    out = os.path.join(HERE, '..', 'results', prefix, 'convtraj_fraction_experiment.csv')
    done = set()
    if os.path.isfile(out):
        with open(out) as fh:
            done = {round(float(r['fraction']), 4) for r in csv.DictReader(fh)}

    for frac in args.fractions:
        pct = int(round(frac * 100))
        if round(frac, 4) in done:
            print('{}%: already in {}, skipping'.format(pct, out))
            continue
        exp_dir = os.path.join(HERE, 'exp', '{}_frac{}'.format(prefix, pct))
        log_name = db.log_name('fraction', os.path.basename(exp_dir))
        cmd = [sys.executable, '-u', 'train.py', '--dataset', prefix, '--train_flag', train_flag(prefix),
               '--dist_type', MEASURE, '--epoch_num', str(args.epochs), '--test_epoch', str(args.epochs),
               '--device', args.device, '--train_ratio', str(frac), '--root_write_path', exp_dir]
        print('\n=== {}% of the training trajectories  ({})'.format(pct, time.strftime('%H:%M:%S')), flush=True)

        t0 = time.time()
        code = db.run_logged(cmd, HERE, log_name)
        train_time = time.time() - t0
        if code != 0:
            sys.exit('\n{}% FAILED (exit code {}), see convtraj.training_log {}'.format(pct, code, log_name))

        metrics = run_db(prefix, exp_dir, MEASURE, model='{}_frac{}'.format(train_flag(prefix), pct),
                         save_embeddings=False)
        row = {'fraction': frac, 'n_train': int(n_full * frac), 'epochs': args.epochs,
               'train_time_s': round(train_time), 'log': log_name}
        row.update({k: round(float(v), 6) for k, v in metrics.items()})

        new_file = not os.path.isfile(out)
        with open(out, 'a', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new_file:
                w.writeheader()
            w.writerow(row)
        print('=== {}% done: test HR@5={} HR@20={} R5@20={}  ({} s)'.format(
            pct, row['hr5'], row['hr20'], row['hr20in5'], row['train_time_s']), flush=True)

    print('\nresults: {}'.format(out))
    with open(out) as fh:
        print(fh.read())


if __name__ == '__main__':
    main()
