#!/usr/bin/env python3
"""
Train ConvTraj on other ground truths than Frechet (Hausdorff, DTW) and collect the test scores,
the same comparison as TSMini (--trajsimi_measure_fn_name) and TrajCL.

    .venv/bin/python run_measures.py --dataset beijing
    .venv/bin/python run_measures.py --dataset beijing --measures dtw

Needs ../TSMini/data/<prefix>_traj_simi_dict_<measure>.pkl (TSMini/prepare_rome.py --measures ...) and
data/<prefix>/ from the normal Frechet run (prepare.py / train_pipeline.py). For every measure:
  - prepare.py --measure <m> writes data/<prefix>/<m>_train_distance_matrix_result and <m>_test_truth.npy
    next to the Frechet files (skipped if they exist); the trajectories and their order are unchanged;
  - train.py runs with the same settings as the Frechet run (200 epochs, last epoch kept, seed 666), only
    --dist_type differs. Note: for dtw, upstream's code divides the training distances by their maximum once
    more (mynn/Traj_KNN.py), so the largest training distance becomes exactly 1;
  - it writes to exp/<prefix>_<m>/, so the Frechet model in exp/<prefix>/ is not touched;
  - embed.py scores it on the same 2,000 test trajectories with the same hitting_ratio as TSMini and TrajCL.
Results are appended to exp/measure_comparison_<prefix>.csv; measures already there are skipped.
"""
import argparse
import csv
import os
import subprocess
import sys
import time

from embed import PREFIXES, run as embed_run, train_flag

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
    data_dir = os.path.join(HERE, 'data', prefix)
    if not os.path.isfile(os.path.join(data_dir, 'meta.json')):
        sys.exit('missing {}/meta.json: run prepare.py (or train_pipeline.py) for Frechet first'.format(data_dir))

    os.makedirs(os.path.join(HERE, 'exp', 'log'), exist_ok=True)
    out = os.path.join(HERE, 'exp', 'measure_comparison_{}.csv'.format(prefix))
    done = set()
    if os.path.isfile(out):
        with open(out) as fh:
            done = {r['measure'] for r in csv.DictReader(fh)}

    for m in args.measures:
        if m in done:
            print('{}: already in {}, skipping'.format(m, out))
            continue
        if not os.path.isfile(os.path.join(data_dir, '{}_train_distance_matrix_result'.format(m))):
            print('\n=== preparing {} ground truth'.format(m), flush=True)
            subprocess.run([sys.executable, 'prepare.py', '--dataset', args.dataset, '--measure', m],
                           cwd=HERE, check=True)

        exp_dir = os.path.join(HERE, 'exp', '{}_{}'.format(prefix, m))
        log_path = os.path.join(HERE, 'exp', 'log', 'measure_{}_{}.log'.format(prefix, m))
        cmd = [sys.executable, '-u', 'train.py', '--train_flag', train_flag(prefix, m), '--dist_type', m,
               '--epoch_num', str(args.epochs), '--test_epoch', str(args.epochs), '--device', args.device,
               '--root_read_path', data_dir, '--root_write_path', exp_dir]
        print('\n=== training on {}  ({})'.format(m, time.strftime('%H:%M:%S')), flush=True)

        t0 = time.time()
        with open(log_path, 'w') as log:
            proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                sys.stdout.write(line)
                log.write(line)
            proc.wait()
        train_time = time.time() - t0
        if proc.returncode != 0:
            sys.exit('\n{} FAILED (exit code {}), see {}'.format(m, proc.returncode, log_path))

        metrics = embed_run(data_dir, exp_dir, prefix, os.path.join(exp_dir, 'embeddings.npz'), measure=m)
        row = {'measure': m, 'epochs': args.epochs, 'train_time_s': round(train_time),
               'log': os.path.relpath(log_path, HERE)}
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
