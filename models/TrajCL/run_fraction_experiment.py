#!/usr/bin/env python3
"""
Fine-tune TrajCL on 20, 40, 60, 80 and 100% of the training trajectories and collect the test scores.

    python run_fraction_experiment.py                      # all five fractions
    python run_fraction_experiment.py --fractions 0.2 0.4  # only some

Every run starts from the same pre-trained TrajCL model and uses the same 1,000 eval and 2,000 test
trajectories and the same number of batches per epoch, so the only thing that changes is how many
training trajectories the model is fine-tuned on.

Inputs and models live in the project database, like train_trajsimi.py:
  reads   data.*, trajcl.file exp/snapshots/<prefix>_TrajCL_best.pt (pre-trained, train_pipeline.py)
          and the cell space / node2vec cell embeddings in trajcl.file
  writes  trajcl.file          exp/snapshots/<prefix>_trajsimi_TrajCL_<measure>_best_frac20.pt etc.
                               (the normal fine-tuned model, ..._best.pt, is not touched)
          trajcl.training_log  fraction_<prefix>_<pct>pct.log, the full output of each run
Results are appended to ../results/<prefix>/trajcl_fraction_experiment.csv. Fractions already in that file are
skipped, so the script can be restarted after an interruption.
"""
import argparse
import csv
import os
import re
import subprocess
import sys
import time

from config import Config
from utils import db

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, '..', 'results')
FIELDS = ['fraction', 'n_train', 'hr5', 'hr20', 'hr20in5', 'hr10', 'hr50', 'hr50in10',
          'best_epoch', 'best_hr_eval', 'train_time_s', 'log']


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', default='beijing')
    ap.add_argument('--measure', default='frechet')
    ap.add_argument('--fractions', type=float, nargs='+', default=[0.2, 0.4, 0.6, 0.8, 1.0])
    args = ap.parse_args()

    Config.update({'dataset': args.dataset})
    prefix = Config.dataset_prefix
    pretrained = '{}/{}_TrajCL_best.pt'.format(Config.checkpoint_dir, prefix)
    if not db.file_exists(pretrained):
        sys.exit('missing pre-trained model in trajcl.file: {}\n'
                 'run node2vec and pre-training first (train_pipeline.py)'.format(pretrained))
    out_dir = os.path.join(RESULTS, prefix)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, 'trajcl_fraction_experiment.csv')

    done = set()
    if os.path.isfile(out):
        with open(out) as fh:
            done = {round(float(r['fraction']), 4) for r in csv.DictReader(fh)}

    for frac in args.fractions:
        pct = int(round(frac * 100))
        if round(frac, 4) in done:
            print('{}%: already in {}, skipping'.format(pct, out))
            continue

        log_name = 'fraction_{}_{}pct.log'.format(prefix, pct)
        cmd = [sys.executable, 'train_trajsimi.py',
               '--dataset', args.dataset,
               '--trajsimi_measure_fn_name', args.measure,
               '--trajsimi_train_frac', str(frac),
               '--trajsimi_checkpoint_suffix', '_frac{}'.format(pct)]
        print('\n=== {}% of the training trajectories  ({})'.format(pct, time.strftime('%H:%M:%S')), flush=True)

        lines = []
        proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            sys.stdout.write(line)
            lines.append(line)
        proc.wait()
        text = ''.join(lines)
        db.save_log(log_name, text)
        if proc.returncode != 0:
            sys.exit('\n{}% FAILED (exit code {}), see trajcl.training_log {}'.format(pct, proc.returncode, log_name))

        flag = re.search(r'\[EXPFlag\].*', text)
        end = re.search(r'training end\. @=([\d.]+), best_epoch=(\d+), best_hr_eval=([\d.]+)', text)
        used = re.search(r'using (\d+) of (\d+) training trajectories', text)
        test = re.search(r'traj: #total=\d+ \(trains/evals/tests=(\d+)/', text)
        if not flag or not end:
            sys.exit('\n{}%: could not find the results in the output, see trajcl.training_log {}'.format(pct, log_name))
        scores = dict(re.findall(r'(hr\w+)=([\d.]+)', flag.group(0)))

        row = {'fraction': frac,
               'n_train': used.group(1) if used else (test.group(1) if test else ''),
               'best_epoch': end.group(2), 'best_hr_eval': end.group(3),
               'train_time_s': round(float(end.group(1))), 'log': 'trajcl.training_log ' + log_name}
        for k in ('hr5', 'hr20', 'hr20in5', 'hr10', 'hr50', 'hr50in10'):
            row[k] = scores.get(k, '')

        new_file = not os.path.isfile(out)
        with open(out, 'a', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new_file:
                w.writeheader()
            w.writerow(row)
        print('=== {}% done: test HR@5={} HR@20={} R5@20={}  (best epoch {}, {} s)'.format(
            pct, row['hr5'], row['hr20'], row['hr20in5'], row['best_epoch'], row['train_time_s']), flush=True)

    print('\nresults: {}'.format(out))
    with open(out) as fh:
        print(fh.read())


if __name__ == '__main__':
    main()
