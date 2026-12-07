#!/usr/bin/env python3
"""
Run TrajCL's whole training pipeline for Beijing, skipping steps that are already done.
Every input and output is in the project database (see utils/db.py); nothing is read from or written to disk.

    python train_pipeline.py --dataset beijing                  # run everything still missing
    python train_pipeline.py --dataset beijing --only pretrain
    python train_pipeline.py --dataset beijing --from finetune

Steps, in order (each one needs the output of the one before it):

    prepare    robustness test sets               -> trajcl.test_trajectory     (prepare_beijing.py)
    node2vec   a vector per 100 m grid cell       -> trajcl.file data/...        (prepare_beijing.py --node2vec)
    pretrain   contrastive pre-training           -> trajcl.file exp/snapshots/  (train.py)
    finetune   fine-tuning to approximate Frechet -> trajcl.file exp/snapshots/  (train_trajsimi.py)
    embed      one embedding per trajectory       -> trajcl.embedding            (embed.py)

A step counts as done when its output is in the database. To redo a step use --only / --from, which always run.
Each step's output is also saved in trajcl.training_log as pipeline_<prefix>_<time>_<step>.log.

Prerequisite: the Beijing dataset (beijing_20200) and its Frechet ground truth in data.dataset,
data.trajectory and data.ground_truth (see the root README).
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime

from config import Config
from utils import db

HERE = os.path.dirname(os.path.abspath(__file__))
MEASURE = 'frechet'   # config.py defaults to EDwP, which we don't have ground truth for
STEPS = ['prepare', 'node2vec', 'pretrain', 'finetune', 'embed']


def outputs(prefix):
    """Where each step's output is stored."""
    snap = Config.checkpoint_dir
    return {
        'prepare':  'trajcl.test_trajectory ({})'.format(prefix),
        'node2vec': 'trajcl.file {}, {}'.format(Config.dataset_cell_file, Config.dataset_embs_file),
        'pretrain': 'trajcl.file {}/{}_TrajCL_best.pt'.format(snap, prefix),
        'finetune': 'trajcl.file {}/{}_trajsimi_TrajCL_{}_best.pt'.format(snap, prefix, MEASURE),
        'embed':    'trajcl.embedding ({})'.format(prefix),
    }


def step_done(step, prefix):
    snap = Config.checkpoint_dir
    if step == 'prepare':
        return db.test_sets_complete(prefix)
    if step == 'node2vec':
        return db.file_exists(Config.dataset_cell_file) and db.file_exists(Config.dataset_embs_file)
    if step == 'pretrain':
        return db.file_exists('{}/{}_TrajCL_best.pt'.format(snap, prefix))
    if step == 'finetune':
        return db.file_exists('{}/{}_trajsimi_TrajCL_{}_best.pt'.format(snap, prefix, MEASURE))
    if step == 'embed':
        return db.embeddings_complete(prefix, '{}_trajsimi_TrajCL_{}_best.pt'.format(prefix, MEASURE))
    raise ValueError(step)


def commands(dataset):
    """The command each step runs. sys.executable = the Python running this script."""
    py = sys.executable
    prep = 'prepare_{}.py'.format(dataset)
    return {
        'prepare':  [py, prep],
        'node2vec': [py, prep, '--node2vec'],   # also redoes 'prepare', which takes about a minute
        'pretrain': [py, 'train.py', '--dataset', dataset],
        'finetune': [py, 'train_trajsimi.py', '--dataset', dataset, '--trajsimi_measure_fn_name', MEASURE],
        'embed':    [py, 'embed.py', '--dataset', dataset, '--trajsimi_measure_fn_name', MEASURE],
    }


def run(cmd, log_name):
    """Run a command, showing its output and saving it in trajcl.training_log. Stops the script if it fails."""
    lines = []
    proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        sys.stdout.write(line)
        lines.append(line)
    proc.wait()
    db.save_log(log_name, ''.join(lines))
    if proc.returncode != 0:
        sys.exit('\nFAILED (exit code {}): {}\nfull output: trajcl.training_log {}'.format(
            proc.returncode, ' '.join(cmd), log_name))


def check_database_inputs(prefix):
    with db.connect() as conn, conn.cursor() as cur:
        cur.execute('''SELECT EXISTS (SELECT 1 FROM data.dataset WHERE name = %s),
                              EXISTS (SELECT 1 FROM data.ground_truth_set WHERE dataset = %s AND measure = %s)''',
                    (prefix, prefix, MEASURE))
        has_dataset, has_truth = cur.fetchone()
    if not has_dataset or not has_truth:
        missing = 'trajectory dataset' if not has_dataset else 'Fréchet ground truth'
        sys.exit(f'{missing} for {prefix} is missing from the database; import the dataset zip first')


def fmt(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return '{}h{:02d}m{:02d}s'.format(h, m, s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', required=True, choices=['beijing'])
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--only', choices=STEPS, help='run just this step, even if it is done')
    group.add_argument('--from', dest='start', choices=STEPS, help='run this step and all later ones')
    args = ap.parse_args()

    Config.update({'dataset': args.dataset})
    prefix = Config.dataset_prefix
    check_database_inputs(prefix)

    import torch
    print('device: {}'.format(torch.cuda.get_device_name(0) if torch.cuda.is_available()
                                else 'CPU (no GPU found: this will be slow)'))

    outs, cmds = outputs(prefix), commands(args.dataset)
    if args.only:
        forced = [args.only]
    elif args.start:
        forced = STEPS[STEPS.index(args.start):]
    else:
        forced = []
    todo = [s for s in STEPS if s in forced or (not forced and not step_done(s, prefix))]

    print('\nsteps for {}:'.format(prefix))
    for s in STEPS:
        print('  {:9} {:5}  {}'.format(s, 'RUN' if s in todo else 'skip', outs[s]))
    if not todo:
        print('\nnothing to do: every step is done. Use --only or --from to redo a step.')
        return

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    timings = []
    t_all = time.time()
    for s in todo:
        print('\n=== {}  started {}  ({})'.format(s, datetime.now().strftime('%H:%M:%S'), ' '.join(cmds[s][1:])),
              flush=True)
        t0 = time.time()
        run(cmds[s], 'pipeline_{}_{}_{}.log'.format(prefix, stamp, s))
        if not step_done(s, prefix):
            sys.exit('step {} finished but its output is missing: {}'.format(s, outs[s]))
        timings.append((s, time.time() - t0))
        print('=== {}  done in {}'.format(s, fmt(timings[-1][1])), flush=True)

    print('\nall done in {}'.format(fmt(time.time() - t_all)))
    for s, t in timings:
        print('  {:9} {}'.format(s, fmt(t)))


if __name__ == '__main__':
    main()
