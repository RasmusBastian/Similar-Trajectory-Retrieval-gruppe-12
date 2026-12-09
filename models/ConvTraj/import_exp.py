#!/usr/bin/env python3
"""
Check ConvTraj results that were trained with the earlier, file-based version (an exp/ folder, e.g. from another
machine) against the database, and import them into the convtraj schema, so they sit where train_pipeline.py,
run_measures.py and run_fraction_experiment.py now put their output.

    python import_exp.py --exp /path/to/exp                   # check everything, import what passes
    python import_exp.py --exp /path/to/exp --check-only      # check, write nothing
    python import_exp.py --exp /path/to/exp --verify-model    # also rerun every full model on the database input

Per run folder exp/<run>/ (the run's measure, flag and train_ratio come from train_config/<flag>.json):
  checks   the embeddings (feature_dir/) cover every row of convtraj.input_row and are finite, and HR@5/HR@20/R5@20
           recomputed on the measure's test ground truth in data.ground_truth equal the run's metrics.json;
           --verify-model: the model, run on the input train.py --dataset reads from the database, gives the same
           embeddings (up to GPU/CPU rounding) - slow on a CPU, ~2 minutes per model
  imports  convtraj.file      exp/<run>/model/<flag>, exp/<run>/metrics.json, exp/<run>/train_config/<flag>.json
           convtraj.embedding model <flag> (beijing_20200_frechet, ..._hausdorff, ..._dtw), only for the full models
                              (train_ratio 1, run folder <prefix> or <prefix>_<measure>), like the pipelines
exp/log/*.log goes to convtraj.training_log under the same name, and the result CSVs in exp/ to convtraj.file.
Runs that fail a check are reported and not imported. Already imported files are replaced.
"""
import argparse
import glob
import json
import os
import pickle
import shutil
import sys
import tempfile

import numpy as np

import embed
from tools import db

HERE = os.path.dirname(os.path.abspath(__file__))


def run_info(rd):
    cfgs = glob.glob(os.path.join(rd, 'train_config', '*.json'))
    if len(cfgs) != 1:
        return None
    cfg = json.load(open(cfgs[0]))
    return cfg, cfgs[0]


def model_embeddings(prefix, measure, flag, model_file, cfg):
    """Run the trained model on the database input, the way train.py --dataset does (all trajectories)."""
    import torch
    from config.new_config import ConfigClass
    from mynn.Traj_KNN import NeuTrajTrainer
    from tools import grid

    traj_list, train_matrix, meta = db.load_inputs(prefix, measure)
    lon_ids, lat_ids, lon_size, lat_size, lon_list, lat_list = grid.split_traj_into_equal_grid(traj_list)
    if (lon_size, lat_size) != (cfg['lon_input_size'], cfg['lat_input_size']):
        raise SystemExit('grid {}x{} differs from the run\'s {}x{}'.format(
            lon_size, lat_size, cfg['lon_input_size'], cfg['lat_input_size']))
    tmp = tempfile.mkdtemp(prefix='convtraj_verify_')
    try:
        os.makedirs(os.path.join(tmp, 'model'))
        shutil.copy(model_file, os.path.join(tmp, 'model', flag))
        keys = ['target_size', 'batch_size', 'sampling_num', 'learning_rate', 'epoch_num', 'network_type', 'channel',
                'loss_type', 'cnn_feature_distance_type', 'cnntotal_feature_distance_type', 'all_feature_distance_type',
                'sampling_type', 'train_ratio', 'mode', 'test_epoch', 'print_epoch', 'save_model', 'head_num', 'area_path']
        config = ConfigClass(lon_input_size=lon_size, lat_input_size=lat_size, root_write_path=tmp,
                             root_read_path='db:' + prefix, save_model_path=os.path.join(tmp, 'model'),
                             dist_type=measure, device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu'),
                             LDS=False, FDS=False, train_flag=flag, train_set=meta['train_set'],
                             query_set=meta['query_set'], base_set=meta['base_set'], **{k: cfg[k] for k in keys})
        trainer = NeuTrajTrainer(config)
        trainer.data_prepare(traj_list, train_matrix, None, lon_onehot=lon_list, lat_onehot=lat_list,
                             lon_grid_id_list=lon_ids, lat_grid_id_list=lat_ids)
        trainer.extract_feature_from_path(lon_grid_id_list=lon_ids, lat_grid_id_list=lat_ids)
        return embed.load_features(tmp, flag, measure)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_run(prefix, rd, run, cfg, order, truths, verify_model):
    measure, flag = cfg['dist_type'], cfg['train_flag']
    problems = []
    feat = embed.load_features(rd, flag, measure)
    if feat.shape[0] != len(order):
        return ['{} embeddings, convtraj.input_row has {} rows'.format(feat.shape[0], len(order))], None, None
    if not np.isfinite(feat).all():
        problems.append('embeddings contain NaN/inf')
    q0, q1 = cfg['train_set'], cfg['train_set'] + cfg['query_set']
    mine = embed.evaluate(feat[q0:q1], truths[measure])
    metrics_path = os.path.join(rd, 'metrics.json')
    theirs = json.load(open(metrics_path)) if os.path.isfile(metrics_path) else None
    if theirs is None:
        problems.append('no metrics.json')
    elif any(abs(mine[k] - theirs[k]) > 1e-9 for k in ('hr5', 'hr20', 'hr20in5')):
        problems.append('metrics.json {} != recomputed {}'.format(theirs, mine))
    print('  {:<24} {:<9} train_ratio {:<4} HR@5 {:.4f}  HR@20 {:.4f}  R5@20 {:.4f}  {}'.format(
        run, measure, cfg['train_ratio'], mine['hr5'], mine['hr20'], mine['hr20in5'],
        'OK' if not problems else 'FAILED: ' + '; '.join(problems)), flush=True)
    model_files = glob.glob(os.path.join(rd, 'model', flag))
    if not model_files:
        problems.append('no model/{}'.format(flag))
        return problems, feat, mine
    if verify_model and not problems:
        again = model_embeddings(prefix, measure, flag, model_files[0], cfg)
        diff = float(np.abs(again - feat).max())
        rerun = embed.evaluate(again[q0:q1], truths[measure])
        ok = diff < 1e-3
        print('    model rerun on database input: max |diff| {:.2e}, HR@5 {:.4f}  {}'.format(
            diff, rerun['hr5'], 'OK' if ok else 'FAILED'), flush=True)
        if not ok:
            problems.append('model does not reproduce its embeddings (max diff {:.2e})'.format(diff))
    return problems, feat, mine


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exp', required=True, help='the exp/ folder to import')
    ap.add_argument('--dataset', default='beijing', choices=list(embed.PREFIXES))
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--verify-model', action='store_true')
    args = ap.parse_args()

    prefix = embed.PREFIXES[args.dataset]
    order, meta = db.load_order(prefix)
    order = np.asarray(order)
    truths = {}
    runs = []
    for rd in sorted(glob.glob(os.path.join(args.exp, '*', ''))):
        run = os.path.basename(os.path.normpath(rd))
        info = run_info(rd)
        if info is None:
            continue
        cfg, cfg_path = info
        if cfg.get('train_set') != meta['train_set'] or cfg.get('query_set') != meta['query_set']:
            print('  {}: split sizes differ from convtraj.input_row, skipped'.format(run))
            continue
        runs.append((run, rd, cfg, cfg_path))
        truths.setdefault(cfg['dist_type'], None)
    for m in truths:
        truths[m] = db.load_test_truth(prefix, m, list(order), meta)

    print('checking {} runs in {} against the database:'.format(len(runs), args.exp))
    passed, failed = [], []
    for run, rd, cfg, cfg_path in runs:
        problems, feat, mine = check_run(prefix, rd, run, cfg, order, truths, args.verify_model)
        (failed if problems else passed).append((run, rd, cfg, cfg_path, feat, mine))
    if failed:
        print('NOT imported (failed checks): ' + ', '.join(r[0] for r in failed))
    if args.check_only:
        print('check only, nothing written')
        sys.exit(1 if failed else 0)

    for run, rd, cfg, cfg_path, feat, mine in passed:
        measure, flag = cfg['dist_type'], cfg['train_flag']
        with open(os.path.join(rd, 'model', flag), 'rb') as f:
            db.save_bytes(db.model_path(run, flag), f.read())
        db.save_json('exp/{}/metrics.json'.format(run), dict(mine, model=flag, measure=measure,
                                                             train_ratio=cfg['train_ratio'], imported_from='import_exp.py'))
        with open(cfg_path, 'rb') as f:
            db.save_bytes('exp/{}/train_config/{}.json'.format(run, flag), f.read())
        full_model = float(cfg['train_ratio']) == 1.0 and run == os.path.basename(embed.run_dir(prefix, measure))
        if full_model:
            emb = np.empty_like(feat)
            emb[order] = feat
            db.save_embeddings(prefix, flag, emb)

    for log in sorted(glob.glob(os.path.join(args.exp, 'log', '*.log'))):
        db.save_log(os.path.basename(log), open(log, encoding='utf-8', errors='replace').read())
        print('[db] saved log {} to convtraj.training_log'.format(os.path.basename(log)))
    for csv_path in sorted(glob.glob(os.path.join(args.exp, '*.csv'))):
        with open(csv_path, 'rb') as f:
            db.save_bytes('exp/' + os.path.basename(csv_path), f.read())
    print('imported {} runs{}'.format(len(passed), '; {} failed'.format(len(failed)) if failed else ''))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
