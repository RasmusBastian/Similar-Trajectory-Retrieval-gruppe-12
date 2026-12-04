#!/usr/bin/env python3
"""
After train.py: put ConvTraj's embeddings back in trajectory order (data.trajectory.idx), evaluate them on the shared
test split with the same metrics as TSMini and TrajCL (HR@5, HR@20, R5@20) and store them in the database.

    python embed.py --dataset beijing                      # the Frechet model (exp/beijing_20200/)
    python embed.py --dataset beijing --measure hausdorff  # the model run_measures.py trained (exp/beijing_20200_hausdorff/)

Reads   exp/<run>/feature_dir/<measure>_feature_<flag>   embeddings in convtraj.input_row order (train.py's scratch output)
        convtraj.input_row                                row order
        data.ground_truth (split 'test')                  the measure's 2000 x 2000 test ground truth / max_distance
Writes  convtraj.embedding   model <prefix>_<measure>, row idx = data.trajectory.idx
        convtraj.file        exp/<run>/metrics.json

The Euclidean (L2) distance between two embeddings approximates the measure / max_distance,
because that is the distance ConvTraj's triplet loss trains (all_feature_distance_type = euclidean).
run() does the same on files made by prepare.build(), for smoke_test.py.
"""
import argparse
import json
import os
import pickle

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PREFIXES = {'beijing': 'beijing_20200'}
MEASURE = 'frechet'


def train_flag(prefix, measure=MEASURE):
    return '{}_{}'.format(prefix, measure)


def hitting_ratio(preds, truths, pred_topk, truth_topk):
    """Same as TrajSimi.hitting_ratio in TSMini/TrajCL: top-k overlap, the query itself excluded."""
    _, p = torch.topk(preds, pred_topk + 1, dim=1, largest=False)
    _, t = torch.topk(truths, truth_topk + 1, dim=1, largest=False)
    tp = sum(np.intersect1d(p[i].numpy(), t[i].numpy()).size for i in range(p.shape[0]))
    return (tp - preds.shape[0]) / (truth_topk * preds.shape[0])


def evaluate(test_emb, truth):
    pred = torch.cdist(torch.as_tensor(test_emb), torch.as_tensor(test_emb), p=2)
    truth = torch.as_tensor(truth)
    return {'hr5': hitting_ratio(pred, truth, 5, 5),
            'hr20': hitting_ratio(pred, truth, 20, 20),
            'hr20in5': hitting_ratio(pred, truth, 20, 5)}


def run_dir(prefix, measure=MEASURE):
    """exp/ folder of the normal model of a measure: Frechet in exp/<prefix>/, others in exp/<prefix>_<measure>/."""
    return os.path.join(HERE, 'exp', prefix if measure == MEASURE else '{}_{}'.format(prefix, measure))


def load_features(exp_dir, flag, measure):
    feature_path = os.path.join(exp_dir, 'feature_dir', '{}_feature_{}'.format(measure, flag))
    if not os.path.isfile(feature_path):
        raise SystemExit('embeddings not found: {} (run train.py first, e.g. train_pipeline.py --from train)'.format(
            feature_path))
    return np.asarray(pickle.load(open(feature_path, 'rb')), dtype=np.float32)


def run_db(prefix, exp_dir, measure=MEASURE, model=None, save_embeddings=True):
    """Evaluate the embeddings train.py extracted into exp_dir and store the scores (and embeddings) in the database."""
    from tools import db
    flag = train_flag(prefix, measure)
    model = model or flag
    emb_listorder = load_features(exp_dir, flag, measure)
    order, meta = db.load_order(prefix)
    if len(emb_listorder) != len(order):
        raise SystemExit('{} embeddings but {} rows in convtraj.input_row; rerun train.py'.format(
            len(emb_listorder), len(order)))
    emb = np.empty_like(emb_listorder)
    emb[np.asarray(order)] = emb_listorder

    q0, q1 = meta['train_set'], meta['train_set'] + meta['query_set']
    metrics = evaluate(emb_listorder[q0:q1], db.load_test_truth(prefix, measure, order, meta))
    print('test ({} trajectories, {}): '.format(q1 - q0, measure) +
          ', '.join('{} {:.4f}'.format(k, v) for k, v in metrics.items()))
    run_name = os.path.basename(os.path.normpath(exp_dir))
    db.save_json('exp/{}/metrics.json'.format(run_name), dict(metrics, model=model, measure=measure))
    if save_embeddings:
        db.save_embeddings(prefix, model, emb)
    return metrics


def run(data_dir, exp_dir, prefix, out_npz, measure=MEASURE):
    meta = json.load(open(os.path.join(data_dir, 'meta.json')))
    flag = train_flag(prefix, measure)
    emb_listorder = load_features(exp_dir, flag, measure)

    order = np.asarray(meta['order'])
    assert len(emb_listorder) == len(order)
    emb = np.empty_like(emb_listorder)
    emb[order] = emb_listorder

    q0, q1 = meta['train_set'], meta['train_set'] + meta['query_set']
    metrics = evaluate(emb_listorder[q0:q1], np.load(os.path.join(data_dir, '{}_test_truth.npy'.format(measure))))
    print('test ({} trajectories): '.format(q1 - q0) + ', '.join('{} {:.4f}'.format(k, v) for k, v in metrics.items()))
    with open(os.path.join(exp_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    np.savez(out_npz, emb=emb, model=flag)
    print('wrote {} ({} x {})'.format(out_npz, *emb.shape))
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(PREFIXES))
    ap.add_argument('--measure', default=MEASURE, choices=['frechet', 'hausdorff', 'dtw'])
    args = ap.parse_args()
    prefix = PREFIXES[args.dataset]
    run_db(prefix, run_dir(prefix, args.measure), args.measure)


if __name__ == '__main__':
    main()
