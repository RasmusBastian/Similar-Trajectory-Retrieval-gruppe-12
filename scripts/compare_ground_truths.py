#!/usr/bin/env python3
"""
How much do Frechet, Hausdorff and DTW agree on which routes are most similar?

Uses the same 2,000 test trips that TSMini/TrajCL/ConvTraj are scored on at the end of training.
For every test trip it takes its top-k most similar other test trips under each measure and
counts how many of them two measures have in common (same idea as HR@k, but measure vs measure
instead of model vs measure). No training needed, only the ground-truth files.

    TSMini/.venv/bin/python scripts/compare_ground_truths.py --prefix beijing_20200

Reads  TSMini/data/<prefix>_traj_simi_dict_<measure>.pkl   (from TSMini/prepare_rome.py)
Writes results/<prefix>/ground_truth_agreement.csv
"""
import argparse
import itertools
import os
import pickle

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEASURES = ['frechet', 'hausdorff', 'dtw']
KS = (5, 20)


def load_test_matrix(prefix, measure):
    path = os.path.join(ROOT, 'TSMini', 'data', '{}_traj_simi_dict_{}.pkl'.format(prefix, measure))
    with open(path, 'rb') as fh:
        _, _, tests, _ = pickle.load(fh)
    M = np.asarray(tests, dtype=np.float64)
    M = M + M.T                    # the file stores only the upper triangle
    np.fill_diagonal(M, np.inf)    # a trip is not its own neighbour
    return M


def topk(M, k):
    idx = np.argpartition(M, k, axis=1)[:, :k]
    return [set(row) for row in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='beijing_20200')
    args = ap.parse_args()

    mats = {m: load_test_matrix(args.prefix, m) for m in MEASURES}
    n = len(next(iter(mats.values())))
    print('{} test trips'.format(n))

    rows = []
    for k in KS:
        tops = {m: topk(M, k) for m, M in mats.items()}
        for a, b in itertools.combinations(MEASURES, 2):
            overlap = np.array([len(x & y) for x, y in zip(tops[a], tops[b])]) / k
            rows.append((k, a, b, overlap.mean(), (overlap == 1).mean(), (overlap == 0).mean()))
            print('top-{:<2} {:>9} vs {:<9}  average overlap {:.3f}   identical {:5.1%}   nothing shared {:5.1%}'
                  .format(k, a, b, *rows[-1][3:]))

    out_dir = os.path.join(ROOT, 'results', args.prefix)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, 'ground_truth_agreement.csv')
    with open(out, 'w') as fh:
        fh.write('k,measure_a,measure_b,avg_overlap,share_identical,share_nothing_shared\n')
        for r in rows:
            fh.write('{},{},{},{:.4f},{:.4f},{:.4f}\n'.format(*r))
    print('wrote', os.path.relpath(out, ROOT))


if __name__ == '__main__':
    main()
