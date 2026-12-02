#!/usr/bin/env python3
"""
How much do Frechet, Hausdorff and DTW agree on which routes are most similar?

Uses the same 2,000 test trips that TSMini/TrajCL/ConvTraj are scored on at the end of training.
For every test trip it takes its top-k most similar other test trips under each measure and
counts how many of them two measures have in common (same idea as HR@k, but measure vs measure
instead of model vs measure). No training needed, only the ground truth in the database.

    python models/scripts/compare_ground_truths.py --prefix beijing_20200

Reads  data.ground_truth_set, data.ground_truth (split 'test')   every measure stored for the dataset,
                                                                 or only those given with --measures
Writes models/results/<prefix>/ground_truth_agreement.csv
"""
import argparse
import itertools
import os
import sys

import numpy as np

MODELS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(MODELS_DIR, 'TrajCL'))
from utils import db  # noqa: E402  (TrajCL's database helpers; the connection is shared by all schemas)

KS = (5, 20)
N_TEST = 2000


def stored_measures(prefix):
    with db.connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT measure FROM data.ground_truth_set WHERE dataset = %s', (prefix,))
        found = [r[0] for r in cur]
    order = ['frechet', 'hausdorff', 'dtw']   # the order of the existing results; other measures after, by name
    return sorted(found, key=lambda m: (order.index(m) if m in order else len(order), m))


def load_test_matrix(prefix, measure):
    with db.connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT distances FROM data.ground_truth WHERE dataset = %s AND measure = %s AND split = 'test' "
                    "ORDER BY row", (prefix, measure))
        M = np.array([r[0] for r in cur], dtype=np.float64)
    if M.shape != (N_TEST, N_TEST):
        sys.exit('{}/{}: test ground truth has shape {}, expected {}x{}'.format(prefix, measure, M.shape, N_TEST, N_TEST))
    np.fill_diagonal(M, np.inf)    # a trip is not its own neighbour (the database stores the full matrix)
    return M


def topk(M, k):
    idx = np.argpartition(M, k, axis=1)[:, :k]
    return [set(row) for row in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prefix', default='beijing_20200')
    ap.add_argument('--measures', nargs='+', default=None, help='default: every measure in data.ground_truth_set')
    args = ap.parse_args()

    stored = stored_measures(args.prefix)
    measures = args.measures or stored
    missing = [m for m in measures if m not in stored]
    if missing:
        sys.exit('{}: no ground truth for {} in data.ground_truth_set (stored: {})'.format(
            args.prefix, ', '.join(missing), ', '.join(stored) or 'none'))
    if len(measures) < 2:
        sys.exit('{}: need at least two measures to compare, the database has {}'.format(
            args.prefix, ', '.join(measures) or 'none'))

    mats = {m: load_test_matrix(args.prefix, m) for m in measures}
    print('{} test trips, measures: {}'.format(N_TEST, ', '.join(measures)))

    rows = []
    for k in KS:
        tops = {m: topk(M, k) for m, M in mats.items()}
        for a, b in itertools.combinations(measures, 2):
            overlap = np.array([len(x & y) for x, y in zip(tops[a], tops[b])]) / k
            rows.append((k, a, b, overlap.mean(), (overlap == 1).mean(), (overlap == 0).mean()))
            print('top-{:<2} {:>9} vs {:<9}  average overlap {:.3f}   identical {:5.1%}   nothing shared {:5.1%}'
                  .format(k, a, b, *rows[-1][3:]))

    out_dir = os.path.join(MODELS_DIR, 'results', args.prefix)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, 'ground_truth_agreement.csv')
    with open(out, 'w') as fh:
        fh.write('k,measure_a,measure_b,avg_overlap,share_identical,share_nothing_shared\n')
        for r in rows:
            fh.write('{},{},{},{:.4f},{:.4f},{:.4f}\n'.format(*r))
    print('wrote', out)


if __name__ == '__main__':
    main()
