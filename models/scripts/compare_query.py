#!/usr/bin/env python3
"""
For one query trajectory: its top-k most similar trajectories under every ground-truth measure (Frechet, Hausdorff,
DTW, ...), side by side, and how much the measures agree. Only reads the database.

    python models/scripts/compare_query.py --idx 42953
    python models/scripts/compare_query.py --idx 42953 --k 10 --measures frechet dtw

The ground truth is stored per split (data.ground_truth: train 7000, eval 1000, test 2000), so the query must be a
trajectory of one of those splits, and its neighbours are searched among the trajectories of the same split.
The test split (the one every model is scored on) is idx 42953..44952 for beijing_20200.

Reads  data.ground_truth_set, data.ground_truth, data.trajectory
Needs  numpy, psycopg. Connection settings come from the PG* environment variables (default localhost:5433).
"""
import argparse
import itertools
import os
import sys

import numpy as np

ORDER = ['frechet', 'hausdorff', 'dtw']   # usual order; other measures after, by name


def connect():
    import psycopg
    return psycopg.connect(
        host=os.environ.get('PGHOST', 'localhost'), port=os.environ.get('PGPORT', '5433'),
        user=os.environ.get('PGUSER', 'str'), password=os.environ.get('PGPASSWORD', 'str'),
        dbname=os.environ.get('PGDATABASE', 'trajectories'))


def load(cur, prefix, idx, measures):
    """(split, {measure: (candidate idxs, distances in metres)}), the query itself left out."""
    cur.execute('SELECT split FROM data.trajectory WHERE dataset = %s AND idx = %s', (prefix, idx))
    row = cur.fetchone()
    if row is None:
        sys.exit('trajectory {} is not in data.trajectory for {}'.format(idx, prefix))
    split = row[0]
    if split not in ('train', 'eval', 'test'):
        cur.execute("SELECT split, min(idx), max(idx) FROM data.trajectory WHERE dataset = %s AND split <> 'unused' "
                    "GROUP BY split ORDER BY min(idx)", (prefix,))
        ranges = ', '.join('{} {}..{}'.format(s, a, b) for s, a, b in cur)
        sys.exit('trajectory {} is in split {!r}, which has no ground truth. Pick one from: {}'.format(idx, split, ranges))

    out = {}
    for m in measures:
        cur.execute('SELECT idx FROM data.ground_truth WHERE dataset = %s AND measure = %s AND split = %s ORDER BY row',
                    (prefix, m, split))
        row_idx = np.array([r[0] for r in cur])
        cur.execute('SELECT distances FROM data.ground_truth WHERE dataset = %s AND measure = %s AND split = %s AND idx = %s',
                    (prefix, m, split, idx))
        r = cur.fetchone()
        if r is None or len(row_idx) == 0:
            sys.exit('no {} ground truth for trajectory {} ({} split)'.format(m, idx, split))
        dist = np.asarray(r[0], dtype=np.float64)
        keep = row_idx != idx
        order = np.argsort(dist[keep], kind='stable')
        out[m] = (row_idx[keep][order], dist[keep][order])
    return split, out


def fmt_dist(d):
    return '{:,.0f} m'.format(d) if d < 1e6 else '{:,.2e} m'.format(d)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--idx', type=int, required=True, help='query trajectory (data.trajectory.idx)')
    ap.add_argument('--k', type=int, default=5)
    ap.add_argument('--prefix', default='beijing_20200')
    ap.add_argument('--measures', nargs='+', help='default: every measure in data.ground_truth_set')
    args = ap.parse_args()

    with connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT measure FROM data.ground_truth_set WHERE dataset = %s', (args.prefix,))
        stored = [r[0] for r in cur]
        measures = args.measures or sorted(stored, key=lambda m: (ORDER.index(m) if m in ORDER else len(ORDER), m))
        missing = [m for m in measures if m not in stored]
        if missing:
            sys.exit('not in data.ground_truth_set: {} (stored: {})'.format(', '.join(missing), ', '.join(stored)))
        split, res = load(cur, args.prefix, args.idx, measures)

    k = args.k
    n_cand = len(next(iter(res.values()))[0])
    print('Query trajectory {} ({} split): top {} of its {} other {} trajectories\n'.format(
        args.idx, split, k, n_cand, split))

    # side-by-side table; a candidate that is in every measure's top k is marked with *
    tops = {m: set(res[m][0][:k].tolist()) for m in measures}
    in_all = set.intersection(*tops.values())
    width = 22
    print('rank  ' + ''.join('{:<{w}}'.format(m, w=width) for m in measures))
    for r in range(k):
        cells = []
        for m in measures:
            c, d = res[m][0][r], res[m][1][r]
            cells.append('{:<{w}}'.format('{}{} {}'.format(c, '*' if c in in_all else ' ', fmt_dist(d)), w=width))
        print('{:>4}  '.format(r + 1) + ''.join(cells))

    # where each measure's top-k candidates rank under the other measures
    print('\nRank of every top-{} candidate under each measure:'.format(k))
    rank_of = {m: {int(c): i + 1 for i, c in enumerate(res[m][0])} for m in measures}
    cands = []
    for m in measures:
        for c in res[m][0][:k]:
            if int(c) not in cands:
                cands.append(int(c))
    print('{:>7}  '.format('idx') + ''.join('{:>11}'.format(m) for m in measures))
    for c in cands:
        print('{:>7}  '.format(c) + ''.join(
            '{:>11}'.format(('[{}]' if rank_of[m][c] <= k else '{}').format(rank_of[m][c])) for m in measures))
    print('  [n] = in that measure\'s top {}'.format(k))

    # pairwise agreement
    if len(measures) > 1:
        print('\nOverlap of the top-{} lists:'.format(k))
        for a, b in itertools.combinations(measures, 2):
            common = tops[a] & tops[b]
            print('  {} vs {}: {} of {} shared{}'.format(
                a, b, len(common), k, (' (' + ', '.join(map(str, sorted(common))) + ')') if common else ''))
        print('  in all {}: {} of {}{}'.format(
            len(measures), len(in_all), k, (' (' + ', '.join(map(str, sorted(in_all))) + ')') if in_all else ''))


if __name__ == '__main__':
    main()
