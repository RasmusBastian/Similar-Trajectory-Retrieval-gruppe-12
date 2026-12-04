#!/usr/bin/env python3
"""
Compute a ground-truth measure (Hausdorff, DTW, ...) for a dataset that is already in the database, and store
it in the shared data schema in exactly the same layout as the Frechet ground truth that
TSMini/import_to_db.py loaded:

    data.ground_truth_set   (dataset, measure, max_distance)            max over train, eval and test, in metres
    data.ground_truth       (dataset, measure, split, row, idx, distances)
                            one row per trajectory of the train (7000), eval (1000) and test (2000) split:
                            the full symmetric distance matrix of that split, in metres (not divided by max_distance)

The distances are computed with the same functions as TSMini/prepare_data.py (Euclidean in the Web-Mercator plane),
on the trajectories in data.trajectory, so every model (TSMini, TrajCL, ConvTraj) reads them the same way it reads
Frechet. Run from the repository root with the database running:

    python models/scripts/compute_ground_truth.py --measures hausdorff dtw
    python models/scripts/compute_ground_truth.py --measures frechet --check        # recompute Frechet and compare
    python models/scripts/compute_ground_truth.py --measures dtw --replace          # delete and compute again

--check computes the measure but only compares it with what the database holds (writes nothing).
--compare-convtraj DIR also compares with ConvTraj files (<measure>_train_distance_matrix_result,
<measure>_test_truth.npy, which hold the distances divided by max_distance), e.g. a data/<prefix>/ folder made
by ConvTraj's prepare.py on another machine.

Needs numpy, numba, h5py, psycopg. Connection settings come from the PG* environment variables.
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

MODELS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(MODELS_DIR, 'TSMini'))
from prepare_data import MEASURES, N_EVAL, N_TEST, N_TRAIN, make_matrix_fn, simi_matrix  # noqa: E402

SPLITS = (('train', N_TRAIN), ('eval', N_EVAL), ('test', N_TEST))


def connect():
    import psycopg
    return psycopg.connect(
        host=os.environ.get('PGHOST', 'localhost'), port=os.environ.get('PGPORT', '5433'),
        user=os.environ.get('PGUSER', 'str'), password=os.environ.get('PGPASSWORD', 'str'),
        dbname=os.environ.get('PGDATABASE', 'trajectories'))


def load_splits(cur, prefix):
    """{split: (idxs, [array (len, 2) in Web-Mercator metres])}, ordered by idx like import_to_db.py stores them."""
    out = {}
    for split, size in SPLITS:
        cur.execute("""SELECT idx, ST_X((dp).geom), ST_Y((dp).geom)
                       FROM (SELECT idx, ST_DumpPoints(geom) AS dp FROM data.trajectory
                             WHERE dataset = %s AND split = %s) q
                       ORDER BY idx, (dp).path[1]""", (prefix, split))
        grouped = {}
        for idx, x, y in cur:
            grouped.setdefault(idx, []).append((x, y))
        idxs = sorted(grouped)
        if len(idxs) != size or idxs != list(range(idxs[0], idxs[0] + size)):
            sys.exit('{}: split {} has {} trajectories, expected {} consecutive ones'.format(prefix, split, len(idxs), size))
        out[split] = (idxs, [np.asarray(grouped[i], dtype=np.float64) for i in idxs])
    return out


def compute(measure, splits):
    print('computing {} (first call compiles, ~20 s)...'.format(measure), flush=True)
    fn = make_matrix_fn(MEASURES[measure])
    mats = {}
    for split, (_idxs, trajs) in splits.items():
        upper = simi_matrix(fn, trajs, split)
        mats[split] = upper + upper.T  # full symmetric matrix, as import_to_db.py stores it
    max_distance = float(max(m.max() for m in mats.values()))
    return mats, max_distance


def stored(cur, prefix, measure):
    cur.execute('SELECT max_distance FROM data.ground_truth_set WHERE dataset = %s AND measure = %s', (prefix, measure))
    row = cur.fetchone()
    if row is None:
        return None
    mats = {}
    for split, size in SPLITS:
        cur.execute('SELECT distances FROM data.ground_truth WHERE dataset = %s AND measure = %s AND split = %s ORDER BY row',
                    (prefix, measure, split))
        mats[split] = np.array([r[0] for r in cur], dtype=np.float32)
    return mats, row[0]


def report(name, a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        print('  {}: shape {} vs {}  MISMATCH'.format(name, a.shape, b.shape))
        return False
    diff = np.abs(a - b)
    rel = diff.max() / max(np.abs(b).max(), 1e-12)
    ok = rel < 1e-5
    print('  {}: max abs diff {:.3g}, max rel diff {:.3g}  {}'.format(name, diff.max(), rel, 'OK' if ok else 'MISMATCH'))
    return ok


def compare_convtraj(conv_dir, measure, mats, max_distance):
    """ConvTraj's prepare.py writes train (7000x7000) and test (2000x2000) divided by max_distance; no eval split."""
    ok = True
    if measure == 'frechet':
        meta_path = os.path.join(conv_dir, 'meta.json')
    else:
        meta_path = os.path.join(conv_dir, 'meta_{}.json'.format(measure))
    if os.path.isfile(meta_path):
        theirs = json.load(open(meta_path))['max_distance']
        good = abs(theirs - max_distance) / max_distance < 1e-6
        print('  max_distance: {} vs {}  {}'.format(max_distance, theirs, 'OK' if good else 'MISMATCH'))
        ok &= good
    train = pickle.load(open(os.path.join(conv_dir, '{}_train_distance_matrix_result'.format(measure)), 'rb'))
    test = np.load(os.path.join(conv_dir, '{}_test_truth.npy'.format(measure)))
    ok &= report('ConvTraj train', np.asarray(train, dtype=np.float64) * max_distance, mats['train'])
    ok &= report('ConvTraj test', test.astype(np.float64) * max_distance, mats['test'])
    return ok


def write(cur, prefix, measure, splits, mats, max_distance):
    cur.execute('INSERT INTO data.ground_truth_set (dataset, measure, max_distance) VALUES (%s, %s, %s)',
                (prefix, measure, max_distance))
    with cur.copy('COPY data.ground_truth (dataset, measure, split, row, idx, distances) FROM STDIN '
                  'WITH (FORMAT binary)') as copy:
        copy.set_types(['text', 'text', 'text', 'int4', 'int4', 'float4[]'])
        for split, (idxs, _trajs) in splits.items():
            for r, (idx, row) in enumerate(zip(idxs, mats[split])):
                copy.write_row((prefix, measure, split, r, idx, row.tolist()))
            print('  ground_truth {} {}: {}x{}'.format(measure, split, len(idxs), len(idxs)), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--prefix', default='beijing_20200')
    ap.add_argument('--measures', nargs='+', default=['hausdorff', 'dtw'], choices=list(MEASURES))
    ap.add_argument('--replace', action='store_true', help='delete the measure first if it is already stored')
    ap.add_argument('--check', action='store_true', help='only compare with the stored ground truth, write nothing')
    ap.add_argument('--compare-convtraj', metavar='DIR', help='also compare with ConvTraj files in DIR')
    args = ap.parse_args()

    t0 = time.time()
    with connect() as conn, conn.cursor() as cur:
        splits = load_splits(cur, args.prefix)
        print('read the train/eval/test trajectories of {} from data.trajectory'.format(args.prefix))
        failed = False
        for measure in args.measures:
            have = stored(cur, args.prefix, measure)
            if have is not None and not (args.check or args.replace):
                print('{}: already in data.ground_truth_set, skipping (use --replace or --check)'.format(measure))
                continue
            mats, max_distance = compute(measure, splits)
            print('  max_distance {:.4f} m'.format(max_distance))
            if args.compare_convtraj:
                failed |= not compare_convtraj(args.compare_convtraj, measure, mats, max_distance)
            if args.check:
                if have is None:
                    print('  {} is not stored, nothing to compare with'.format(measure))
                    continue
                theirs, their_max = have
                good = abs(their_max - max_distance) / max_distance < 1e-6
                print('  stored max_distance {:.4f}  {}'.format(their_max, 'OK' if good else 'MISMATCH'))
                failed |= not good
                for split, _ in SPLITS:
                    failed |= not report('stored ' + split, mats[split], theirs[split])
                continue
            if have is not None:
                cur.execute('DELETE FROM data.ground_truth_set WHERE dataset = %s AND measure = %s', (args.prefix, measure))
                print('  deleted the stored {}'.format(measure))
            write(cur, args.prefix, measure, splits, mats, max_distance)
            conn.commit()
            print('  committed {}'.format(measure))
    print('done in {:.0f} s'.format(time.time() - t0))
    if failed:
        sys.exit('some comparisons did not match')


if __name__ == '__main__':
    main()
