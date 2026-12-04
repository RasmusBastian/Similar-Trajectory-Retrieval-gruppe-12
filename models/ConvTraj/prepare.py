#!/usr/bin/env python3
"""
Set up ConvTraj's input in the project database, so all three models use the same trajectories, splits and
ground truth as TSMini and TrajCL. Run from this folder with the database running (docker compose up -d db,
and the team's dump restored, see the root README):

    python prepare.py --dataset beijing

Reads   data.dataset, data.trajectory (split column)   which trajectories are train, test and the rest
        data.ground_truth_set                          checks which measures ConvTraj can train on
Writes  convtraj.input_row                             ConvTraj's row order: row k -> data.trajectory.idx

ConvTraj expects one list ordered train | query | base. Here:
    train = data split 'train' (TSMini's 7000 training trajectories), the only part ConvTraj trains on
    query = data split 'test' (2000), evaluated by embed.py exactly like TSMini/TrajCL do
    base  = every other trajectory (incl. the 'eval' split), embedded only for similarity search
Within train and query the order is by idx, the same as the rows of data.ground_truth, so ConvTraj uses the stored
matrices as they are. No files are written: train.py reads the trajectories and the ground truth of the measure it
trains on (--dist_type frechet, hausdorff or dtw) straight from the data schema through convtraj.input_row
(tools/db.py load_inputs). Coordinates are converted from Web-Mercator metres to lon/lat there, because ConvTraj's
grid is in degrees, and distances are divided by max_distance like TSMini does, so they are 0..1.

build() writes the same input as files (traj_list, <measure>_train_distance_matrix_result, <measure>_test_truth.npy,
meta.json), the layout upstream's train.py reads with --root_read_path; only smoke_test.py uses it, on synthetic data.
"""
import argparse
import json
import math
import os
import pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PREFIXES = {'beijing': 'beijing_20200'}
R_EARTH = 6378137.0  # Web Mercator sphere radius, as in ../TSMini/prepare_data.py
N_TOTAL, N_TRAIN, N_EVAL, N_TEST = 10000, 7000, 1000, 2000
MEASURES = ('frechet', 'hausdorff', 'dtw')



def merc_to_lonlat(xy):
    xy = np.asarray(xy, dtype=np.float64)
    lon = np.degrees(xy[:, 0] / R_EARTH)
    lat = np.degrees(2 * np.arctan(np.exp(xy[:, 1] / R_EARTH)) - math.pi / 2)
    return np.stack([lon, lat], axis=1)


def full_matrix(full, max_distance):
    """The database stores the full symmetric matrix in metres; ConvTraj wants it divided by max_distance."""
    m = np.asarray(full, dtype=np.float64)
    return (m / max_distance).astype(np.float32)


def split_indices(n):
    off = int(n * 0.7)
    train = list(range(off, off + N_TRAIN))
    test = list(range(off + N_TRAIN + N_EVAL, off + N_TOTAL))
    taken = set(train) | set(test)
    rest = [i for i in range(n) if i not in taken]
    return train, test, rest


def build(trajs_merc, simi, out_dir, prefix, measure='frechet'):
    """trajs_merc: list of (len, 2) arrays, row i = data.trajectory.idx i.
    simi: (train, eval, test full symmetric distance matrices in metres, max_distance), as in data.ground_truth.
    File layout for upstream's train.py --root_read_path; only smoke_test.py uses it."""
    trains_simi, _evals_simi, tests_simi, max_distance = simi
    n = len(trajs_merc)
    assert n >= int(N_TOTAL / 0.3) + 1, 'TSMini reads 10000 trajectories from int(0.7*n), got n={}'.format(n)
    train, test, rest = split_indices(n)
    order = train + test + rest

    traj_list = [merc_to_lonlat(trajs_merc[i]).tolist() for i in order]
    train_matrix = full_matrix(trains_simi, max_distance)
    assert train_matrix.shape == (N_TRAIN, N_TRAIN)
    assert np.asarray(tests_simi).shape == (N_TEST, N_TEST)

    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, 'meta.json')
    only_distances = measure != 'frechet' and os.path.isfile(meta_path)
    if only_distances:
        old = json.load(open(meta_path))
        if old['order'] != order:
            raise SystemExit('{} has a different trajectory order; rerun prepare.py without --measure first'.format(meta_path))
    else:
        with open(os.path.join(out_dir, 'traj_list'), 'wb') as f:
            pickle.dump(traj_list, f, protocol=4)
    with open(os.path.join(out_dir, '{}_train_distance_matrix_result'.format(measure)), 'wb') as f:
        pickle.dump(train_matrix, f, protocol=4)
    # not named *_test_distance_matrix_result on purpose: train.py would load it as query x base
    np.save(os.path.join(out_dir, '{}_test_truth.npy'.format(measure)), full_matrix(tests_simi, max_distance))
    if only_distances:
        with open(os.path.join(out_dir, 'meta_{}.json'.format(measure)), 'w') as f:
            json.dump({'measure': measure, 'max_distance': float(max_distance)}, f)
    else:
        meta = {'prefix': prefix, 'measure': measure, 'max_distance': float(max_distance),
                'train_set': len(train), 'query_set': len(test), 'base_set': len(rest), 'order': order}
        with open(meta_path, 'w') as f:
            json.dump(meta, f)
    print('wrote {} ({}): {} trajectories (train {}, query {}, base {}), max_distance {:.1f} m'.format(
        out_dir, measure, n, len(train), len(test), len(rest), max_distance))


def db_splits(prefix):
    """(train, query, base) lists of data.trajectory.idx from the data schema's split column."""
    from tools import db
    with db.connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT n FROM data.dataset WHERE name = %s', (prefix,))
        row = cur.fetchone()
        if row is None:
            raise SystemExit('dataset {} is not in data.dataset (restore the team\'s database dump first)'.format(prefix))
        n = row[0]
        cur.execute('SELECT idx, split FROM data.trajectory WHERE dataset = %s ORDER BY idx', (prefix,))
        rows = cur.fetchall()
        cur.execute('SELECT measure FROM data.ground_truth_set WHERE dataset = %s ORDER BY measure', (prefix,))
        measures = [r[0] for r in cur]
    if [i for i, _ in rows] != list(range(n)):
        raise SystemExit('{}: data.trajectory does not hold idx 0..{}'.format(prefix, n - 1))
    train = [i for i, s in rows if s == 'train']
    query = [i for i, s in rows if s == 'test']
    base = [i for i, s in rows if s not in ('train', 'test')]
    return train, query, base, measures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(PREFIXES))
    args = ap.parse_args()
    prefix = PREFIXES[args.dataset]

    from tools import db
    train, query, base, measures = db_splits(prefix)
    if (len(train), len(query)) != (N_TRAIN, N_TEST):
        raise SystemExit('{}: expected {} train and {} test trajectories, found {} and {}'.format(
            prefix, N_TRAIN, N_TEST, len(train), len(query)))
    db.save_input_rows(prefix, train, query, base)
    print('wrote convtraj.input_row for {}: train {}, query {}, base {}'.format(prefix, len(train), len(query), len(base)))
    print('ground truth available to train on: {}'.format(', '.join(measures) or 'none'))


if __name__ == '__main__':
    main()
