#!/usr/bin/env python3
"""
Build ConvTraj's input files from the project database, so all three models use the same trajectories,
splits and Frechet ground truth as TSMini and TrajCL. Run from this folder with the database running
(docker compose up -d db, and the team's dump restored, see the root README):

    python prepare.py --dataset beijing
    python prepare.py --dataset beijing --measure hausdorff   # another ground truth, see below

Reads   data.dataset, data.trajectory                         trajectories (Web-Mercator metres)
        data.ground_truth_set, data.ground_truth              ground truth (full symmetric matrices, metres)
Writes  data/<prefix>/traj_list                                 list of [[lon, lat], ...], in ConvTraj's order
        data/<prefix>/frechet_train_distance_matrix_result      7000 x 7000 float32, Frechet / max_distance
        data/<prefix>/frechet_test_truth.npy                    2000 x 2000 float32, test split, for embed.py
        data/<prefix>/meta.json                                 split sizes and the row order (see below)

ConvTraj expects one list ordered train | query | base. TSMini uses 10,000 trajectories from
index int(0.7 * n): 7000 train, 1000 eval, 2000 test. Here:
    train = TSMini's train split (7000), the only part ConvTraj trains on
    query = TSMini's test split (2000), evaluated by embed.py exactly like TSMini/TrajCL do
    base  = every other trajectory (incl. TSMini's eval split), embedded only for similarity search
meta.json's "order"[k] is the trajectory index (= data.trajectory.idx) of row k of traj_list.

Distances are divided by max_distance like TSMini does, so they are 0..1 and the triplet loss
works on the same scale as upstream's Porto/Geolife distances (which are in degrees).

--measure (frechet, hausdorff or dtw; default frechet) picks the ground truth in data.ground_truth. The distance files are
named after the measure, so several measures live side by side in data/<prefix>/. traj_list and meta.json do not
depend on the measure: if they already exist, only the measure's two distance files (and meta_<measure>.json with
its max_distance) are written, after checking that the trajectory order is unchanged.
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
    simi: (train, eval, test full symmetric distance matrices in metres, max_distance), as load_database returns."""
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


def connect():
    import psycopg
    return psycopg.connect(
        host=os.environ.get('PGHOST', 'localhost'), port=os.environ.get('PGPORT', '5433'),
        user=os.environ.get('PGUSER', 'str'), password=os.environ.get('PGPASSWORD', 'str'),
        dbname=os.environ.get('PGDATABASE', 'trajectories'))


def load_database(prefix, measure='frechet'):
    """All trajectories of the dataset (row i = idx i) and the measure's ground truth from the shared data schema."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT n FROM data.dataset WHERE name = %s', (prefix,))
        row = cur.fetchone()
        if row is None:
            raise SystemExit('dataset {} is not in data.dataset (restore the team\'s database dump first)'.format(prefix))
        n = row[0]
        cur.execute('SELECT max_distance FROM data.ground_truth_set WHERE dataset = %s AND measure = %s',
                    (prefix, measure))
        row = cur.fetchone()
        if row is None:
            raise SystemExit('no {} ground truth for {} in data.ground_truth_set'.format(measure, prefix))
        max_distance = row[0]

        cur.execute("""SELECT idx, ST_X((dp).geom), ST_Y((dp).geom)
                       FROM (SELECT idx, ST_DumpPoints(geom) AS dp FROM data.trajectory WHERE dataset = %s) q
                       ORDER BY idx, (dp).path[1]""", (prefix,))
        grouped = {}
        for idx, x, y in cur:
            grouped.setdefault(idx, []).append((x, y))
        if sorted(grouped) != list(range(n)):
            raise SystemExit('{}: data.trajectory does not hold idx 0..{}'.format(prefix, n - 1))
        trajs = [np.asarray(grouped[i], dtype=np.float64) for i in range(n)]

        mats = []
        for split, size in (('train', N_TRAIN), ('eval', N_EVAL), ('test', N_TEST)):
            cur.execute('SELECT distances FROM data.ground_truth WHERE dataset = %s AND measure = %s AND split = %s '
                        'ORDER BY row', (prefix, measure, split))
            m = np.array([r[0] for r in cur], dtype=np.float32)
            if m.shape != (size, size):
                raise SystemExit('{}/{}/{}: ground truth has shape {}, expected {}x{}'.format(
                    prefix, measure, split, m.shape, size, size))
            mats.append(m)
    print('read {} trajectories and the {} ground truth of {} from the database'.format(n, measure, prefix))
    return trajs, (*mats, max_distance)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=list(PREFIXES))
    ap.add_argument('--measure', default='frechet', choices=MEASURES)
    args = ap.parse_args()
    prefix = PREFIXES[args.dataset]
    trajs, simi = load_database(prefix, args.measure)
    build(trajs, simi, os.path.join(HERE, 'data', prefix), prefix, args.measure)


if __name__ == '__main__':
    main()
