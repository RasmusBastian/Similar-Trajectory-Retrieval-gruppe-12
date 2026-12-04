"""
ConvTraj's reads and writes in the project database (docker compose service 'db'). Tables
(database/db/init/02_data.sql and 05_convtraj.sql):

    data.dataset, data.trajectory              shared inputs: trajectories (Web-Mercator metres)
    data.ground_truth_set, data.ground_truth   shared inputs: ground truth of every measure (full matrices, metres)
    convtraj.input_row                         ConvTraj's train | query | base order over data.trajectory (prepare.py)
    convtraj.file                              trained models and test scores, keyed by path,
                                               e.g. 'exp/beijing_20200/model/beijing_20200_frechet'
    convtraj.embedding                         one vector per trajectory (embed.py)
    convtraj.training_log                      training logs

Only exp/<run>/ is still written locally, as scratch space for upstream's train.py (its config copy and the
embeddings it extracts, which embed.py then stores here). Connection settings come from the PG* environment
variables (default localhost:5433, user/password str).
"""
import io
import json
import logging
import os
import subprocess
import sys
import time

import numpy as np

ROLES = (('train', 'train'), ('query', 'test'))   # ConvTraj role -> data.trajectory / data.ground_truth split


def connect():
    import psycopg
    return psycopg.connect(
        host=os.environ.get('PGHOST', 'localhost'), port=os.environ.get('PGPORT', '5433'),
        user=os.environ.get('PGUSER', 'str'), password=os.environ.get('PGPASSWORD', 'str'),
        dbname=os.environ.get('PGDATABASE', 'trajectories'))


# ----------------------------------------------------------------------------- convtraj.input_row
def save_input_rows(prefix, train, query, base):
    """Replace the dataset's rows in convtraj.input_row: row k of train + query + base is that trajectory idx."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute('DELETE FROM convtraj.input_row WHERE dataset = %s', (prefix,))
        with cur.copy('COPY convtraj.input_row (dataset, row, idx, role) FROM STDIN') as copy:
            row = 0
            for role, idxs in (('train', train), ('query', query), ('base', base)):
                for idx in idxs:
                    copy.write_row((prefix, row, int(idx), role))
                    row += 1


def has_input_rows(prefix):
    with connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT EXISTS (SELECT 1 FROM convtraj.input_row WHERE dataset = %s)', (prefix,))
        return cur.fetchone()[0]


def load_order(prefix):
    """(order, meta): order[k] = data.trajectory.idx of row k; meta = split sizes as in upstream's meta.json."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT idx, role FROM convtraj.input_row WHERE dataset = %s ORDER BY row', (prefix,))
        rows = cur.fetchall()
    if not rows:
        raise SystemExit('{}: convtraj.input_row is empty; run prepare.py --dataset ... first'.format(prefix))
    roles = [r for _, r in rows]
    meta = {'train_set': roles.count('train'), 'query_set': roles.count('query'), 'base_set': roles.count('base')}
    if roles != ['train'] * meta['train_set'] + ['query'] * meta['query_set'] + ['base'] * meta['base_set']:
        raise SystemExit('{}: convtraj.input_row is not ordered train | query | base; rerun prepare.py'.format(prefix))
    return [i for i, _ in rows], meta


def _ground_truth(cur, prefix, measure, split, expected_idxs):
    """One split's full distance matrix divided by max_distance, checked against ConvTraj's row order."""
    cur.execute('SELECT max_distance FROM data.ground_truth_set WHERE dataset = %s AND measure = %s', (prefix, measure))
    row = cur.fetchone()
    if row is None:
        raise SystemExit('no {} ground truth for {} in data.ground_truth_set '
                         '(see models/scripts/compute_ground_truth.py)'.format(measure, prefix))
    max_distance = row[0]
    cur.execute('SELECT idx, distances FROM data.ground_truth WHERE dataset = %s AND measure = %s AND split = %s '
                'ORDER BY row', (prefix, measure, split))
    rows = cur.fetchall()
    if [r[0] for r in rows] != list(expected_idxs):
        raise SystemExit('{}/{}/{}: ground-truth rows do not match convtraj.input_row; rerun prepare.py'.format(
            prefix, measure, split))
    # float32 throughout (the stored REAL values, divided in float32): bit-identical to the files the earlier
    # ConvTraj runs trained on
    m = np.array([r[1] for r in rows], dtype=np.float32)
    return m / np.float32(max_distance), max_distance


def load_test_truth(prefix, measure, order=None, meta=None):
    """Query x query ground truth (2000 x 2000, distance / max_distance), the matrix embed.py evaluates on."""
    if order is None:
        order, meta = load_order(prefix)
    q0, q1 = meta['train_set'], meta['train_set'] + meta['query_set']
    with connect() as conn, conn.cursor() as cur:
        return _ground_truth(cur, prefix, measure, 'test', order[q0:q1])[0]


def load_inputs(prefix, measure):
    """Everything train.py needs, straight from the database:
    (traj_list [[lon, lat], ...] in ConvTraj's order, train x train distance matrix / max_distance, meta)."""
    from prepare import merc_to_lonlat

    order, meta = load_order(prefix)
    with connect() as conn, conn.cursor() as cur:
        train_matrix, max_distance = _ground_truth(cur, prefix, measure, 'train', order[:meta['train_set']])
        cur.execute("""SELECT idx, ST_X((dp).geom), ST_Y((dp).geom)
                       FROM (SELECT idx, ST_DumpPoints(geom) AS dp FROM data.trajectory WHERE dataset = %s) q
                       ORDER BY idx, (dp).path[1]""", (prefix,))
        grouped = {}
        for idx, x, y in cur:
            grouped.setdefault(idx, []).append((x, y))
    missing = [i for i in order if i not in grouped]
    if missing:
        raise SystemExit('{}: {} trajectories of convtraj.input_row are not in data.trajectory'.format(prefix, len(missing)))
    traj_list = [merc_to_lonlat(grouped[i]).tolist() for i in order]
    meta = dict(meta, prefix=prefix, measure=measure, max_distance=float(max_distance), order=order)
    print('read {} trajectories and the {} ground truth of {} from the database'.format(len(order), measure, prefix))
    return traj_list, train_matrix, meta


# ----------------------------------------------------------------------------- convtraj.file
def file_exists(path):
    with connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT EXISTS (SELECT 1 FROM convtraj.file WHERE path = %s)', (path,))
        return cur.fetchone()[0]


def load_bytes(path):
    with connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT content FROM convtraj.file WHERE path = %s', (path,))
        row = cur.fetchone()
    if row is None:
        raise SystemExit('{} is not in convtraj.file; run the step that produces it first (see train_pipeline.py)'.format(path))
    return bytes(row[0])


def save_bytes(path, data):
    with connect() as conn, conn.cursor() as cur:
        cur.execute('INSERT INTO convtraj.file (path, size, content) VALUES (%s, %s, %s) '
                    'ON CONFLICT (path) DO UPDATE SET size = EXCLUDED.size, content = EXCLUDED.content, imported_at = now()',
                    (path, len(data), data))
    print('[db] saved {} ({:.1f} MB) to convtraj.file'.format(path, len(data) / 1e6))


def save_json(path, obj):
    save_bytes(path, json.dumps(obj, indent=2).encode())


def load_torch(path, map_location):
    import torch
    return torch.load(io.BytesIO(load_bytes(path)), map_location=map_location)


def model_path(run, flag):
    """convtraj.file key of the model trained in exp/<run>/ with --train_flag flag (same path train.py writes locally)."""
    return 'exp/{}/model/{}'.format(run, flag)


# ----------------------------------------------------------------------------- convtraj.embedding
def save_embeddings(prefix, model, embeddings):
    """Replace model's rows in convtraj.embedding; row i is trajectory idx i."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute('DELETE FROM convtraj.embedding WHERE dataset = %s AND model = %s', (prefix, model))
        with cur.copy('COPY convtraj.embedding (dataset, model, idx, embedding) FROM STDIN WITH (FORMAT binary)') as copy:
            copy.set_types(['text', 'text', 'int4', 'float4[]'])
            for idx, vector in enumerate(embeddings):
                copy.write_row((prefix, model, idx, vector.tolist()))
    print('[db] saved {} embeddings of model {} to convtraj.embedding'.format(len(embeddings), model))


def load_embeddings(prefix, model):
    """[n, dim] float32 with row i = trajectory idx i."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT idx, embedding FROM convtraj.embedding WHERE dataset = %s AND model = %s ORDER BY idx',
                    (prefix, model))
        rows = cur.fetchall()
    if not rows:
        raise SystemExit('{}: no embeddings for model {} in convtraj.embedding; run embed.py first'.format(prefix, model))
    emb = np.empty((len(rows), len(rows[0][1])), dtype=np.float32)
    for idx, vector in rows:
        emb[idx] = vector
    return emb


def embeddings_complete(prefix, model):
    with connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT (SELECT count(*) FROM convtraj.embedding WHERE dataset = %s AND model = %s)
                            = (SELECT n FROM data.dataset WHERE name = %s)""", (prefix, model, prefix))
        return bool(cur.fetchone()[0])


# ----------------------------------------------------------------------------- convtraj.training_log
def save_log(file_name, content):
    with connect() as conn, conn.cursor() as cur:
        cur.execute('INSERT INTO convtraj.training_log (file_name, content) VALUES (%s, %s) '
                    'ON CONFLICT (file_name) DO UPDATE SET content = EXCLUDED.content', (file_name, content))


def run_logged(cmd, cwd, log_name, every=60):
    """Run cmd, echo its output and keep it in convtraj.training_log under log_name
    (saved every `every` seconds and at the end, so a crashed run still leaves its log). Returns the exit code."""
    lines, last = [], time.time()

    def flush():
        try:
            save_log(log_name, ''.join(lines))
        except Exception as e:  # never let logging stop training
            print('[db] could not save log {}: {}'.format(log_name, e))

    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        sys.stdout.write(line)
        lines.append(line)
        if time.time() - last >= every:
            flush()
            last = time.time()
    proc.wait()
    lines.append('\n[exit code {}]\n'.format(proc.returncode))
    flush()
    logging.info('[db] saved log %s to convtraj.training_log', log_name)
    return proc.returncode


def log_name(kind, run):
    return '{}_{}_{}.log'.format(kind, run, time.strftime('%Y%m%d_%H%M%S'))
