"""
All of TrajCL's reads and writes go through the project database (docker compose service 'db'),
never through local files. Tables (database/db/init/02_data.sql and 04_trajcl.sql):

    data.dataset, data.trajectory, data.ground_truth   shared inputs, imported by ../TSMini/import_to_db.py
    trajcl.test_trajectory                             robustness test sets (prepare_beijing.py)
    trajcl.file                                        cell space, node2vec cell embeddings and checkpoints,
                                                       keyed by path, e.g. 'data/<prefix>_cell100_cellspace.pkl'
                                                       or 'exp/snapshots/<prefix>_TrajCL_best.pt'
    trajcl.embedding                                   one vector per trajectory (embed.py)
    trajcl.training_log                                training logs

Connection settings come from the PG* environment variables (default localhost:5433, user/password str).
"""
import io
import logging
import os
import pickle
import time

import numpy as np
import pandas as pd

TEST_VARIANTS = [('raw', 0.0)] + [(v, r) for v in ('downsampling', 'distort') for r in (0.1, 0.2, 0.3, 0.4, 0.5)]


def connect():
    import psycopg
    return psycopg.connect(
        host=os.environ.get('PGHOST', 'localhost'), port=os.environ.get('PGPORT', '5433'),
        user=os.environ.get('PGUSER', 'str'), password=os.environ.get('PGPASSWORD', 'str'),
        dbname=os.environ.get('PGDATABASE', 'trajectories'))


# ----------------------------------------------------------------------------- shared inputs
def dataset_info(prefix):
    """(number of trajectories, merc_range [x_min, x_max, y_min, y_max]) of a dataset in data.dataset."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT n, merc_range FROM data.dataset WHERE name = %s', (prefix,))
        row = cur.fetchone()
    if row is None:
        raise RuntimeError(f'Dataset {prefix!r} is not imported into data.dataset')
    return row[0], list(row[1])


def trajectories(prefix, start=0, stop=None):
    """Trajectories start..stop-1 as a DataFrame with column merc_seq ([[x, y], ...] in Web Mercator), index = idx."""
    n, _ = dataset_info(prefix)
    end = n if stop is None else min(n, stop)
    with connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT idx, ST_X((dp).geom), ST_Y((dp).geom)
                       FROM (SELECT idx, ST_DumpPoints(geom) AS dp FROM data.trajectory
                             WHERE dataset = %s AND idx >= %s AND idx < %s) q
                       ORDER BY idx, (dp).path[1]""", (prefix, start, end))
        grouped = {}
        for idx, x, y in cur:
            grouped.setdefault(idx, []).append([x, y])
    if sorted(grouped) != list(range(start, end)):
        raise RuntimeError(f'{prefix}: data.trajectory is missing rows in idx {start}..{end - 1}')
    idxs = list(range(start, end))
    return pd.DataFrame({'merc_seq': [grouped[i] for i in idxs]}, index=idxs)


def ground_truth(prefix, measure, sizes=(('train', 7000), ('eval', 1000), ('test', 2000))):
    """(train, eval, test distance matrices, max_distance) from data.ground_truth."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT max_distance FROM data.ground_truth_set WHERE dataset = %s AND measure = %s', (prefix, measure))
        row = cur.fetchone()
        if row is None:
            raise RuntimeError(f'Ground truth {prefix}/{measure} is not imported into data.ground_truth_set')
        max_distance = row[0]
        parts = []
        for split, n_rows in sizes:
            cur.execute('SELECT distances FROM data.ground_truth WHERE dataset = %s AND measure = %s AND split = %s ORDER BY row',
                        (prefix, measure, split))
            matrix = np.empty((n_rows, n_rows), dtype=np.float32)
            n_read = 0
            for row_idx, values in enumerate(cur):
                if row_idx >= n_rows:
                    raise RuntimeError(f'Ground truth {prefix}/{measure}/{split} has more than {n_rows} rows')
                matrix[row_idx] = values[0]
                n_read += 1
            if n_read != n_rows:
                raise RuntimeError(f'Ground truth {prefix}/{measure}/{split} has {n_read} rows; expected {n_rows}')
            parts.append(matrix)
    return (*parts, max_distance)


# ----------------------------------------------------------------------------- trajcl.file
def file_exists(path):
    with connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT EXISTS (SELECT 1 FROM trajcl.file WHERE path = %s)', (path,))
        return cur.fetchone()[0]


def load_bytes(path):
    with connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT content FROM trajcl.file WHERE path = %s', (path,))
        row = cur.fetchone()
    if row is None:
        raise RuntimeError(f'{path} is not in trajcl.file; run the step that produces it first (see train_pipeline.py)')
    return bytes(row[0])


def save_bytes(path, data):
    with connect() as conn, conn.cursor() as cur:
        cur.execute('INSERT INTO trajcl.file (path, size, content) VALUES (%s, %s, %s) '
                    'ON CONFLICT (path) DO UPDATE SET size = EXCLUDED.size, content = EXCLUDED.content, imported_at = now()',
                    (path, len(data), data))
    logging.info('[db] saved %s (%.1f MB) to trajcl.file', path, len(data) / 1e6)


def load_pickle(path):
    return pickle.loads(load_bytes(path))


def save_pickle(path, obj):
    save_bytes(path, pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))


def load_torch(path, map_location):
    import torch
    return torch.load(io.BytesIO(load_bytes(path)), map_location=map_location, weights_only=False)


def save_torch(path, obj):
    import torch
    buf = io.BytesIO()
    torch.save(obj, buf)
    save_bytes(path, buf.getvalue())


def load_cell_embs(path):
    """Node2vec cell embeddings (a pickled tensor) onto the CPU, also when they were pickled on a GPU."""
    import torch

    class _CPUUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == 'torch.storage' and name == '_load_from_bytes':
                return lambda b: torch.load(io.BytesIO(b), map_location='cpu', weights_only=False)
            return super().find_class(module, name)

    return _CPUUnpickler(io.BytesIO(load_bytes(path))).load()


# ----------------------------------------------------------------------------- trajcl.test_trajectory
def save_test_set(prefix, variant, rate, queries, database):
    with connect() as conn, conn.cursor() as cur:
        cur.execute('DELETE FROM trajcl.test_trajectory WHERE dataset = %s AND variant = %s AND rate = %s',
                    (prefix, variant, rate))
        with cur.copy('COPY trajcl.test_trajectory (dataset, variant, rate, role, idx, points) '
                      'FROM STDIN WITH (FORMAT binary)') as copy:
            copy.set_types(['text', 'text', 'float8', 'text', 'int4', 'float8[]'])
            for role, sequences in (('query', queries), ('database', database)):
                for idx, points in enumerate(sequences):
                    copy.write_row((prefix, variant, rate, role, idx, points))
    logging.info('[db] saved test set %s %g (%d queries, %d database)', variant, rate, len(queries), len(database))


def load_test_set(prefix, variant, rate):
    """(queries, database), each a list of [[x, y], ...]."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT role, points FROM trajcl.test_trajectory '
                    'WHERE dataset = %s AND variant = %s AND rate = %s ORDER BY role, idx', (prefix, variant, rate))
        grouped = {'query': [], 'database': []}
        for role, points in cur:
            grouped[role].append(points)
    if not grouped['query'] or not grouped['database']:
        raise RuntimeError(f'Test set {prefix}/{variant}/{rate:g} is not in trajcl.test_trajectory; run prepare_beijing.py')
    return grouped['query'], grouped['database']


def test_sets_complete(prefix):
    with connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT count(DISTINCT (variant, rate)) FROM trajcl.test_trajectory WHERE dataset = %s', (prefix,))
        return cur.fetchone()[0] == len(TEST_VARIANTS)


# ----------------------------------------------------------------------------- trajcl.embedding
def save_embeddings(prefix, model, embeddings):
    """Replace model's rows in trajcl.embedding; row i is trajectory idx i."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute('DELETE FROM trajcl.embedding WHERE dataset = %s AND model = %s', (prefix, model))
        with cur.copy('COPY trajcl.embedding (dataset, model, idx, embedding) FROM STDIN WITH (FORMAT binary)') as copy:
            copy.set_types(['text', 'text', 'int4', 'float4[]'])
            for idx, vector in enumerate(embeddings):
                copy.write_row((prefix, model, idx, vector.tolist()))


def load_embeddings(prefix, model=None):
    """(embeddings [n, dim] float32 with row i = trajectory idx i, model name) from trajcl.embedding.
    model=None takes the only model stored for the dataset."""
    with connect() as conn, conn.cursor() as cur:
        if model is None:
            cur.execute('SELECT DISTINCT model FROM trajcl.embedding WHERE dataset = %s ORDER BY model', (prefix,))
            models = [r[0] for r in cur]
            if len(models) != 1:
                raise RuntimeError(f'{prefix}: trajcl.embedding holds {len(models)} models {models}; pick one with --model'
                                   if models else f'{prefix}: no embeddings in trajcl.embedding; run embed.py first')
            model = models[0]
        cur.execute('SELECT idx, embedding FROM trajcl.embedding WHERE dataset = %s AND model = %s ORDER BY idx',
                    (prefix, model))
        rows = cur.fetchall()
    if not rows:
        raise RuntimeError(f'{prefix}: no embeddings for model {model} in trajcl.embedding')
    emb = np.empty((len(rows), len(rows[0][1])), dtype=np.float32)
    for idx, vector in rows:
        emb[idx] = vector
    return emb, model


def embeddings_complete(prefix, model):
    with connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT (SELECT count(*) FROM trajcl.embedding WHERE dataset = %s AND model = %s)
                            = (SELECT n FROM data.dataset WHERE name = %s)""", (prefix, model, prefix))
        return bool(cur.fetchone()[0])


# ----------------------------------------------------------------------------- trajcl.training_log
def save_log(file_name, content):
    with connect() as conn, conn.cursor() as cur:
        cur.execute('INSERT INTO trajcl.training_log (file_name, content) VALUES (%s, %s) '
                    'ON CONFLICT (file_name) DO UPDATE SET content = EXCLUDED.content', (file_name, content))


def latest_log(pattern):
    """Content of the newest trajcl.training_log entry whose file_name matches the SQL LIKE pattern, or ''."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT content FROM trajcl.training_log WHERE file_name LIKE %s ORDER BY file_name DESC LIMIT 1',
                    (pattern,))
        row = cur.fetchone()
    return row[0] if row else ''


class LogHandler(logging.Handler):
    """Logging handler that keeps the log in trajcl.training_log instead of a file.
    Written every `every` seconds and when logging shuts down, so a crashed run still leaves its log."""

    def __init__(self, file_name, every=60):
        super().__init__()
        self.file_name, self.every = file_name, every
        self.lines, self.last = [], 0.0
        self.setFormatter(logging.Formatter('[%(filename)s:%(lineno)s %(funcName)s()] -> %(message)s'))

    def emit(self, record):
        self.lines.append(self.format(record))
        if time.time() - self.last >= self.every:
            self.flush()

    def flush(self):
        if not self.lines:
            return
        self.last = time.time()
        try:
            save_log(self.file_name, '\n'.join(self.lines) + '\n')
        except Exception as e:  # never let logging stop training
            self.last = time.time()
            print(f'[db] could not save log {self.file_name}: {e}')

    def close(self):
        self.flush()
        super().close()
