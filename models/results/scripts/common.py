"""
Shared helpers for robustness.py and efficiency.py: database access, the seeded query set,
the query/database split and the perturbations. No model code here (see models_io.py).

Coordinates are Web-Mercator metres (EPSG:3857), as stored in data.trajectory.geom.
"""
import os

import numpy as np
import psycopg

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)                  # models/results
MODELS = os.path.dirname(RESULTS)                # models
PARTS = os.path.join(RESULTS, 'parts')           # per-model intermediate CSVs

DATASET = 'beijing_20200'
SEED = 2000
N_QUERIES = 1000
TEST_LO, TEST_HI = 42953, 44952                  # test split, inclusive
MERC_SCALE = 1.304                               # real metres -> Web-Mercator metres at Beijing (1/cos 40 deg)
K = 10

MODEL_NAMES = ('TrajCL', 'TSMini', 'ConvTraj')   # column order of the report tables


def connect():
    return psycopg.connect(
        host=os.environ.get('PGHOST', 'localhost'), port=os.environ.get('PGPORT', '5433'),
        user=os.environ.get('PGUSER', 'str'), password=os.environ.get('PGPASSWORD', 'str'),
        dbname=os.environ.get('PGDATABASE', 'trajectories'))


def load_trajectories():
    """All trajectories of the dataset, list index = data.trajectory.idx, each an (n, 2) float64 array."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT n FROM data.dataset WHERE name = %s', (DATASET,))
        n = cur.fetchone()[0]
        cur.execute("""SELECT idx, ST_X((dp).geom), ST_Y((dp).geom)
                       FROM (SELECT idx, ST_DumpPoints(geom) AS dp FROM data.trajectory WHERE dataset = %s) q
                       ORDER BY idx, (dp).path[1]""", (DATASET,))
        grouped = {}
        for idx, x, y in cur:
            grouped.setdefault(idx, []).append((x, y))
    assert sorted(grouped) == list(range(n)), 'data.trajectory does not hold idx 0..n-1'
    return [np.asarray(grouped[i], dtype=np.float64) for i in range(n)]


def merc_range():
    with connect() as conn, conn.cursor() as cur:
        cur.execute('SELECT merc_range FROM data.dataset WHERE name = %s', (DATASET,))
        return [float(v) for v in cur.fetchone()[0]]


def test_ground_truth():
    """(test idx list in row order, 2000 x 2000 Frechet distance matrix in metres) from data.ground_truth."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute("""SELECT idx, distances FROM data.ground_truth
                       WHERE dataset = %s AND measure = 'frechet' AND split = 'test' ORDER BY row""", (DATASET,))
        rows = cur.fetchall()
    idx = [r[0] for r in rows]
    assert idx == list(range(TEST_LO, TEST_HI + 1)), 'unexpected test-split rows in data.ground_truth'
    return idx, np.array([r[1] for r in rows], dtype=np.float64)


def stored_embeddings(schema, model_key, n):
    """The model's embeddings of all n trajectories as stored in <schema>.embedding (row = idx)."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute(f'SELECT idx, embedding FROM {schema}.embedding WHERE dataset = %s AND model = %s',
                    (DATASET, model_key))
        rows = cur.fetchall()
    assert len(rows) == n, f'{schema}.embedding/{model_key}: {len(rows)} rows, expected {n}'
    E = np.empty((n, len(rows[0][1])), dtype=np.float32)
    for i, e in rows:
        E[i] = e
    return E


def query_ids():
    """1,000 random trajectories of the test split, seed 2000 (same for every model and both parts)."""
    rng = np.random.default_rng(SEED)
    return np.sort(rng.choice(np.arange(TEST_LO, TEST_HI + 1), N_QUERIES, replace=False))


def split_halves(t):
    """Same split as TrajCL's robustness sets (TrajCL/utils/preprocessing.py): even points = query, odd = database."""
    return t[::2].copy(), t[1::2].copy()


# ----------------------------------------------------------------------------- perturbations (query half only)
CONDITIONS = [
    ('a_unchanged', 'a) Uændret'),
    ('b_drop20', 'b) 20 % punkter fjernet'),
    ('c_drop40', 'c) 40 % punkter fjernet'),
    ('d_shift100', 'd) Punkter flyttet 100 m'),
    ('e_shift500', 'e) Punkter flyttet 500 m'),
]
# Supplementary, not in the plan: the other reading of d)/e), the whole query half moved as one piece.
EXTRA_CONDITIONS = [
    ('d2_translate100', 'd2) Hele query-halvdelen forskudt 100 m (tillæg)'),
    ('e2_translate500', 'e2) Hele query-halvdelen forskudt 500 m (tillæg)'),
]


def _drop(t, frac, rng):
    """Remove round(frac * n) points at random, never the first or the last."""
    n = len(t)
    k = min(int(round(frac * n)), n - 2)
    drop = rng.choice(np.arange(1, n - 1), k, replace=False)
    keep = np.setdiff1d(np.arange(n), drop)
    return t[keep]


def _shift(t, metres, rng):
    """Move every point `metres` real metres in its own uniformly random direction."""
    a = rng.uniform(0, 2 * np.pi, len(t))
    r = metres * MERC_SCALE
    return t + np.stack([r * np.cos(a), r * np.sin(a)], axis=1)


def perturb(cond, t, rng):
    if cond == 'a_unchanged':
        return t.copy()
    if cond == 'b_drop20':
        return _drop(t, 0.2, rng)
    if cond == 'c_drop40':
        return _drop(t, 0.4, rng)
    if cond == 'd_shift100':
        return _shift(t, 100, rng)
    if cond == 'e_shift500':
        return _shift(t, 500, rng)
    if cond == 'd2_translate100':
        return _translate(t, 100, rng)
    if cond == 'e2_translate500':
        return _translate(t, 500, rng)
    raise ValueError(cond)


def _translate(t, metres, rng):
    """Move the whole trajectory `metres` real metres in one uniformly random direction."""
    a = rng.uniform(0, 2 * np.pi)
    r = metres * MERC_SCALE
    return t + np.array([r * np.cos(a), r * np.sin(a)])


def query_halves(trajs, qids):
    """{condition: [perturbed query half per query]} and [database half per query]; deterministic (seed 2000)."""
    halves = [split_halves(trajs[i]) for i in qids]
    db_halves = [h[1] for h in halves]
    out = {}
    for ci, (cond, _) in enumerate(CONDITIONS + EXTRA_CONDITIONS):
        rng = np.random.default_rng([SEED, ci])
        out[cond] = [perturb(cond, h[0], rng) for h in halves]
    return out, db_halves
