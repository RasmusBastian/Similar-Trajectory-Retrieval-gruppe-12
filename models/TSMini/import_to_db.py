#!/usr/bin/env python3
"""
Load a dataset made by prepare_data.py into the project database (the shared data schema), so
TSMini and TrajCL can train on it. Only needed when building a new dataset; normally the team
restores the database dump instead (database/scripts/database_dump.py), which already holds the
data, ground truth, trained models, embeddings and logs.

    data/<prefix>.h5                             -> data.dataset, data.trajectory
    data/<prefix>_traj_simi_dict_<measure>.pkl   -> data.ground_truth_set, data.ground_truth

Run through Docker from the repository root (no local Python setup needed):

    docker compose run --rm --build tsmini-import              # import what is not there yet
    docker compose run --rm --build tsmini-import --replace    # delete the dataset and import it again

Connection settings come from the PG* environment variables.
"""
import argparse
import glob
import os
import pickle
import sys

import h5py
import numpy as np
import psycopg

SQL_DIR = os.environ.get("SQL_DIR", "/app/sql")
N_TRAIN, N_EVAL, N_TEST = 7000, 1000, 2000  # TSMini's split of the 10,000 trajectories from int(0.7 * n)


def connect():
    return psycopg.connect(
        host=os.environ.get("PGHOST", "localhost"),
        port=os.environ.get("PGPORT", "5433"),
        user=os.environ.get("PGUSER", "str"),
        password=os.environ.get("PGPASSWORD", "str"),
        dbname=os.environ.get("PGDATABASE", "trajectories"),
    )


def exists(cur, sql, *params):
    cur.execute(f"SELECT EXISTS ({sql})", params)
    return cur.fetchone()[0]


def linestring(points, srid):
    return f"SRID={srid};LINESTRING({','.join(f'{x!r} {y!r}' for x, y in points)})"


# ----------------------------------------------------------------------------- inputs
def split_of(idx, n):
    off = int(n * 0.7)
    for name, lo, hi in (("train", 0, N_TRAIN), ("eval", N_TRAIN, N_TRAIN + N_EVAL),
                         ("test", N_TRAIN + N_EVAL, N_TRAIN + N_EVAL + N_TEST)):
        if off + lo <= idx < off + hi:
            return name
    return "unused"


def import_dataset(cur, prefix, h5_path):
    with h5py.File(h5_path, "r") as f:
        n = int(f.attrs["n"])
        merc_range = [float(v) for v in f.attrs["merc_range"]]
        trajs = [f[f"/trajs_merc/{i}"][:] for i in range(n)]
    cur.execute("INSERT INTO data.dataset (name, n, merc_range, source) VALUES (%s, %s, %s, %s)",
                (prefix, n, merc_range, "prepare_data.py"))
    with cur.copy("COPY data.trajectory (dataset, idx, split, n_points, geom) FROM STDIN") as copy:
        for i, t in enumerate(trajs):
            copy.write_row((prefix, i, split_of(i, n), len(t), linestring(t.tolist(), 3857)))
    print(f"  dataset {prefix}: {n} trajectories")
    return n


def import_ground_truth(cur, prefix, measure, pkl_path, n):
    with open(pkl_path, "rb") as f:
        trains, evals, tests, max_distance = pickle.load(f)
    cur.execute("INSERT INTO data.ground_truth_set (dataset, measure, max_distance) VALUES (%s, %s, %s)",
                (prefix, measure, float(max_distance)))
    off = int(n * 0.7)
    with cur.copy("COPY data.ground_truth (dataset, measure, split, row, idx, distances) FROM STDIN "
                  "WITH (FORMAT binary)") as copy:
        copy.set_types(["text", "text", "text", "int4", "int4", "float4[]"])
        for split, upper, base in (("train", trains, 0), ("eval", evals, N_TRAIN), ("test", tests, N_TRAIN + N_EVAL)):
            full = np.asarray(upper, dtype=np.float32)
            full = full + full.T  # stored upper-triangular with zeros below
            for r, row in enumerate(full):
                copy.write_row((prefix, measure, split, r, off + base + r, row.tolist()))
            print(f"  ground_truth {measure} {split}: {len(full)}x{len(full)}")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)), help="TSMini folder")
    ap.add_argument("--prefix", default="beijing_20200")
    ap.add_argument("--replace", action="store_true", help="delete the dataset (and everything that uses it) first")
    args = ap.parse_args()

    root, prefix = args.root, args.prefix
    h5 = os.path.join(root, "data", prefix + ".h5")

    with connect() as conn, conn.cursor() as cur:
        for schema_file in ("02_data.sql", "03_tsmini.sql"):
            with open(os.path.join(SQL_DIR, schema_file)) as f:
                cur.execute(f.read())
        if args.replace:
            cur.execute("DELETE FROM data.ground_truth WHERE dataset = %s", (prefix,))
            cur.execute("DELETE FROM data.dataset WHERE name = %s", (prefix,))
            print(f"deleted dataset {prefix}")

        if exists(cur, "SELECT 1 FROM data.dataset WHERE name = %s", prefix):
            print(f"dataset {prefix} already imported")
        elif not os.path.isfile(h5):
            sys.exit(f"{h5} not found; make it with prepare_data.py")
        else:
            import_dataset(cur, prefix, h5)
        cur.execute("SELECT n FROM data.dataset WHERE name = %s", (prefix,))
        n = cur.fetchone()[0]

        for pkl in sorted(glob.glob(os.path.join(root, "data", f"{prefix}_traj_simi_dict_*.pkl"))):
            measure = os.path.basename(pkl)[len(prefix + "_traj_simi_dict_"):-len(".pkl")]
            if exists(cur, "SELECT 1 FROM data.ground_truth_set WHERE dataset = %s AND measure = %s", prefix, measure):
                print(f"ground truth {measure} already imported")
            else:
                import_ground_truth(cur, prefix, measure, pkl, n)
        print("committing...")
    print("done")


if __name__ == "__main__":
    main()
