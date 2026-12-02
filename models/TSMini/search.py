#!/usr/bin/env python3
"""
Search Beijing trajectories with TSMini embeddings stored in the project database.

Everything is read from and written to PostgreSQL (docker compose service 'db'), no local files:
  data.dataset / data.trajectory   the trajectories (Web-Mercator metres)
  tsmini.file                      the trained model (exp/snapshots/<prefix>_trajsimi_TSMini_<measure>_best.pt)
  tsmini.embedding                 one 128-number vector per trajectory, written by `embed`

Run from inside the TSMini folder (venv active, database running):

  python search.py embed                       # embed every trajectory with the model in tsmini.file
  python search.py query --idx 5 --k 10        # most similar trajectories to #5
  python search.py query --idx 5 --plot q.png  # ... and draw them on a map
  python search.py eval  --nq 200              # how well does embedding search match exact search?

How it works: the encoder maps each trajectory to a 128-number vector; TSMini was
trained so that the L1 distance between two vectors approximates the Frechet distance
between the trajectories. So "most similar trajectories" = nearest vectors.
Connection settings come from the PG* environment variables (default localhost:5433).
"""
import argparse
import sys
import time

import numpy as np
from numba import njit, prange

from config import Config
from utils.cellspace import create_cellspace
from utils import db
from utils.db import connect as _db_connection
from utils.traj import preprocess_traj, padding_traj
from prepare_data import frechet  # exact discrete Frechet (numba)


# ----------------------------------------------------------------------------- data
def load_all(prefix):
    """All trajectories of the dataset, ordered by idx, and the dataset's merc_range."""
    with _db_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT n, merc_range FROM data.dataset WHERE name = %s", (prefix,))
        row = cur.fetchone()
        if row is None:
            raise RuntimeError(f"Dataset {prefix!r} is not imported into data.dataset")
        # The training loader selects only the 10,000-trajectory slice; search needs the full dataset.
        cur.execute("""SELECT idx, ST_X((dp).geom), ST_Y((dp).geom)
                       FROM (SELECT idx, ST_DumpPoints(geom) AS dp FROM data.trajectory WHERE dataset = %s) q
                       ORDER BY idx, (dp).path[1]""", (prefix,))
        grouped = {}
        for idx, x, y in cur:
            grouped.setdefault(idx, []).append([x, y])
    if sorted(grouped) != list(range(row[0])):
        raise RuntimeError(f"{prefix}: data.trajectory does not hold idx 0..{row[0] - 1}")
    return [np.asarray(grouped[i]) for i in range(row[0])], list(row[1])


def pad_all(trajs):
    P = np.zeros((len(trajs), max(map(len, trajs)), 2))
    L = np.zeros(len(trajs), dtype=np.int64)
    for i, t in enumerate(trajs):
        P[i, : len(t)] = t
        L[i] = len(t)
    return P, L


@njit(parallel=True, cache=True)
def exact_one_to_all(q, lq, P, L):
    out = np.empty(P.shape[0])
    for i in prange(P.shape[0]):
        out[i] = frechet(q, lq, P[i], L[i])
    return out


# ----------------------------------------------------------------------------- model and embeddings
def checkpoint_name():
    return f"{Config.dataset_prefix}_trajsimi_{Config.trajsimi_encoder_name}_"            f"{Config.trajsimi_measure_fn_name}_best{Config.dumpfile_uniqueid}.pt"


def load_model():
    """The trained encoder from tsmini.file (saved there by train_trajsimi.py)."""
    from model.tsmini import TSMini
    model = TSMini().to(Config.device)
    model.load_state_dict(db.load_torch(f"{Config.checkpoint_dir}/{checkpoint_name()}", map_location=Config.device)["encoder"])
    model.eval()
    return model


def embed(model, trajs, space, bs=256):
    import torch
    outs = []
    with torch.no_grad():
        for s in range(0, len(trajs), bs):
            batch = [preprocess_traj(t.tolist(), space, 0) for t in trajs[s : s + bs]]
            x, l = padding_traj(batch)
            x = torch.tensor(x, dtype=torch.float).to(Config.device)
            l = torch.tensor(l, dtype=torch.long).to(Config.device)
            outs.append(model(x, l).cpu())
            if (s // bs) % 20 == 0:
                print(f"  embedded {min(s + bs, len(trajs))}/{len(trajs)}", flush=True)
    return torch.cat(outs).numpy().astype(np.float32)


def save_embeddings(prefix, model_name, E):
    """Replace this model's rows in tsmini.embedding."""
    with _db_connection() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM tsmini.embedding WHERE dataset = %s AND model = %s", (prefix, model_name))
        with cur.copy("COPY tsmini.embedding (dataset, model, idx, embedding) FROM STDIN WITH (FORMAT binary)") as copy:
            copy.set_types(["text", "text", "int4", "float4[]"])
            for i, e in enumerate(E):
                copy.write_row((prefix, model_name, i, e.tolist()))
    print(f"saved {E.shape[0]} x {E.shape[1]} embeddings to tsmini.embedding (model {model_name})")


def mode_embed(trajs, merc_range):
    space = create_cellspace(*merc_range, Config.cell_size, Config.cell_size, Config.cellspace_buffer)
    model = load_model()
    print(f"embedding {len(trajs)} trajectories on {Config.device} ...")
    t0 = time.time()
    E = embed(model, trajs, space)
    print(f"done in {time.time() - t0:.1f}s")
    save_embeddings(Config.dataset_prefix, checkpoint_name(), E)


def get_embeddings(prefix, n):
    with _db_connection() as conn, conn.cursor() as cur:
        cur.execute("""SELECT model, idx, embedding FROM tsmini.embedding
                       WHERE dataset = %s ORDER BY model, idx""", (prefix,))
        rows = cur.fetchall()
    if not rows:
        raise RuntimeError(f"{prefix} embeddings are missing from tsmini.embedding; run `python search.py embed` "
                           "or restore the database dump first")
    models = {row[0] for row in rows}
    if len(models) != 1 or len(rows) != n:
        raise RuntimeError(f"Expected one complete {prefix} embedding set; found models={models}, rows={len(rows)}")
    embeddings = np.empty((len(rows), len(rows[0][2])), dtype=np.float32)
    for _, idx, embedding in rows:
        embeddings[idx] = embedding
    print(f"loaded database embeddings {embeddings.shape} (model {next(iter(models))})")
    return embeddings


def l1_to_all(E, q):
    d = np.abs(E - E[q]).sum(axis=1)
    d[q] = np.inf  # a trajectory is not its own neighbour
    return d


def split_of(idx, n):
    off = int(n * 0.7)
    if off <= idx < off + 7000:
        return "train (seen in training)"
    if off + 7000 <= idx < off + 8000:
        return "eval (used for early stopping)"
    if off + 8000 <= idx < off + 10000:
        return "test (held out)"
    return "unused in training"


# ----------------------------------------------------------------------------- modes
def mode_query(args, trajs, E, P, L):
    n = len(trajs)
    q = args.idx
    d_emb = l1_to_all(E, q)
    top_emb = np.argsort(d_emb)[: args.k]
    d_ex = exact_one_to_all(P[q], L[q], P, L)
    d_ex[q] = np.inf
    top_ex = np.argsort(d_ex)[: args.k]
    cand = np.argsort(d_emb)[: args.rerank]
    top_rr = cand[np.argsort(d_ex[cand])][: args.k]

    print(f"\nquery #{q}: {len(trajs[q])} points, {split_of(q, n)}")
    print(f"\n{'rank':>4} {'idx':>7} {'emb L1':>9} {'exact Frechet (m)':>18}  in exact top-{args.k}?")
    exact_set = set(top_ex.tolist())
    for r, i in enumerate(top_emb, 1):
        print(f"{r:>4} {i:>7} {d_emb[i]:>9.3f} {d_ex[i]:>18.1f}  {'yes' if i in exact_set else 'no'}")
    hit = len(exact_set & set(top_emb.tolist()))
    hit_rr = len(exact_set & set(top_rr.tolist()))
    print(f"\nembedding search found {hit}/{args.k} of the true top-{args.k}")
    print(f"embedding top-{args.rerank} + exact rerank found {hit_rr}/{args.k}")

    if args.plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed: uv pip install matplotlib")
            return
        fig, ax = plt.subplots(figsize=(8, 8))
        for i in top_emb:
            ax.plot(trajs[i][:, 0], trajs[i][:, 1], color="tab:blue", alpha=0.5, lw=1)
        ax.plot(trajs[q][:, 0], trajs[q][:, 1], color="tab:red", lw=2.5, label=f"query #{q}")
        ax.plot([], [], color="tab:blue", label=f"top-{args.k} by embedding")
        ax.set_aspect("equal"); ax.legend(); ax.set_title("TSMini most-similar search (Web Mercator, m)")
        fig.savefig(args.plot, dpi=150, bbox_inches="tight")
        print(f"saved {args.plot}")


def mode_eval(args, trajs, E, P, L):
    n = len(trajs)
    off = int(n * 0.7)
    pool = np.array([i for i in range(n) if not (off <= i < off + 7000)])  # not in the training slice
    rng = np.random.default_rng(args.seed)
    qs = rng.choice(pool, size=min(args.nq, len(pool)), replace=False)
    hr10, r10_50, t_emb, t_ex = [], [], 0.0, 0.0
    for q in qs:
        t0 = time.time()
        d_emb = l1_to_all(E, q)
        order = np.argsort(d_emb)
        t_emb += time.time() - t0
        t0 = time.time()
        d_ex = exact_one_to_all(P[q], L[q], P, L)
        d_ex[q] = np.inf
        ex10 = set(np.argsort(d_ex)[:10].tolist())
        t_ex += time.time() - t0
        hr10.append(len(ex10 & set(order[:10].tolist())) / 10)
        r10_50.append(len(ex10 & set(order[:50].tolist())) / 10)
    print(f"\n{len(qs)} random queries not in the training slice, database = all {n} trajectories")
    print(f"HR@10   (embedding top-10 vs exact top-10): {np.mean(hr10):.3f}")
    print(f"R10@50  (exact top-10 inside embedding top-50): {np.mean(r10_50):.3f}")
    print(f"time per query: embedding {1000 * t_emb / len(qs):.2f} ms, exact Frechet {1000 * t_ex / len(qs):.1f} ms "
          f"(exact uses all CPU cores; embeddings are already computed)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["embed", "query", "eval"])
    ap.add_argument("--dataset", default="beijing", choices=["beijing"])
    ap.add_argument("--measure", default="frechet")
    ap.add_argument("--idx", type=int, default=0, help="query trajectory index (query mode)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--rerank", type=int, default=50, help="candidates re-ranked with exact Frechet")
    ap.add_argument("--plot", default="", help="save a map of the query and its neighbours to this png")
    ap.add_argument("--nq", type=int, default=200, help="number of queries (eval mode)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    Config.update({"dataset": args.dataset, "trajsimi_measure_fn_name": args.measure})
    trajs, merc_range = load_all(Config.dataset_prefix)
    if args.mode == "embed":
        mode_embed(trajs, merc_range)
        return
    E = get_embeddings(Config.dataset_prefix, len(trajs))
    if args.mode == "query" and not (0 <= args.idx < len(trajs)):
        sys.exit(f"--idx must be in 0..{len(trajs) - 1}")
    P, L = pad_all(trajs)
    (mode_query if args.mode == "query" else mode_eval)(args, trajs, E, P, L)


if __name__ == "__main__":
    main()
