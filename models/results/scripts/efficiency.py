"""
Part 2: computational efficiency. One model and one device per process:

    python efficiency.py --model TSMini --device cpu      # also TrajCL / ConvTraj, cpu / cuda
    python efficiency.py --baseline                       # exact Frechet brute force (CPU, numba)
Writes parts/efficiency_<model>_<device>.csv or parts/efficiency_baseline.csv.

Response time per query = embed the query (the model's own preprocessing + forward pass, batch of one)
+ L1/L2 distance to every database embedding + top-10 + copying the 10 ids back to the CPU. The database
embeddings are loaded onto the device beforehand (not timed). 20 warm-up queries first, then the same
1,000 seeded test-split queries as robustness.py (full, unchanged trajectories), timed one by one with
time.perf_counter. Database sizes: the first 10,000 and all 49,934 stored embeddings, plus 100,000 and
1,000,000 built by repeating the stored embeddings (synthetic: search time depends only on the count).
"""
import argparse
import csv
import os
import platform
import time

import numpy as np
import torch

import common

SIZES = [(10000, False), (49934, False), (100000, True), (1000000, True)]
N_WARMUP = 20


def stats(ms):
    ms = np.asarray(ms)
    return {'mean_ms': float(ms.mean()), 'std_ms': float(ms.std(ddof=1)), 'p95_ms': float(np.percentile(ms, 95))}


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize()


def write(name, rows):
    os.makedirs(common.PARTS, exist_ok=True)
    fields = ['model', 'device', 'metric', 'db_size', 'synthetic', 'n', 'mean_ms', 'std_ms', 'p95_ms', 'value', 'note']
    with open(os.path.join(common.PARTS, name), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, '') for k in fields})


def env_note(device):
    s = f'torch {torch.__version__}, {torch.get_num_threads()} CPU threads'
    if device.type == 'cuda':
        s += f', {torch.cuda.get_device_name(0)}'
    return s


def run_model(name, device_name):
    import models_io
    device = torch.device(device_name)
    trajs = common.load_trajectories()
    qids = common.query_ids()
    m = models_io.load(name, device_name, trajs, common.merc_range())
    E = common.stored_embeddings(m.schema, m.model_key, len(trajs))
    note = env_note(device)
    if device.type == 'cpu':
        # Denormal floats make CPU inference up to 10x slower here (TSMini: 104 -> 11 ms per query) without
        # changing any result; flushing them to zero is standard for CPU inference. Checked: same embeddings.
        sample = [trajs[i] for i in qids[:50]]
        before = models_io.to_numpy(m.embed(sample))
        torch.set_flush_denormal(True)
        diff = float(np.abs(models_io.to_numpy(m.embed(sample)) - before).max())
        note += f', flush_denormal on (max embedding change {diff:.1e})'
    rows = [{'model': name, 'device': device_name, 'metric': 'parameters', 'value': m.n_params, 'note': m.n_params_note},
            {'model': name, 'device': device_name, 'metric': 'embedding_dim', 'value': m.dim,
             'note': f'float32, {m.dim * 4} bytes per trajectory; distance L{m.p}'}]

    # warm-up rng: 20 other test-split trajectories (seed 2000), not part of the timed set
    rng = np.random.default_rng(common.SEED + 1)
    pool = np.setdiff1d(np.arange(common.TEST_LO, common.TEST_HI + 1), qids)
    warm = rng.choice(pool, N_WARMUP, replace=False)

    for size, synthetic in SIZES:
        base = np.tile(E, (int(np.ceil(size / len(E))), 1))[:size] if synthetic else E[:size]
        Ed = torch.from_numpy(np.ascontiguousarray(base)).to(device)
        if m.p == 2:
            Ed_sq = (Ed * Ed).sum(1)

        def one(traj):
            t0 = time.perf_counter()
            q = m.embed([traj], bs=1)                       # (1, dim) on device
            sync(device)
            t1 = time.perf_counter()
            d = torch.cdist(q, Ed, p=m.p)[0] if m.p == 1 else (Ed_sq - 2 * (Ed @ q[0]) + (q[0] * q[0]).sum())
            ids = torch.topk(d, common.K, largest=False).indices.cpu().tolist()   # .cpu() waits for the GPU
            t2 = time.perf_counter()
            return (t2 - t0) * 1000, (t1 - t0) * 1000, (t2 - t1) * 1000, ids

        for i in warm:
            one(trajs[i])
        tot, emb, srch = [], [], []
        for i in qids:
            a, b, c, _ = one(trajs[i])
            tot.append(a), emb.append(b), srch.append(c)
        for metric, ms in (('response_time', tot), ('embed_time', emb), ('search_time', srch)):
            rows.append({'model': name, 'device': device_name, 'metric': metric, 'db_size': size,
                         'synthetic': synthetic, 'n': len(qids), **stats(ms), 'note': note})
        print(f'{name} {device_name} db {size:>9,}{" (synthetic)" if synthetic else ""}: '
              f'{np.mean(tot):.2f} ms (embed {np.mean(emb):.2f}, search {np.mean(srch):.2f}), '
              f'P95 {np.percentile(tot, 95):.2f}', flush=True)
        del Ed
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # time to embed all 49,934 trajectories (batches of 256, preprocessing included); one warm-up batch first
    m.embed(trajs[:256])
    sync(device)
    t0 = time.perf_counter()
    m.embed(trajs, bs=256)
    sync(device)
    secs = time.perf_counter() - t0
    rows.append({'model': name, 'device': device_name, 'metric': 'embed_all_s', 'db_size': len(trajs), 'n': 1,
                 'value': secs, 'note': note + ', batch 256'})
    print(f'{name} {device_name}: embedding all {len(trajs)} took {secs:.1f} s', flush=True)
    write(f'efficiency_{name}_{device_name.split(":")[0]}.csv', rows)


def run_baseline():
    """Exact discrete Frechet (TSMini/prepare_data.py, numba, parallel over the database) from 50 queries
    to the first 10,000 trajectories, one query at a time. The first query is run once untimed (JIT compile)."""
    import models_io                                        # for _enter only
    trajs = common.load_trajectories()
    qids = common.query_ids()[:50]
    models_io._enter('TSMini')
    import search                                           # TSMini/search.py: pad_all, exact_one_to_all
    from numba import get_num_threads
    P, L = search.pad_all(trajs[:10000])
    q0 = trajs[qids[0]]
    search.exact_one_to_all(q0, len(q0), P, L)
    ms = []
    for i in qids:
        q = trajs[i]
        t0 = time.perf_counter()
        d = search.exact_one_to_all(q, len(q), P, L)
        top = np.argsort(d)[:common.K]
        ms.append((time.perf_counter() - t0) * 1000)
    rows = [{'model': 'Exact Frechet', 'device': 'cpu', 'metric': 'response_time', 'db_size': 10000,
             'synthetic': False, 'n': len(qids), **stats(ms),
             'note': f'numba {get_num_threads()} threads, brute force over 10,000, {platform.processor()}'}]
    print(f'exact Frechet vs 10,000: mean {np.mean(ms):.0f} ms, P95 {np.percentile(ms, 95):.0f} ms')
    write('efficiency_baseline.csv', rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=common.MODEL_NAMES)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--baseline', action='store_true')
    args = ap.parse_args()
    if args.baseline:
        run_baseline()
    else:
        run_model(args.model, args.device)


if __name__ == '__main__':
    main()
