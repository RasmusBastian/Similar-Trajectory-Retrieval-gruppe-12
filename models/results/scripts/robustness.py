"""
Part 1: robustness of one model. Run once per model (one model per process, see models_io.py):

    python robustness.py --model TSMini        # also TrajCL, ConvTraj
Writes parts/robustness_<model>.csv (one row per condition) and parts/robustness_ranks_<model>.csv (per query).

Setup (common.py):
  - 1,000 random queries from the test split (idx 42953-44952), seed 2000, the same for every model.
  - Each query is split into its even points (query half) and odd points (database half), the split of
    TrajCL's robustness sets. The database half replaces the original: the database is the stored embeddings
    of all 49,934 trajectories, with the 1,000 query rows replaced by embeddings of their database halves.
  - Conditions change only the query half: a) unchanged, b)/c) 20 %/40 % of the points removed at random
    (first and last kept), d)/e) every point moved 100/500 real metres (x 1.304 in Web Mercator) in its own
    random direction.
Metrics:
  - rank: 1 + number of database entries strictly closer to the query half than its own database half
    (49,934 candidates); Mean Rank = its mean over the 1,000 queries (1 = best).
  - HR@10: |model top-10 & true top-10| / 10, averaged. Model top-10 = nearest test-split trajectories
    (2,000, query rows replaced by database halves as above) to the query half; true top-10 = the 10 test-split
    trajectories with the smallest Frechet distance to the full query (data.ground_truth). The query's own idx
    is excluded from both lists, as in the repo's hitting_ratio.
"""
import argparse
import csv
import os
import time

import numpy as np
import torch

import common
import models_io


def dist(Q, E, p, chunk=100):
    """(len(Q), len(E)) L1 or L2 distances, float32 torch on CPU, in chunks to bound memory."""
    E = torch.as_tensor(E)
    out = [torch.cdist(torch.as_tensor(Q[s:s + chunk]), E, p=p) for s in range(0, len(Q), chunk)]
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=common.MODEL_NAMES)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()
    t_start = time.time()

    trajs = common.load_trajectories()
    n = len(trajs)
    qids = common.query_ids()
    test_ids, G = common.test_ground_truth()
    test_ids = np.asarray(test_ids)
    qrow = qids - common.TEST_LO                       # row of each query in the test split / ground truth

    # true top-10 of the full query within the test split, own idx excluded
    Gq = G[qrow].copy()
    Gq[np.arange(len(qids)), qrow] = np.inf
    true_top = np.argsort(Gq, axis=1, kind='stable')[:, :common.K]          # test-split rows

    m = models_io.load(args.model, args.device, trajs, common.merc_range())
    E = common.stored_embeddings(m.schema, m.model_key, n)
    halves, db_halves = common.query_halves(trajs, qids)

    Edb = models_io.to_numpy(m.embed(db_halves))
    E_mod = E.copy()
    E_mod[qids] = Edb
    E_test = E_mod[test_ids]

    rows, ranks_out = [], {}
    # reference only: the full, unsplit query against the unchanged stored embeddings (test split)
    Dref = dist(E[qids], E[test_ids], m.p)
    Dref[np.arange(len(qids)), qrow] = np.inf
    ref_top = np.argsort(Dref, axis=1, kind='stable')[:, :common.K]
    ref_hr = np.mean([len(np.intersect1d(a, b)) / common.K for a, b in zip(ref_top, true_top)])
    rows.append({'model': args.model, 'condition': 'ref_full_query', 'label': 'Reference: full query, stored embeddings',
                 'mean_rank': '', 'median_rank': '', 'hr10': ref_hr, 'n_queries': len(qids),
                 'mean_query_points': np.mean([len(trajs[i]) for i in qids]), 'clipped_points': 0})

    for cond, label in common.CONDITIONS + common.EXTRA_CONDITIONS:
        m.clipped_points = m.total_points = 0
        Q = models_io.to_numpy(m.embed(halves[cond]))
        clipped = m.clipped_points

        D = dist(Q, E_mod, m.p)
        own = D[np.arange(len(qids)), qids]
        rank = 1 + (D < own[:, None]).sum(axis=1)       # own entry is not < itself

        Dt = dist(Q, E_test, m.p)
        Dt[np.arange(len(qids)), qrow] = np.inf
        top = np.argsort(Dt, axis=1, kind='stable')[:, :common.K]
        hr = np.mean([len(np.intersect1d(a, b)) / common.K for a, b in zip(top, true_top)])

        rows.append({'model': args.model, 'condition': cond, 'label': label,
                     'mean_rank': float(rank.mean()), 'median_rank': float(np.median(rank)), 'hr10': float(hr),
                     'n_queries': len(qids), 'mean_query_points': float(np.mean([len(t) for t in halves[cond]])),
                     'clipped_points': clipped})
        ranks_out[cond] = rank
        print(f'{args.model} {cond}: Mean Rank {rank.mean():.2f}, HR@10 {hr:.4f}, clipped points {clipped}', flush=True)

    os.makedirs(common.PARTS, exist_ok=True)
    with open(os.path.join(common.PARTS, f'robustness_{args.model}.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(common.PARTS, f'robustness_ranks_{args.model}.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['query_idx'] + list(ranks_out))
        for i, q in enumerate(qids):
            w.writerow([int(q)] + [int(ranks_out[c][i]) for c in ranks_out])
    print(f'done in {time.time() - t_start:.0f}s')


if __name__ == '__main__':
    main()
