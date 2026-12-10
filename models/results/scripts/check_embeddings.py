"""
Check that models_io.py embeds exactly like the code that wrote <schema>.embedding: re-embed the 2,000
test-split trajectories with the stored Frechet model and compare with the stored embeddings.

    python check_embeddings.py --model TSMini [--device cpu]
Appends one row per model to parts/embedding_check.csv.
"""
import argparse
import csv
import os

import numpy as np

import common
import models_io


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, choices=common.MODEL_NAMES)
    ap.add_argument('--device', default='cpu')
    args = ap.parse_args()

    trajs = common.load_trajectories()
    m = models_io.load(args.model, args.device, trajs, common.merc_range())
    ids = list(range(common.TEST_LO, common.TEST_HI + 1))
    mine = models_io.to_numpy(m.embed([trajs[i] for i in ids]))
    stored = common.stored_embeddings(m.schema, m.model_key, len(trajs))[ids]

    diff = np.abs(mine - stored)
    rel = diff.max() / np.abs(stored).max()
    # does the nearest neighbour (within the test split) stay the same?
    def nn(E):
        D = np.abs(E[:, None, :] - E[None, :, :]).sum(-1) if m.p == 1 else \
            np.sqrt(((E[:, None, :] - E[None, :, :]) ** 2).sum(-1))
        np.fill_diagonal(D, np.inf)
        return D.argmin(1)
    same_nn = float((nn(mine[:500]) == nn(stored[:500])).mean())
    row = {'model': args.model, 'device': args.device, 'model_key': m.model_key, 'n': len(ids),
           'max_abs_diff': float(diff.max()), 'mean_abs_diff': float(diff.mean()), 'max_rel_diff': float(rel),
           'same_nn_first500': same_nn}
    print(row)
    os.makedirs(common.PARTS, exist_ok=True)
    path = os.path.join(common.PARTS, 'embedding_check.csv')
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


if __name__ == '__main__':
    main()
