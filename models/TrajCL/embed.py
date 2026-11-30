#!/usr/bin/env python3
"""
Embed every trajectory of a dataset with a fine-tuned TrajCL model (after train_trajsimi.py),
so similarity search does not need the model any more: the L1 distance between two embeddings
approximates the measure the model was fine-tuned on.

    python embed.py --dataset beijing --trajsimi_measure_fn_name frechet

Reads   trajcl.file exp/snapshots/<prefix>_trajsimi_TrajCL_<measure>_best.pt   fine-tuned model
        trajcl.file data/<prefix>_cell100_cellspace.pkl, data/<prefix>_cell100_embdim*_embs.pkl
        data.trajectory                                                       all trajectories
Writes  trajcl.embedding   row idx = data.trajectory.idx, model = the checkpoint's file name
"""
import argparse
import os
import time
from types import SimpleNamespace

import numpy as np
import torch

from config import Config
from model.trajcl import TrajCL
from task.trajsimi import TrajSimi, TrajSimiRegression
from utils import db


def checkpoint_key():
    return '{}/{}_trajsimi_{}_{}_best{}.pt'.format(Config.checkpoint_dir, Config.dataset_prefix,
                                                   Config.trajsimi_encoder_name, Config.trajsimi_measure_fn_name,
                                                   Config.dumpfile_uniqueid)


def embed_dataset():
    """Embed all trajectories of Config.dataset_prefix and save them in trajcl.embedding. Returns the embeddings."""
    ckpt = checkpoint_key()
    state = db.load_torch(ckpt, map_location=Config.device)
    encoder = TrajCL()
    encoder.clmodel.encoder_q.load_state_dict(state['encoder_q'])
    encoder.to(Config.device).eval()
    head = TrajSimiRegression(Config.seq_embedding_dim)
    head.load_state_dict(state['trajsimi'])
    head.to(Config.device).eval()

    # the batch generator only needs the cell space and cell embeddings from its TrajSimi instance
    ctx = SimpleNamespace(cellspace=db.load_pickle(Config.dataset_cell_file),
                          cellembs=db.load_cell_embs(Config.dataset_embs_file).to(Config.device))
    trajs = db.trajectories(Config.dataset_prefix).merc_seq.values

    t0 = time.time()
    outs = []
    with torch.no_grad():
        for i, (cells, spatial, lens) in enumerate(TrajSimi.trajsimi_dataset_generator_single_batchi(ctx, trajs)):
            outs.append(head(encoder.interpret(cells, spatial, lens)).cpu())
            if i % 20 == 0:
                print('  embedded {}/{}'.format(min((i + 1) * Config.trajsimi_batch_size, len(trajs)), len(trajs)),
                      flush=True)
    emb = torch.cat(outs).numpy().astype(np.float32)

    db.save_embeddings(Config.dataset_prefix, os.path.basename(ckpt), emb)
    print('saved {} x {} embeddings to trajcl.embedding in {:.0f}s'.format(*emb.shape, time.time() - t0))
    return emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='beijing', choices=['beijing'])
    ap.add_argument('--trajsimi_measure_fn_name', default='frechet')
    ap.add_argument('--dumpfile_uniqueid', default='')
    args = ap.parse_args()
    Config.update(vars(args))
    embed_dataset()


if __name__ == '__main__':
    main()
