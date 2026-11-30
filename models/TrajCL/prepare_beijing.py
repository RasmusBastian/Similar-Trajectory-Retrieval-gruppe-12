#!/usr/bin/env python3
"""
Prepare TrajCL's Beijing inputs from the shared dataset in the project database, so TrajCL and
TSMini use the same trajectories, splits and ground truth. train_pipeline.py runs it as the
prepare and node2vec steps:

    python prepare_beijing.py              # robustness test sets
    python prepare_beijing.py --node2vec   # also the cell space and node2vec cell embeddings (hours on CPU)

Reads   data.dataset, data.trajectory              beijing_20200 (imported by ../TSMini/import_to_db.py)
Writes  trajcl.test_trajectory                     test sets for train.py's test()
        trajcl.file data/beijing_20200_cell100_*   cell space and cell embeddings (--node2vec)
        trajcl.file exp/snapshots/beijing_20200_node2vec_cell100_best.pt   node2vec model (--node2vec)
The Frechet ground truth stays in data.ground_truth and is read from there by train_trajsimi.py.
"""
import argparse
import logging

from config import Config
from utils import db
from utils.preprocessing import generate_newsimi_test_dataset, init_cellspace
from utils.tool_funcs import lonlat2meters


def load_trajectories():
    """All trajectories, after checking that they fit TrajCL's area and length limits."""
    n, (x_min, x_max, y_min, y_max) = db.dataset_info(Config.dataset_prefix)
    merc_seq = db.trajectories(Config.dataset_prefix).merc_seq.tolist()

    # Config's area is what the cell space is built from, and it must cover every point
    low = lonlat2meters(Config.min_lon, Config.min_lat)
    high = lonlat2meters(Config.max_lon, Config.max_lat)
    buffer = Config.cellspace_buffer
    assert low[0] - buffer <= x_min and x_max <= high[0] + buffer, 'x outside the area in config.py'
    assert low[1] - buffer <= y_min and y_max <= high[1] + buffer, 'y outside the area in config.py'

    too_long = sum(len(t) > Config.max_traj_len for t in merc_seq)
    assert too_long == 0, '{} trajectories exceed max_traj_len'.format(too_long)
    assert n >= int(10000 / 0.3) + 1, 'fine-tuning reads 10000 trajectories from int(0.7*n)'
    return merc_seq


def main(dataset='beijing'):
    ap = argparse.ArgumentParser()
    ap.add_argument('--node2vec', action='store_true', help='train the cell embeddings (hours on CPU)')
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')
    Config.update({'dataset': dataset})

    merc_seq = load_trajectories()
    logging.info('read %d trajectories of %s from the database', len(merc_seq), Config.dataset_prefix)

    generate_newsimi_test_dataset()

    if args.node2vec:
        init_cellspace(merc_seq)
    logging.info('done')


if __name__ == '__main__':
    main()
