# Datasets for pre-training and fine-tuning, read from the project database (see utils/db.py).
import time
import logging
import pandas as pd
from torch.utils.data import Dataset

from utils import db


# 1) read trajectories, 2) split into 3 partitions
def read_traj_dataset(prefix):
    """Pre-training data: at most the first 70% of trajectories (never the eval/test slices), capped at 200,000."""
    logging.info('[Load traj dataset] START.')
    _time = time.time()
    n, _ = db.dataset_info(prefix)
    train_data = db.trajectories(prefix, 0, min(200000, int(n * 0.7)))
    empty = pd.DataFrame({'merc_seq': []})
    logging.info('[Load traj dataset] END. @=%.0f, #=%d (train=%d)', time.time() - _time, n, len(train_data))
    return TrajDataset(train_data), TrajDataset(empty), TrajDataset(empty)


class TrajDataset(Dataset):
    def __init__(self, data):
        # data: DataFrame
        self.data = data

    def __getitem__(self, index):
        return self.data.iloc[index].merc_seq

    def __len__(self):
        return self.data.shape[0]


# Load traj dataset for trajsimi learning
def read_trajsimi_traj_dataset(prefix):
    """Fine-tuning data: the 10,000 trajectories from int(0.7 * n), split 7000/1000/2000 (same slice as TSMini)."""
    logging.info('[Load trajsimi traj dataset] START.')
    n, _ = db.dataset_info(prefix)
    offset_idx = int(n * 0.7)
    df_trajs = db.trajectories(prefix, offset_idx, offset_idx + 10000)
    assert df_trajs.shape[0] == 10000
    trains, evals, tests = df_trajs.iloc[:7000], df_trajs.iloc[7000:8000], df_trajs.iloc[8000:]
    logging.info("trajsimi traj dataset sizes. traj: #total=10000 (trains/evals/tests={}/{}/{})" \
                .format(trains.shape[0], evals.shape[0], tests.shape[0]))
    return trains, evals, tests


# Load simi dataset for trajsimi learning
def read_trajsimi_simi_dataset(prefix, measure):
    logging.info('[Load trajsimi simi dataset] START.')
    _time = time.time()
    trains_simi, evals_simi, tests_simi, max_distance = db.ground_truth(prefix, measure)
    logging.info("[trajsimi simi dataset loaded] @={:.0f}, trains/evals/tests={}/{}/{}" \
                .format(time.time() - _time, len(trains_simi), len(evals_simi), len(tests_simi)))
    return trains_simi, evals_simi, tests_simi, max_distance
