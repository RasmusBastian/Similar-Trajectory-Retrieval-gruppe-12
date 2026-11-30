# TrajCL preprocessing: cell space + node2vec cell embeddings, robustness test sets, and the EDwP/
# traj_dist ground-truth helpers used by smoke_test.py. Inputs and outputs live in the database (utils/db.py).
import sys
sys.path.append('..')
import os
import math
import time
import random
import logging
import torch
import numpy as np
try:
    import traj_dist.distance as tdist
except ImportError: # optional, see requirements.txt
    tdist = None
import multiprocessing as mp
from functools import partial

from config import Config
from utils import db, tool_funcs
from utils.cellspace import CellSpace
from utils.tool_funcs import lonlat2meters
from model.node2vec_ import train_node2vec
from utils.edwp import edwp


def visited_cells(cs, merc_seqs):
    return sorted({cs.get_cellid_by_point(*p) for traj in merc_seqs for p in traj})


def init_cellspace(merc_seqs = None):
    # merc_seqs: if given, Node2Vec walks start only from the cells these trajectories visit
    # 1. create cellspase
    # 2. initialize cell embeddings (create graph, train, and save to trajcl.file)

    x_min, y_min = lonlat2meters(Config.min_lon, Config.min_lat)
    x_max, y_max = lonlat2meters(Config.max_lon, Config.max_lat)
    x_min -= Config.cellspace_buffer
    y_min -= Config.cellspace_buffer
    x_max += Config.cellspace_buffer
    y_max += Config.cellspace_buffer

    cell_size = int(Config.cell_size)
    cs = CellSpace(cell_size, cell_size, x_min, y_min, x_max, y_max)
    db.save_pickle(Config.dataset_cell_file, cs)

    _, edge_index = cs.all_neighbour_cell_pairs_permutated_optmized()
    edge_index = torch.tensor(edge_index, dtype = torch.long, device = Config.device).T
    start_cells = None if merc_seqs is None else visited_cells(cs, merc_seqs)
    if start_cells is not None:
        logging.info('[node2vec] walks start from %d of %d cells', len(start_cells), cs.x_size * cs.y_size)
    train_node2vec(edge_index, start_cells)
    return


def generate_newsimi_test_dataset():
    # robustness test sets for train.py's test(), saved in trajcl.test_trajectory
    l, _ = db.dataset_info(Config.dataset_prefix)
    n_query = 1000
    n_db = 100000
    test_trajs = db.trajectories(Config.dataset_prefix, int(l*0.8), int(l*0.8)+n_db) # using test part only
    logging.info("Test trajs loaded.")

    # for varying db size
    def _raw_dataset():
        query_lst = [] # [N, len, 2]
        db_lst = []
        i = 0
        for _, v in test_trajs.merc_seq.items():
            if i < n_query:
                query_lst.append(np.array(v)[::2].tolist())
            db_lst.append(np.array(v)[1::2].tolist())
            i += 1

        db.save_test_set(Config.dataset_prefix, 'raw', 0.0, query_lst, db_lst)
        logging.info("_raw_dataset done.")
        return

    # for varying downsampling rate
    def _downsample_dataset(rate):
        unrate = 1-rate # preserved rate 
        query_lst = [] # [N, len, 2]
        db_lst = []
        i = 0
        for _, v in test_trajs.merc_seq.items():
            if i < n_query:
                _q = np.array(v)[::2]
                _q_len = _q.shape[0]
                _idx = np.sort(np.random.choice(_q_len, math.ceil(_q_len*unrate), replace = False))
                query_lst.append(  _q[_idx].tolist()  )
            _db = np.array(v)[1::2]
            _db_len = _db.shape[0]
            _idx = np.sort(np.random.choice(_db_len, math.ceil(_db_len*unrate), replace = False))
            db_lst.append(  _db[_idx].tolist()  )
            i += 1

        db.save_test_set(Config.dataset_prefix, 'downsampling', rate, query_lst, db_lst)
        logging.info("_downsample_dataset done. rate={}".format(rate))
        return

    # for varying distort rate
    def _distort_dataset(rate):
        query_lst = [] # [N, len, 2]
        db_lst = []
        i = 0
        for _, v in test_trajs.merc_seq.items():
            if i < n_query:
                _q = np.array(v)[::2]
                for _row in range(_q.shape[0]):
                    if random.random() < rate:
                        _q[_row] = _q[_row] + [tool_funcs.truncated_rand(), tool_funcs.truncated_rand()]
                query_lst.append(  _q.tolist()  )
            
            _db = np.array(v)[1::2]
            for _row in range(_db.shape[0]):
                if random.random() < rate:
                    _db[_row] = _db[_row] + [tool_funcs.truncated_rand(), tool_funcs.truncated_rand()]
            db_lst.append(  _db.tolist()  )
            i += 1

        db.save_test_set(Config.dataset_prefix, 'distort', rate, query_lst, db_lst)
        logging.info("_distort_dataset done. rate={}".format(rate))
        return
    

    _raw_dataset()

    for rate in [0.1, 0.2, 0.3, 0.4, 0.5]:
        _downsample_dataset(rate)

    for rate in [0.1, 0.2, 0.3, 0.4, 0.5]:
        _distort_dataset(rate)

    return


# ===ground-truth helpers (EDwP etc.), used by smoke_test.py; real ground truth is in data.ground_truth===
def _get_simi_fn(fn_name):
    if fn_name == 'edwp':
        return edwp
    if tdist is None:
        raise ImportError("measure '{}' needs traj_dist, which is not installed".format(fn_name))
    fn =  {'lcss': tdist.lcss, 'edr': tdist.edr, 'frechet': tdist.frechet,
            'discret_frechet': tdist.discret_frechet,
            'hausdorff': tdist.hausdorff, 'edwp': edwp}.get(fn_name, None)
    if fn_name == 'lcss' or fn_name == 'edr':
        fn = partial(fn, eps = Config.test_exp1_lcss_edr_epsilon)
    return fn


def _simi_matrix(fn, df):
    _time = time.time()

    l = df.shape[0]
    batch_size = 50
    assert l % batch_size == 0

    # parallel init
    tasks = []
    for i in range(math.ceil(l / batch_size)):
        if i < math.ceil(l / batch_size) - 1:
            tasks.append( (fn, df, list(range(batch_size * i, batch_size * (i+1)))) )
        else:
            tasks.append( (fn, df, list(range(batch_size * i, l))) )
    
    num_cores = max(1, int(mp.cpu_count()) - 6)
    logging.info("pool.size={}".format(num_cores))
    pool = mp.Pool(num_cores)
    lst_simi = pool.starmap(_simi_comp_operator, tasks)
    pool.close()

    # extend lst_simi to matrix simi and pad 0s
    lst_simi = sum(lst_simi, [])
    for i, row_simi in enumerate(lst_simi):
        lst_simi[i] = [0]*(i+1) + row_simi
    assert sum(map(len, lst_simi)) == l ** 2
    logging.info('simi_matrix computation done., @={}, #={}'.format(time.time() - _time, len(lst_simi)))

    return lst_simi


# async operator
def _simi_comp_operator(fn, df_trajs, sub_idx):
    simi = []
    l = df_trajs.shape[0]
    for _i in sub_idx:
        t_i = np.array(df_trajs.iloc[_i].merc_seq) 
        simi_row = []
        for _j in range(_i + 1, l):
            t_j = np.array(df_trajs.iloc[_j].merc_seq) 
            simi_row.append( float(fn(t_i, t_j)) )
        simi.append(simi_row)
    logging.debug('simi_comp_operator ends. sub_idx=[{}:{}], pid={}' \
                    .format(sub_idx[0], sub_idx[-1], os.getpid()))
    return simi

