"""
Load one of the three Frechet-trained models from the database and embed arbitrary trajectories with
that model's own preprocessing. Only one model per process: TSMini and TrajCL both have a top-level
config.py and utils/ package, so the model's folder is put first on sys.path.

    m = load('TSMini', 'cpu', trajs)      # trajs: all 49,934 trajectories (ConvTraj needs them for its grid)
    E = m.embed([traj, ...])              # (n, dim) float32
    m.p                                   # 1 = L1 (TSMini, TrajCL), 2 = L2 (ConvTraj)

Reused code (unchanged):
  TSMini   search.py load_model / embed: utils.traj.preprocess_traj (7 features per point) + padding_traj
  TrajCL   embed.py embed_dataset: utils.traj.merc2cell2 + generate_spatial_features, node2vec cell embeddings,
           encoder_q.interpret + TrajSimiRegression head
  ConvTraj train.py / tools.grid / tools.pre_rep: lon/lat sequence (x100, relative to the dataset minimum)
           + 0.002-degree binary image, mynn.shortcut.ShortCutCNN.inference
"""
import io
import json
import math
import os
import sys

import numpy as np
import torch

from common import MODELS, DATASET, connect

R_EARTH = 6378137.0


class Model:
    name = ''
    p = 1
    schema = ''
    model_key = ''          # embedding-table key of the Frechet model
    n_params = 0
    n_params_note = ''
    dim = 0

    def __init__(self):
        self.clipped_points = 0   # points moved onto the model's valid area (see notes)
        self.total_points = 0

    def embed(self, trajs, bs=256):
        raise NotImplementedError


def _enter(folder):
    path = os.path.join(MODELS, folder)
    sys.path.insert(0, path)
    os.chdir(path)


def _count(model):
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------- TSMini
class TSMiniModel(Model):
    name, p, schema = 'TSMini', 1, 'tsmini'

    def __init__(self, device, merc_range, trajs):
        super().__init__()
        _enter('TSMini')
        from config import Config
        Config.update({'dataset': 'beijing', 'trajsimi_measure_fn_name': 'frechet'})
        Config.device = torch.device(device)
        import search                                          # TSMini/search.py
        from utils.cellspace import create_cellspace
        from utils.traj import preprocess_traj, padding_traj
        self.Config, self.preprocess_traj, self.padding_traj = Config, preprocess_traj, padding_traj
        self.model_key = search.checkpoint_name()             # beijing_20200_trajsimi_TSMini_frechet_best.pt
        self.model = search.load_model()
        self.space = create_cellspace(*merc_range, Config.cell_size, Config.cell_size, Config.cellspace_buffer)
        self.device = Config.device
        self.n_params = _count(self.model)
        self.n_params_note = 'TSMini encoder'
        self.dim = 128
        # TSMini's convolutions see the padding (last point repeated up to the longest trajectory in the batch),
        # and the attention mask is built from the longest real length in the batch, so padding can only come from
        # a longer batch member. Embedded alone, a trajectory gets no padding, an input the model never saw in
        # training (HR@10 on the test split drops from 0.811 to 0.660). So every batch gets the dataset's longest
        # trajectory appended and its output dropped: every trajectory is padded to the same length, and the
        # embeddings match the stored ones (HR@10 0.809, mean |diff| 0.0015).
        longest = np.argsort([len(t) for t in trajs])[-50:]          # duplicate removal can change the order
        cand = {int(i): self.preprocess_traj(trajs[i].tolist(), self.space, 0) for i in longest}
        self.ref_idx = max(cand, key=lambda i: (len(cand[i]), -i))
        self.ref_feat = cand[self.ref_idx]

    def embed(self, trajs, bs=256):
        outs = []
        with torch.no_grad():
            for s in range(0, len(trajs), bs):
                batch = [self.preprocess_traj(np.asarray(t).tolist(), self.space, 0) for t in trajs[s:s + bs]]
                x, l = self.padding_traj(batch + [self.ref_feat])
                x = torch.tensor(x, dtype=torch.float, device=self.device)
                l = torch.tensor(l, dtype=torch.long, device=self.device)
                outs.append(self.model(x, l)[:-1])
        return torch.cat(outs)


# ----------------------------------------------------------------------------- TrajCL
class TrajCLModel(Model):
    name, p, schema = 'TrajCL', 1, 'trajcl'

    def __init__(self, device):
        super().__init__()
        _enter('TrajCL')
        from config import Config
        Config.update({'dataset': 'beijing', 'trajsimi_measure_fn_name': 'frechet'})
        Config.device = torch.device(device)
        import embed as trajcl_embed                          # TrajCL/embed.py
        from model.trajcl import TrajCL
        from task.trajsimi import TrajSimiRegression
        from utils import db
        from utils.traj import merc2cell2, generate_spatial_features
        from torch.nn.utils.rnn import pad_sequence
        self.Config, self.merc2cell2, self.gsf, self.pad_sequence = Config, merc2cell2, generate_spatial_features, pad_sequence
        ckpt = trajcl_embed.checkpoint_key()
        self.model_key = os.path.basename(ckpt)              # beijing_20200_trajsimi_TrajCL_frechet_best.pt
        state = db.load_torch(ckpt, map_location=Config.device)
        self.encoder = TrajCL()
        self.encoder.clmodel.encoder_q.load_state_dict(state['encoder_q'])
        self.encoder.to(Config.device).eval()
        self.head = TrajSimiRegression(Config.seq_embedding_dim)
        self.head.load_state_dict(state['trajsimi'])
        self.head.to(Config.device).eval()
        self.cs = db.load_pickle(Config.dataset_cell_file)
        self.cellembs = db.load_cell_embs(Config.dataset_embs_file).to(Config.device)
        self.device = Config.device
        n_enc = _count(self.encoder.clmodel.encoder_q)
        n_head = _count(self.head)
        self.n_params = n_enc + n_head
        self.n_cell_table = int(self.cellembs.numel())
        self.n_params_note = (f'encoder_q {n_enc:,} + head {n_head:,}; plus a frozen node2vec cell table of '
                              f'{self.n_cell_table:,} values ({tuple(self.cellembs.shape)})')
        self.dim = Config.seq_embedding_dim
        eps = 1e-6
        self.lo = np.array([self.cs.x_min + eps, self.cs.y_min + eps])
        self.hi = np.array([self.cs.x_max - eps, self.cs.y_max - eps])

    def embed(self, trajs, bs=256):
        outs = []
        with torch.no_grad():
            for s in range(0, len(trajs), bs):
                batch = []
                for t in trajs[s:s + bs]:
                    t = np.asarray(t, dtype=np.float64)
                    c = np.clip(t, self.lo, self.hi)          # the cell space asserts every point is inside it
                    self.clipped_points += int((c != t).any(axis=1).sum())
                    self.total_points += len(t)
                    batch.append(c.tolist())
                cells, pts = zip(*[self.merc2cell2(t, self.cs) for t in batch])
                emb_p = self.pad_sequence([torch.tensor(self.gsf(t, self.cs)) for t in pts], batch_first=False).to(self.device)
                emb_c = self.pad_sequence([self.cellembs[list(t)] for t in cells], batch_first=False).to(self.device)
                lens = torch.tensor(list(map(len, cells)), dtype=torch.long, device=self.device)
                outs.append(self.head(self.encoder.interpret(emb_c, emb_p, lens)))
        return torch.cat(outs)


# ----------------------------------------------------------------------------- ConvTraj
def merc_to_lonlat(xy):
    """As ConvTraj/prepare.py: ConvTraj works in degrees."""
    xy = np.asarray(xy, dtype=np.float64)
    lon = np.degrees(xy[:, 0] / R_EARTH)
    lat = np.degrees(2 * np.arctan(np.exp(xy[:, 1] / R_EARTH)) - math.pi / 2)
    return np.stack([lon, lat], axis=1)


class ConvTrajModel(Model):
    name, p, schema = 'ConvTraj', 2, 'convtraj'
    MODEL_PATH = 'exp/beijing_20200/model/beijing_20200_frechet'
    CONFIG_PATH = 'exp/beijing_20200/train_config/beijing_20200_frechet.json'

    def __init__(self, device, trajs):
        super().__init__()
        _enter('ConvTraj')
        from mynn.shortcut import ShortCutCNN
        from tools import grid
        self.grid_size = grid.GRID_SIZE
        with connect() as conn, conn.cursor() as cur:
            cur.execute('SELECT content FROM convtraj.file WHERE path = %s', (self.CONFIG_PATH,))
            cfg = json.loads(bytes(cur.fetchone()[0]).decode())
            cur.execute('SELECT content FROM convtraj.file WHERE path = %s', (self.MODEL_PATH,))
            blob = bytes(cur.fetchone()[0])
        # train.py builds the grid and the sequence offset from every trajectory (grid.split_traj_into_equal_grid),
        # and the network's size from the longest one; recompute both from the same 49,934 trajectories.
        ll = [merc_to_lonlat(t) for t in trajs]
        self.lon_min = min(a[:, 0].min() for a in ll)
        self.lat_min = min(a[:, 1].min() for a in ll)
        lon_max = max(a[:, 0].max() for a in ll)
        lat_max = max(a[:, 1].max() for a in ll)
        self.lon_size = int((lon_max - self.lon_min) / self.grid_size) + 1
        self.lat_size = int((lat_max - self.lat_min) / self.grid_size) + 1
        assert (self.lon_size, self.lat_size) == (cfg['lon_input_size'], cfg['lat_input_size']), \
            f'grid {self.lon_size}x{self.lat_size} differs from training {cfg["lon_input_size"]}x{cfg["lat_input_size"]}'
        self.max_len = max(len(t) for t in trajs)
        self.device = torch.device(device)
        self.model = ShortCutCNN(cfg['lon_input_size'], cfg['lat_input_size'], cfg['target_size'], cfg['batch_size'],
                                 cfg['sampling_num'], self.max_len, cfg['channel'], self.device, cfg['head_num'])
        self.model.load_state_dict(torch.load(io.BytesIO(blob), map_location=self.device))
        self.model.to(self.device).eval()
        self.model_key = 'beijing_20200_frechet'
        self.n_params = _count(self.model)
        self.n_params_note = f'ShortCutCNN, grid {self.lon_size}x{self.lat_size}, max length {self.max_len}'
        self.dim = cfg['target_size']

    def _inputs(self, trajs):
        B = len(trajs)
        seq = np.zeros((B, self.max_len, 2), dtype=np.float32)          # pad value 0.0, as pad_traj_list
        img = np.zeros((B, self.lon_size, self.lat_size), dtype=np.float32)
        for b, t in enumerate(trajs):
            ll = merc_to_lonlat(t)
            assert len(ll) <= self.max_len
            seq[b, :len(ll), 0] = (ll[:, 0] - self.lon_min) * 100
            seq[b, :len(ll), 1] = (ll[:, 1] - self.lat_min) * 100
            gx = ((ll[:, 0] - self.lon_min) / self.grid_size).astype(np.int64)   # int() truncation, as _equal_grid
            gy = ((ll[:, 1] - self.lat_min) / self.grid_size).astype(np.int64)
            cx, cy = np.clip(gx, 0, self.lon_size - 1), np.clip(gy, 0, self.lat_size - 1)
            self.clipped_points += int(((cx != gx) | (cy != gy)).sum())
            self.total_points += len(ll)
            img[b, cx, cy] = 1.0
        return seq, img

    def embed(self, trajs, bs=256):
        outs = []
        with torch.no_grad():
            for s in range(0, len(trajs), bs):
                seq, img = self._inputs(trajs[s:s + bs])
                seq = torch.from_numpy(seq).to(self.device)
                img = torch.from_numpy(img).to(self.device)
                outs.append(self.model.inference(seq[:, :, :1], seq[:, :, 1:], img))
        return torch.cat(outs)


def load(name, device, trajs, merc_range):
    if name == 'TSMini':
        return TSMiniModel(device, merc_range, trajs)
    if name == 'TrajCL':
        return TrajCLModel(device)
    if name == 'ConvTraj':
        return ConvTrajModel(device, trajs)
    raise ValueError(name)


def to_numpy(t):
    return t.detach().cpu().numpy().astype(np.float32)
