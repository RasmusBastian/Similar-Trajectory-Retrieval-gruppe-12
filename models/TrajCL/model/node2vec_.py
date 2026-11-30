import sys
sys.path.append('..')
import time
import logging
import copy
import torch
from torch.utils.data import DataLoader
from torch_geometric.nn import Node2Vec

from config import Config
from utils import db

# pyg.node2vec's example: https://github.com/pyg-team/pytorch_geometric/blob/master/examples/node2vec.py

def train_node2vec(edge_index, start_cells = None):
    # edge_index: tensor [2, n]
    # start_cells: cell ids to start walks from; None means every cell
    logging.info("[node2vec] start.")

    model = Node2Vec(edge_index, embedding_dim=Config.cell_embedding_dim, 
                    walk_length=50, context_size=10, walks_per_node=10,
                    num_negative_samples=10, p=1, q=1, sparse=True).to(Config.device)
    if start_cells is None:
        loader = model.loader(batch_size=32, shuffle=True, num_workers=4)
    else:
        loader = DataLoader(start_cells, batch_size=32, shuffle=True, num_workers=4, collate_fn=model.sample)
    optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=0.001)
    checkpoint_file = Config.checkpoint_dir + '/' + Config.dataset_prefix + '_node2vec_cell' + str(int(Config.cell_size)) + '_best.pt'
    embs_file = Config.dataset_embs_file


    def train():
        model.train()
        total_loss = 0
        for pos_rw, neg_rw in loader:
            optimizer.zero_grad()
            loss = model.loss(pos_rw.to(Config.device), neg_rw.to(Config.device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        return total_loss / len(loader)


    @torch.no_grad()
    def save_checkpoint():
        db.save_torch(checkpoint_file, {'model_state_dict': model.state_dict()})
        return
    

    @torch.no_grad()
    def save_embeddings():
        embs = model().detach().cpu()  # saved on the CPU so it also loads on machines without a GPU
        db.save_pickle(embs_file, embs)
        logging.info('[save embedding] done.')
        return


    epoch_total = 20
    epoch_train_loss_best = 10000000.0
    epoch_best = 0
    epoch_patience = 10
    epoch_worse_count = 0
    best_state = None

    time_training = time.time()
    for epoch in range(epoch_total):
        time_ep = time.time()
        loss = train()
        logging.info("[node2vec] i_ep={}, loss={:.4f} @={}".format(epoch, loss, time.time()-time_ep))
        
        if loss < epoch_train_loss_best:
            epoch_best = epoch
            epoch_train_loss_best = loss
            epoch_worse_count = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            epoch_worse_count += 1
            if epoch_worse_count >= epoch_patience:
                break

    model.load_state_dict(best_state)
    save_checkpoint()   # the best epoch's model (~170 MB), stored once instead of after every better epoch
    save_embeddings()
    logging.info("[node2vec] @={:.0f}, best_ep={}".format(time.time() - time_training, epoch_best))
    return
