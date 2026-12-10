# Tests for TrajCL: unit tests (no database) and integration tests (against the project database).
# Run from models/TrajCL/:   python -m pytest
# The integration tests need the database running: docker compose up -d db
# (connection settings come from the PG* environment variables, default localhost:5433, see utils/db.py)
#
# The integration tests write their own small synthetic dataset (TEST_DATASET) and delete it again,
# so they work on an empty database (as in CI) and never touch the real beijing_20200 data.

import math
import pickle
import random

import numpy as np
import pytest
import torch
from scipy.spatial.distance import directed_hausdorff

from config import Config
from model.trajcl import TrajCL, TrajCLTrainer, collate_for_test
from task.trajsimi import TrajSimi, TrajSimiRegression
from utils import db
from utils.cellspace import CellSpace
from utils.data_loader import read_traj_dataset
from utils.traj import mask, merc2cell2, subset

TEST_DATASET = "test_trajcl"
X0, Y0 = 1.295e7, 4.845e6                                # a 10 km x 10 km area in central Beijing (Web Mercator)
CELLSPACE = CellSpace(100, 100, X0, Y0, X0 + 10000, Y0 + 10000)


# ---------- Helpers ----------

def random_walk(rng, n_points):
    """A random walk from the middle of the test area, 50-150 m per step."""
    x, y, heading = X0 + 5000, Y0 + 5000, rng.uniform(0, 2 * math.pi)
    traj = []
    for _ in range(n_points):
        heading += rng.gauss(0, 0.4)
        step = rng.uniform(50, 150)
        x, y = x + step * math.cos(heading), y + step * math.sin(heading)
        traj.append([x, y])
    return traj


def random_cell_embs():
    """Random cell embeddings in place of Node2Vec's, one 256-dim vector per cell."""
    torch.manual_seed(0)
    return torch.randn(CELLSPACE.x_size * CELLSPACE.y_size, Config.cell_embedding_dim)


def store_dataset(conn, trajs):
    """Stores trajectories as TEST_DATASET in data.dataset and data.trajectory."""
    with conn.cursor() as cur:
        cur.execute("INSERT INTO data.dataset (name, n, merc_range) VALUES (%s, %s, %s)",
                    (TEST_DATASET, len(trajs), [X0, X0 + 10000, Y0, Y0 + 10000]))
        cur.executemany("INSERT INTO data.trajectory (dataset, idx, split, n_points, geom) "
                        "VALUES (%s, %s, 'unused', %s, ST_GeomFromText(%s, 3857))",
                        [(TEST_DATASET, i, len(t), "LINESTRING({})".format(",".join(f"{x!r} {y!r}" for x, y in t)))
                         for i, t in enumerate(trajs)])


@pytest.fixture(scope="module")
def conn():
    """A connection to the project database. Fails early with a clear message if it is not reachable."""
    try:
        connection = db.connect()
    except Exception as error:
        pytest.fail(f"Cannot reach the database ({error}). Start it with \"docker compose up -d db\" "
                    f"and check the PG* environment variables.")
    connection.autocommit = True
    yield connection
    connection.close()


@pytest.fixture
def test_dataset(conn, monkeypatch):
    """Points TrajCL at TEST_DATASET and removes everything stored under it before and after a test."""
    def clean():
        with conn.cursor() as cur:
            cur.execute("DELETE FROM trajcl.file WHERE path LIKE %s OR path LIKE %s",
                        (f"data/{TEST_DATASET}\\_%", f"exp/snapshots/{TEST_DATASET}\\_%"))
            cur.execute("DELETE FROM data.dataset WHERE name = %s", (TEST_DATASET,))   # cascades to the rest
    monkeypatch.setattr(Config, "dataset_prefix", TEST_DATASET)
    Config.set_file_keys()
    clean()
    yield TEST_DATASET
    clean()
    monkeypatch.undo()
    Config.set_file_keys()


# ---------- Unit tests: the model ----------

def test_model_gives_one_256_dim_embedding_per_trajectory():
    rng = random.Random(0)
    trajs = [random_walk(rng, 30) for _ in range(3)]
    torch.manual_seed(0)
    model = TrajCL().eval()

    with torch.no_grad():
        embs = model.interpret(*collate_for_test(trajs, CELLSPACE, random_cell_embs()))

    assert embs.shape == (3, Config.seq_embedding_dim) == (3, 256)
    assert torch.isfinite(embs).all()


def test_a_trajectorys_embedding_does_not_depend_on_the_rest_of_the_batch():
    # Regression test: upstream TrajCL used repeat() for the spatial attention masks, which gave each
    # attention head the mask of another trajectory in the batch. Now fixed with repeat_interleave().
    rng = random.Random(1)
    trajs = [random_walk(rng, rng.randint(20, 40)) for _ in range(5)]     # unequal lengths, so padding is needed
    embs = random_cell_embs()
    torch.manual_seed(0)
    model = TrajCL().eval()

    with torch.no_grad():
        batched = model.interpret(*collate_for_test(trajs, CELLSPACE, embs))
        alone = torch.cat([model.interpret(*collate_for_test([t], CELLSPACE, embs)) for t in trajs])

    assert torch.allclose(batched, alone, atol=1e-5)


# ---------- Unit tests: preprocessing ----------

def test_mask_and_subset_make_shorter_views_with_the_points_in_order():
    # The two augmented views compared in contrastive pre-training (Config.trajcl_aug1/aug2)
    traj = [[i, i] for i in range(20)]

    masked, piece = mask(traj), subset(traj)

    assert len(masked) == 14 and masked == sorted(masked)              # 30% of the points removed
    start = traj.index(piece[0])
    assert piece == traj[start:start + 14]                             # a continuous 70% piece


def test_points_in_the_same_cell_are_merged_into_one_token():
    # 100 m cells: the first two points share a cell, the third is in the next one, the fourth back in the first.
    traj = [[X0 + 10, Y0 + 10], [X0 + 60, Y0 + 20], [X0 + 150, Y0 + 20], [X0 + 20, Y0 + 20]]
    first, second = CELLSPACE.get_cellid_by_point(X0 + 10, Y0 + 10), CELLSPACE.get_cellid_by_point(X0 + 150, Y0 + 20)

    cells, points = merc2cell2(traj, CELLSPACE)

    assert cells == (first, second, first)
    assert list(points) == [traj[0], traj[2], traj[3]]


# ---------- Training: fine-tuning on synthetic data (no database) ----------

def test_finetuning_lowers_the_loss_and_saves_the_best_model(monkeypatch):
    # 150 synthetic trajectories with Hausdorff ground truth, used for training, eval and test.
    # Without pre-training, 3 epochs are too few to improve HR@5 reliably, so the test checks the loss.
    rng = random.Random(2000)
    trajs = [random_walk(rng, rng.randint(20, 30)) for _ in range(150)]
    simi = np.array([[max(directed_hausdorff(a, b)[0], directed_hausdorff(b, a)[0]) for b in trajs] for a in trajs])
    data = {"trains_traj": trajs, "evals_traj": trajs, "tests_traj": trajs,
            "trains_simi": simi, "evals_simi": simi, "tests_simi": simi,
            "max_distance": float(simi.max()), "n_trains_full": len(trajs)}
    saved = {}
    monkeypatch.setattr(TrajSimi, "load_trajsimi_dataset", staticmethod(lambda: data))
    monkeypatch.setattr(db, "load_pickle", lambda path: CELLSPACE)
    monkeypatch.setattr(db, "load_cell_embs", lambda path: random_cell_embs())
    monkeypatch.setattr(db, "save_torch", lambda path, obj: saved.update({path: obj}))
    monkeypatch.setattr(Config, "trajsimi_batch_size", 32)
    monkeypatch.setattr(Config, "trajsimi_epoch", 3)
    torch.manual_seed(2000)
    random.seed(2000)
    task = TrajSimi(TrajCL())
    # normally created inside train(); test() needs them to measure the untrained model
    task.trajsimiregression, task.criterion = TrajSimiRegression(Config.seq_embedding_dim), torch.nn.MSELoss()

    loss_before = task.test("eval")[0]
    task.train()                                     # ends with the best model loaded
    loss_after = task.test("eval")[0]

    assert loss_after < loss_before / 10
    assert len(saved) == 1


# ---------- Integration tests: the database ----------

def test_database_has_the_trajcl_tables(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'trajcl'")
        tables = {row[0] for row in cur}

    assert {"file", "embedding", "test_trajectory", "training_log"} <= tables


def test_pretraining_reads_only_the_first_70_percent_with_points_in_order(conn, test_dataset):
    rng = random.Random(3)
    trajs = [random_walk(rng, 20) for _ in range(10)]
    store_dataset(conn, trajs)

    train, _, _ = read_traj_dataset(test_dataset)

    assert [train[i] for i in range(len(train))] == trajs[:7]          # idx 7-9 are never used for pre-training


def test_embeddings_are_saved_and_read_back(conn, test_dataset):
    rng = random.Random(5)
    store_dataset(conn, [random_walk(rng, 20) for _ in range(4)])
    embs = np.random.default_rng(0).random((4, 256), dtype=np.float32)

    db.save_embeddings(test_dataset, "model_a.pt", embs)

    loaded, model = db.load_embeddings(test_dataset)
    assert model == "model_a.pt" and np.array_equal(loaded, embs)
    assert db.embeddings_complete(test_dataset, "model_a.pt")


def test_pretraining_trains_on_the_database_and_saves_a_model_that_loads_back(conn, test_dataset, monkeypatch):
    rng = random.Random(6)
    trajs = [random_walk(rng, rng.randint(25, 40)) for _ in range(120)]
    store_dataset(conn, trajs)
    db.save_pickle(Config.dataset_cell_file, CELLSPACE)                  # in place of init_cellspace (Node2Vec)
    db.save_bytes(Config.dataset_embs_file, pickle.dumps(random_cell_embs()))
    monkeypatch.setattr(Config, "trajcl_batch_size", 16)
    monkeypatch.setattr(Config, "trajcl_training_epochs", 2)
    torch.manual_seed(6)

    trainer = TrajCLTrainer(Config.trajcl_aug1, Config.trajcl_aug2)
    before = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    trainer.train()

    assert any(not torch.equal(before[k], v) for k, v in trainer.model.state_dict().items())
    reloaded = TrajCL().load_checkpoint().eval()                       # reads the best model from trajcl.file
    trainer.load_checkpoint()
    trainer.model.eval()
    batch = collate_for_test(trajs[:8], CELLSPACE, random_cell_embs())
    with torch.no_grad():
        assert torch.equal(reloaded.interpret(*batch), trainer.model.interpret(*batch))
