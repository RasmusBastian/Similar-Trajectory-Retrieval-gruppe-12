# Tests for TSMini: unit tests (no database) and integration tests (against the project database).
# Run from models/TSMini/:   python -m pytest
# The integration tests need the database running: docker compose up -d db
# (connection settings come from the PG* environment variables, default localhost:5433, see utils/db.py)
#
# The integration tests write their own small synthetic dataset (TEST_DATASET) and delete it again,
# so they work on an empty database (as in CI) and never touch the real beijing_20200 data.

import logging
import math
import random

import numpy as np
import pytest
import torch

import import_to_db
from config import Config
from model.tsmini import TSMini
from prepare_data import frechet
from task.trajsimi import TrajSimi, collate_eval_test
from utils import db
from utils.cellspace import create_cellspace
from utils.data_loader import read_trajsimi_simi_dataset, read_trajsimi_traj_dataset
from utils.traj import enrich_spatial_features, padding_traj, remove_duplicate_points

TEST_DATASET = "test_tsmini"


# ---------- Helpers ----------

def random_walk(rng, n_points):
    """A random walk in Web-Mercator metres in central Beijing, 50-150 m per step."""
    x, y = 1.2950e7 + rng.uniform(0, 5000), 4.8450e6 + rng.uniform(0, 5000)
    heading = rng.uniform(0, 2 * math.pi)
    traj = []
    for _ in range(n_points):
        heading += rng.gauss(0, 0.4)
        step = rng.uniform(50, 150)
        x, y = x + step * math.cos(heading), y + step * math.sin(heading)
        traj.append([x, y])
    return traj


def space_of(trajs):
    """The cell space TSMini builds from a dataset's merc_range (x_min, x_max, y_min, y_max)."""
    xs = [p[0] for t in trajs for p in t]
    ys = [p[1] for t in trajs for p in t]
    return create_cellspace(min(xs), max(xs), min(ys), max(ys),
                            Config.cell_size, Config.cell_size, Config.cellspace_buffer)


def frechet_matrix(trajs):
    """Full symmetric matrix of exact discrete Fréchet distances, the format stored in data.ground_truth."""
    arrays = [np.asarray(t, dtype=np.float64) for t in trajs]
    n = len(arrays)
    m = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            m[i, j] = m[j, i] = frechet(arrays[i], len(arrays[i]), arrays[j], len(arrays[j]))
    return m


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
def test_dataset(conn):
    """Removes TEST_DATASET before and after a test (ON DELETE CASCADE removes its trajectories and ground truth)."""
    def clean():
        with conn.cursor() as cur:
            cur.execute("DELETE FROM data.dataset WHERE name = %s", (TEST_DATASET,))
    clean()
    yield TEST_DATASET
    clean()


# ---------- Unit tests: the model ----------

def test_model_gives_one_128_dim_unit_length_embedding_per_trajectory():
    torch.manual_seed(0)
    model = TSMini().eval()
    trajs = torch.rand(3, 20, 7)            # 3 trajectories, 20 points, 7 features per point
    trajs_len = torch.tensor([20, 15, 10])

    with torch.no_grad():
        embs = model(trajs, trajs_len)

    assert embs.shape == (3, Config.seq_embedding_dim) == (3, 128)
    assert torch.allclose(embs.norm(dim=1), torch.ones(3), atol=1e-5)


@pytest.mark.xfail(strict=True, reason="Known bug: the attention padding mask in model/msa_llm.py is a bool tensor, "
                                       "so padded points get +1 instead of -inf and are not masked out")
def test_padding_does_not_change_a_trajectorys_embedding():
    # A short trajectory is padded with its last point when batched with a longer one.
    # The padding mask must make the embedding the same as when it is embedded alone.
    rng = random.Random(1)
    short, long = random_walk(rng, 25), random_walk(rng, 60)
    space = space_of([short, long])
    torch.manual_seed(0)
    model = TSMini().eval()

    with torch.no_grad():
        alone = model(*collate_eval_test([short], space, 0))[0]
        batched = model(*collate_eval_test([short, long], space, 0))[0]

    assert torch.allclose(alone, batched, atol=1e-5)


# ---------- Unit tests: preprocessing ----------

def test_spatial_features_of_a_right_angle_turn():
    # (0,0) -> (1000,0) -> (1000,1000): two 1 km segments, heading 0° then 90°, in a 1 km x 1 km area.
    space = {"x_min": 0, "x_max": 1000, "y_min": 0, "y_max": 1000}

    features = enrich_spatial_features([[0, 0], [1000, 0], [1000, 1000]], space)

    # [x, y, length in, length out, angle in, angle out, turn]  (lengths / 1000 m, angles / 360°, turn / 180°)
    assert features == [[0, 0, 0.0, 1.0, 0.0, 0.0, 0.0],
                        [1, 0, 1.0, 1.0, 0.0, 0.25, 0.5],
                        [1, 1, 1.0, 0.0, 0.25, 0.0, 0.0]]


def test_remove_duplicate_points_removes_consecutive_duplicates():
    traj = [[1, 1], [1, 1], [2, 2], [3, 3], [3, 3], [1, 1]]

    assert remove_duplicate_points(traj) == [[1, 1], [2, 2], [3, 3], [1, 1]]


@pytest.mark.xfail(strict=True, reason="Known bug: remove_duplicate_points only compares the x coordinate")
def test_remove_duplicate_points_keeps_points_with_the_same_x_but_different_y():
    traj = [[5, 0], [5, 10], [5, 20]]   # a straight north-going segment

    assert remove_duplicate_points(traj) == traj


def test_padding_repeats_the_last_point_and_returns_the_real_lengths():
    padded, lengths = padding_traj([[[1, 1], [2, 2], [3, 3]], [[7, 7]]])

    assert padded == [[[1, 1], [2, 2], [3, 3]], [[7, 7], [7, 7], [7, 7]]]
    assert lengths == [3, 1]


def test_split_of_gives_7000_train_1000_eval_2000_test_from_70_percent():
    n = 49934                      # beijing_20200
    off = int(n * 0.7)             # 34953

    assert import_to_db.split_of(off - 1, n) == "unused"
    assert import_to_db.split_of(off, n) == "train"
    assert import_to_db.split_of(off + 6999, n) == "train"
    assert import_to_db.split_of(off + 7000, n) == "eval"
    assert import_to_db.split_of(off + 8000, n) == "test"
    assert import_to_db.split_of(off + 9999, n) == "test"
    assert import_to_db.split_of(off + 10000, n) == "unused"


# ---------- Unit tests: metrics ----------

def test_hitting_ratio_counts_the_overlap_of_the_top_k():
    # Distances between 3 trajectories. Nearest neighbour: 0 -> 1, 1 -> 0, 2 -> 1.
    truth = torch.tensor([[0, 1, 3],
                          [1, 0, 2],
                          [3, 2, 0]], dtype=torch.float)
    preds = truth.clone()
    preds[0] = torch.tensor([0, 3, 1])     # the model wrongly thinks trajectory 2 is nearest to 0

    assert TrajSimi.hitting_ratio(truth, truth, 1, 1) == 1.0                      # perfect model
    assert TrajSimi.hitting_ratio(preds, truth, 1, 1) == pytest.approx(2 / 3)     # row 0 misses
    assert TrajSimi.hitting_ratio(preds, truth, 2, 1) == 1.0                      # R1@2: 1 is in row 0's top 2


# ---------- Training: the whole training loop on synthetic data (no database) ----------

@pytest.fixture
def small_training_task(monkeypatch):
    """A real TrajSimi task on 200 synthetic trajectories (train = eval = test), 3 short epochs.
    Returns the task and a dict that collects the models it saves instead of writing them to the database."""
    rng = random.Random(2000)
    trajs = [random_walk(rng, rng.randint(20, 30)) for _ in range(200)]
    simi = frechet_matrix(trajs)
    s = space_of(trajs)
    fake = {"trains_traj": trajs, "evals_traj": trajs, "tests_traj": trajs,
            "trains_simi": simi, "evals_simi": simi, "tests_simi": simi,
            "max_distance": float(simi.max()), "n_trains_full": len(trajs),
            "trajs_space_range": [s["x_min"] + s["buffer"], s["x_max"] - s["buffer"],
                                  s["y_min"] + s["buffer"], s["y_max"] - s["buffer"]]}
    saved = {}
    monkeypatch.setattr(TrajSimi, "load_trajsimi_dataset", staticmethod(lambda: fake))
    monkeypatch.setattr(db, "save_torch", lambda path, obj: saved.update({path: obj}))
    monkeypatch.setattr(Config, "trajsimi_batch_size", 32)
    monkeypatch.setattr(Config, "trajsimi_epoch", 3)
    monkeypatch.setattr(Config, "dataset_prefix", TEST_DATASET)
    torch.manual_seed(2000)
    random.seed(2000)
    task = TrajSimi()
    task.criterion = torch.nn.MSELoss()     # normally set inside train(); test() needs it to measure before training
    return task, saved


def test_training_improves_the_ranking_on_synthetic_data(small_training_task):
    task, saved = small_training_task

    hr5_before = task.test("eval")[4]
    result = task.train()

    assert result["hr5"] > hr5_before
    assert list(saved) == [f"exp/snapshots/{TEST_DATASET}_trajsimi_TSMini_frechet_best.pt"]
    assert "encoder" in saved[next(iter(saved))]


# ---------- Integration tests: the database ----------

def test_database_has_the_tsmini_tables(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'tsmini'")
        tables = {row[0] for row in cur}

    assert {"file", "embedding", "training_log"} <= tables


def test_trajectory_loader_reads_the_10000_block_with_points_in_order(conn, test_dataset):
    # TSMini reads the 10,000 trajectories from int(0.7 * n), so n = 33,334 is the smallest
    # dataset with a full block. Only that block is inserted.
    n = 33334
    off = int(n * 0.7)
    rng = random.Random(3)
    block = [random_walk(rng, rng.randint(20, 30)) for _ in range(10000)]
    merc_range = [1.29e7, 1.30e7, 4.84e6, 4.86e6]
    with conn.cursor() as cur:
        cur.execute("INSERT INTO data.dataset (name, n, merc_range) VALUES (%s, %s, %s)",
                    (test_dataset, n, merc_range))
        with cur.copy("COPY data.trajectory (dataset, idx, split, n_points, geom) FROM STDIN") as copy:
            for i, traj in enumerate(block):
                copy.write_row((test_dataset, off + i, import_to_db.split_of(off + i, n), len(traj),
                                import_to_db.linestring(traj, 3857)))

    trains, evals, tests, loaded_range = read_trajsimi_traj_dataset(f"data/{test_dataset}")

    assert (len(trains), len(evals), len(tests)) == (7000, 1000, 2000)
    assert loaded_range == merc_range
    assert np.allclose(trains[0], block[0])              # same points, same order
    assert np.allclose(evals[0], block[7000])
    assert np.allclose(tests[-1], block[9999])


def test_trajectory_loader_names_a_dataset_that_is_not_imported(conn, test_dataset):
    with pytest.raises(RuntimeError, match=test_dataset):
        read_trajsimi_traj_dataset(f"data/{test_dataset}")


def test_ground_truth_loader_refuses_incomplete_ground_truth(conn, test_dataset):
    # Only 3 of the 7,000 training rows are stored: the loader must stop instead of training on garbage.
    with conn.cursor() as cur:
        cur.execute("INSERT INTO data.dataset (name, n, merc_range) VALUES (%s, 3, '{0,1,0,1}')", (test_dataset,))
        for i in range(3):
            cur.execute("INSERT INTO data.trajectory (dataset, idx, split, n_points, geom) "
                        "VALUES (%s, %s, 'train', 2, ST_GeomFromEWKT(%s))",
                        (test_dataset, i, import_to_db.linestring([[0, 0], [1, 1]], 3857)))
        cur.execute("INSERT INTO data.ground_truth_set VALUES (%s, 'frechet', 10.0)", (test_dataset,))
        for i in range(3):
            cur.execute("INSERT INTO data.ground_truth VALUES (%s, 'frechet', 'train', %s, %s, %s)",
                        (test_dataset, i, i, [0.0] * 7000))

    with pytest.raises(RuntimeError, match="has 3 rows; expected 7000"):
        read_trajsimi_simi_dataset(f"data/{test_dataset}_traj_simi_dict_frechet.pkl")


def test_a_saved_model_loads_back_and_gives_the_same_embeddings(conn):
    path = "exp/snapshots/test_tsmini_roundtrip.pt"
    torch.manual_seed(0)
    model = TSMini().eval()
    trajs, trajs_len = torch.rand(2, 20, 7), torch.tensor([20, 12])
    try:
        db.save_torch(path, {"encoder": model.state_dict()})
        loaded = TSMini().eval()
        loaded.load_state_dict(db.load_torch(path, map_location="cpu")["encoder"])

        with torch.no_grad():
            assert torch.equal(model(trajs, trajs_len), loaded(trajs, trajs_len))
    finally:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM tsmini.file WHERE path = %s", (path,))


def test_loading_a_model_that_is_not_saved_says_to_train_first(conn):
    with pytest.raises(RuntimeError, match="train the model first"):
        db.load_bytes("exp/snapshots/does_not_exist.pt")


def test_training_log_is_saved_to_the_database_when_logging_closes(conn):
    file_name = "test_tsmini.log"
    handler = db.LogHandler(file_name, every=3600)        # long interval: only close() writes
    logger = logging.getLogger("test_tsmini")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        logger.info("epoch 1 done")
        handler.close()

        with conn.cursor() as cur:
            cur.execute("SELECT content FROM tsmini.training_log WHERE file_name = %s", (file_name,))
            assert "epoch 1 done" in cur.fetchone()[0]
    finally:
        logger.removeHandler(handler)
        with conn.cursor() as cur:
            cur.execute("DELETE FROM tsmini.training_log WHERE file_name = %s", (file_name,))
