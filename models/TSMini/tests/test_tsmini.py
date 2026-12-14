# Tests for TSMini: unit tests (no database) and integration tests (against the project database).
# Run from models/TSMini/:   python -m pytest
# The integration tests need the database running: docker compose up -d db
# (connection settings come from the PG* environment variables, default localhost:5433, see utils/db.py)
#
# Every test has three parts: Arrange (prepare the input), Act (run the code), Assert (check the result).

import pytest
import torch

import import_to_db
from model.tsmini import TSMini
from task.trajsimi import TrajSimi
from utils import db
from utils.data_loader import read_trajsimi_traj_dataset
from utils.traj import padding_traj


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


# ---------- Unit tests ----------

def test_model_gives_one_128_dim_unit_length_embedding_per_trajectory():
    # Arrange: 3 trajectories of 20 points with 7 features per point; the last two are padded
    torch.manual_seed(0)
    model = TSMini().eval()
    trajs = torch.rand(3, 20, 7)
    trajs_len = torch.tensor([20, 15, 10])

    # Act
    with torch.no_grad():
        embs = model(trajs, trajs_len)

    # Assert: one vector of 128 numbers per trajectory, each of length 1
    assert embs.shape == (3, 128)
    assert torch.allclose(embs.norm(dim=1), torch.ones(3))


def test_padding_repeats_the_last_point_and_returns_the_real_lengths():
    # Arrange: a trajectory of 3 points and one of 1 point
    trajs = [[[1, 1], [2, 2], [3, 3]], [[7, 7]]]

    # Act
    padded, lengths = padding_traj(trajs)

    # Assert: the short one is filled up with its last point, and the real lengths are kept
    assert padded == [[[1, 1], [2, 2], [3, 3]], [[7, 7], [7, 7], [7, 7]]]
    assert lengths == [3, 1]


def test_split_gives_7000_train_1000_eval_2000_test_from_70_percent():
    # Arrange: beijing_20200 has 49934 trajectories, so the TSMini block starts at int(0.7 * 49934) = 34953
    n, start = 49934, 34953

    # Act + Assert: the first trajectory of each part, and the one just after the block
    assert import_to_db.split_of(start - 1, n) == "unused"
    assert import_to_db.split_of(start, n) == "train"
    assert import_to_db.split_of(start + 7000, n) == "eval"
    assert import_to_db.split_of(start + 8000, n) == "test"
    assert import_to_db.split_of(start + 10000, n) == "unused"


def test_hitting_ratio_counts_the_overlap_of_the_top_k():
    # Arrange: true distances between 3 trajectories. Nearest neighbour: 0 -> 1, 1 -> 0, 2 -> 1.
    truth = torch.tensor([[0, 1, 3],
                          [1, 0, 2],
                          [3, 2, 0]], dtype=torch.float)
    preds = truth.clone()
    preds[0] = torch.tensor([0, 3, 1])     # the model wrongly thinks trajectory 2 is nearest to 0

    # Act
    perfect = TrajSimi.hitting_ratio(truth, truth, 1, 1)
    one_miss = TrajSimi.hitting_ratio(preds, truth, 1, 1)

    # Assert: all 3 nearest neighbours found, then 2 of 3
    assert perfect == 1.0
    assert one_miss == pytest.approx(2 / 3)


def test_loss_goes_down_when_the_model_trains():
    # Arrange: 4 trajectories and the distances we want the model to learn between them
    torch.manual_seed(0)
    model = TSMini()
    trajs, trajs_len = torch.rand(4, 20, 7), torch.tensor([20, 20, 20, 20])
    target = torch.tensor([[0.0, 0.2, 0.6, 0.8],
                           [0.2, 0.0, 0.4, 0.6],
                           [0.6, 0.4, 0.0, 0.2],
                           [0.8, 0.6, 0.2, 0.0]])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    def loss_now():
        embs = model(trajs, trajs_len)
        return torch.nn.functional.mse_loss(torch.cdist(embs, embs), target)

    # Act: 20 training steps
    first_loss = loss_now().item()
    for _ in range(20):
        optimizer.zero_grad()
        loss = loss_now()
        loss.backward()
        optimizer.step()

    # Assert: the distances between the embeddings are now much closer to the target
    assert loss_now().item() < first_loss / 2


# ---------- Integration tests ----------

def test_database_has_the_tsmini_tables(conn):
    # Act
    with conn.cursor() as cur:
        cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'tsmini'")
        tables = {row[0] for row in cur}

    # Assert
    assert {"file", "embedding", "training_log"} <= tables


def test_a_saved_model_loads_back_and_gives_the_same_embeddings(conn):
    # Arrange: a model and some input
    path = "exp/snapshots/test_tsmini_roundtrip.pt"
    torch.manual_seed(0)
    model = TSMini().eval()
    trajs, trajs_len = torch.rand(2, 20, 7), torch.tensor([20, 12])

    try:
        # Act: save it to tsmini.file and load it into a new model
        db.save_torch(path, {"encoder": model.state_dict()})
        loaded = TSMini().eval()
        loaded.load_state_dict(db.load_torch(path, map_location="cpu")["encoder"])

        # Assert: both models give exactly the same embeddings
        with torch.no_grad():
            assert torch.equal(model(trajs, trajs_len), loaded(trajs, trajs_len))
    finally:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM tsmini.file WHERE path = %s", (path,))


def test_loading_a_dataset_that_is_not_imported_gives_a_clear_error(conn):
    # Act + Assert: the error names the missing dataset instead of failing somewhere later
    with pytest.raises(RuntimeError, match="no_such_dataset"):
        read_trajsimi_traj_dataset("data/no_such_dataset")


def test_sql_search_returns_the_nearest_embeddings_without_the_query(conn):
    # Arrange: 4 trajectories with one-number embeddings at 0, 1, 5 and 2
    conn.execute("INSERT INTO data.dataset (name, n, merc_range) VALUES ('test_search', 4, '{0,1,0,1}')")
    try:
        for idx, value in enumerate([0, 1, 5, 2]):
            conn.execute("""INSERT INTO data.trajectory (dataset, idx, split, n_points, geom)
                            VALUES ('test_search', %s, 'test', 2, ST_GeomFromText('LINESTRING(0 0, 1 1)', 3857))""",
                         (idx,))
            conn.execute("INSERT INTO tsmini.embedding (dataset, model, idx, embedding) VALUES ('test_search', 'm', %s, %s)",
                         (idx, [value]))

        # Act: the 2 most similar trajectories to trajectory 0
        rows = conn.execute("SELECT idx FROM tsmini.similar('test_search', 0, 2)").fetchall()

        # Assert: trajectory 1 (distance 1) then trajectory 3 (distance 2); 0 itself is left out
        assert [row[0] for row in rows] == [1, 3]
    finally:
        conn.execute("DELETE FROM data.dataset WHERE name = 'test_search'")
