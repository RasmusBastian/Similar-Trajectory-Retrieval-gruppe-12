# Tests for TrajCL: unit tests (no database) and integration tests (against the project database).
# Run from models/TrajCL/:   python -m pytest
# The integration tests need the database running: docker compose up -d db
# (connection settings come from the PG* environment variables, default localhost:5433, see utils/db.py)
#
# Every test has three parts: Arrange (prepare the input), Act (run the code), Assert (check the result).

import pytest
import torch

from model.trajcl import TrajCL, collate_for_test
from utils import db
from utils.cellspace import CellSpace
from utils.data_loader import read_traj_dataset
from utils.traj import mask, subset

# A 10 km x 10 km area in central Beijing (Web Mercator metres), split into 100 m x 100 m cells
X0, Y0 = 1.295e7, 4.845e6
CELLSPACE = CellSpace(100, 100, X0, Y0, X0 + 10000, Y0 + 10000)


def line(offset, n_points):
    """A straight east-going trajectory with a point every 100 m, `offset` metres north of the others."""
    return [[X0 + 1000 + 100 * k, Y0 + 1000 + offset] for k in range(n_points)]


def cell_embeddings():
    """One random vector of 256 numbers per cell (the real ones come from Node2Vec, which is slow to train)."""
    torch.manual_seed(0)
    return torch.randn(CELLSPACE.x_size * CELLSPACE.y_size, 256)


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

def test_model_gives_one_256_dim_embedding_per_trajectory():
    # Arrange: 3 trajectories turned into model input (cell vectors, spatial features, lengths)
    torch.manual_seed(0)
    model = TrajCL().eval()
    batch = collate_for_test([line(0, 30), line(500, 30), line(1000, 30)], CELLSPACE, cell_embeddings())

    # Act
    with torch.no_grad():
        embs = model.interpret(*batch)

    # Assert: one vector of 256 numbers per trajectory
    assert embs.shape == (3, 256)


def test_a_trajectorys_embedding_does_not_depend_on_the_rest_of_the_batch():
    # Regression test: upstream TrajCL used repeat() for the spatial attention masks, which gave each
    # attention head the mask of another trajectory in the batch. We fixed it with repeat_interleave().

    # Arrange: 3 trajectories of different lengths, so the shorter ones are padded in a batch
    torch.manual_seed(0)
    model = TrajCL().eval()
    trajs = [line(0, 30), line(500, 20), line(1000, 10)]
    embs = cell_embeddings()

    # Act: embed them together, and each one alone
    with torch.no_grad():
        together = model.interpret(*collate_for_test(trajs, CELLSPACE, embs))
        alone = torch.cat([model.interpret(*collate_for_test([t], CELLSPACE, embs)) for t in trajs])

    # Assert: the same vectors either way
    assert torch.allclose(together, alone, atol=1e-5)


def test_mask_and_subset_make_two_shorter_views_with_the_points_in_order():
    # Pre-training compares two "views" of the same trajectory, made by mask and subset.

    # Arrange: a trajectory of 20 points
    traj = line(0, 20)

    # Act
    masked = mask(traj)
    piece = subset(traj)

    # Assert: mask removes 30% of the points (14 left) and keeps their order;
    # subset keeps a continuous piece of 70% (14 points in a row)
    assert len(masked) == 14 and masked == sorted(masked)
    start = traj.index(piece[0])
    assert piece == traj[start:start + 14]


def test_loss_goes_down_when_the_model_trains():
    # Arrange: 4 trajectories and the distances we want the model to learn between them
    torch.manual_seed(0)
    model = TrajCL()
    batch = collate_for_test([line(0, 20), line(300, 20), line(1500, 20), line(1800, 20)],
                             CELLSPACE, cell_embeddings())
    target = torch.tensor([[0.0, 0.2, 0.6, 0.8],
                           [0.2, 0.0, 0.4, 0.6],
                           [0.6, 0.4, 0.0, 0.2],
                           [0.8, 0.6, 0.2, 0.0]])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    def loss_now():
        embs = model.interpret(*batch)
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

def test_database_has_the_trajcl_tables(conn):
    # Act
    with conn.cursor() as cur:
        cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'trajcl'")
        tables = {row[0] for row in cur}

    # Assert
    assert {"file", "embedding", "test_trajectory", "training_log"} <= tables


def test_a_saved_model_loads_back_and_gives_the_same_embeddings(conn):
    # Arrange: a model and some input
    path = "exp/snapshots/test_trajcl_roundtrip.pt"
    torch.manual_seed(0)
    model = TrajCL().eval()
    batch = collate_for_test([line(0, 30), line(500, 20)], CELLSPACE, cell_embeddings())

    try:
        # Act: save it to trajcl.file and load it into a new model
        db.save_torch(path, {"model_state_dict": model.state_dict()})
        loaded = TrajCL().eval()
        loaded.load_state_dict(db.load_torch(path, map_location="cpu")["model_state_dict"])

        # Assert: both models give exactly the same embeddings
        with torch.no_grad():
            assert torch.equal(model.interpret(*batch), loaded.interpret(*batch))
    finally:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM trajcl.file WHERE path = %s", (path,))


def test_pretraining_only_reads_the_first_70_percent_of_a_dataset(conn):
    # The last 30% are used for evaluation and testing, so pre-training must never see them.

    # Arrange: a dataset of 10 trajectories in the database
    trajs = [line(100 * i, 20) for i in range(10)]
    with conn.cursor() as cur:
        cur.execute("DELETE FROM data.dataset WHERE name = 'test_trajcl'")       # leftovers from a crashed run
        cur.execute("INSERT INTO data.dataset (name, n, merc_range) VALUES ('test_trajcl', 10, %s)",
                    ([X0, X0 + 10000, Y0, Y0 + 10000],))
        for i, t in enumerate(trajs):
            wkt = "LINESTRING({})".format(", ".join(f"{x} {y}" for x, y in t))
            cur.execute("INSERT INTO data.trajectory (dataset, idx, split, n_points, geom) "
                        "VALUES ('test_trajcl', %s, 'unused', 20, ST_GeomFromText(%s, 3857))", (i, wkt))

    try:
        # Act
        train, _, _ = read_traj_dataset("test_trajcl")

        # Assert: exactly the first 7 trajectories, with the same points
        assert [train[i] for i in range(len(train))] == trajs[:7]
    finally:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM data.dataset WHERE name = 'test_trajcl'")   # also deletes its trajectories
