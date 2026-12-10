# Tests for ConvTraj: unit tests (no database) and integration tests (against the project database).
# Run from models/ConvTraj/:   python -m pytest
# The integration tests need the database running: docker compose up -d db
# (connection settings come from the PG* environment variables, default localhost:5433, see tools/db.py)
#
# Every test has three parts: Arrange (prepare the input), Act (run the code), Assert (check the result).

import io

import numpy as np
import pytest
import torch

from loss.triplet import TripletLoss
from mynn.shortcut import ShortCutCNN as ConvTraj
from tools import db
from tools.pre_rep import image_encode
from tools.sampling_methods import distance_sampling1


def small_model():
    """A ConvTraj model for trajectories of up to 16 points on a 32 x 32 grid, giving 128 numbers per trajectory."""
    torch.manual_seed(0)
    return ConvTraj(lon_input_size=32, lat_input_size=32, target_size=128, batch_size=4, sampling_num=1,
                    max_seq_length=16, channel=8, device="cpu", head_num=1)


def model_input(n_trajs):
    """ConvTraj's two inputs for n trajectories: the point sequence (lon and lat separately, 16 points)
    and an image of the 32 x 32 grid cells the trajectory visits."""
    torch.manual_seed(1)
    lon, lat = torch.rand(n_trajs, 16, 1), torch.rand(n_trajs, 16, 1)
    image = (torch.rand(n_trajs, 32, 32) > 0.95).float()
    return lon, lat, image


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

def test_model_gives_one_128_dim_embedding_per_trajectory():
    # Arrange
    model = small_model().eval()
    lon, lat, image = model_input(3)

    # Act
    with torch.no_grad():
        embs = model.inference(lon, lat, image)

    # Assert: one vector of 128 numbers per trajectory
    assert embs.shape == (3, 128)


def test_image_marks_the_grid_cells_a_trajectory_visits():
    # Arrange: one trajectory through the grid cells (0, 0), (1, 1) and (2, 1) of a 3 x 3 grid
    lon_cells, lat_cells = [[0, 1, 2]], [[0, 1, 1]]

    # Act
    image = image_encode(lon_cells, lat_cells, 3, 3)

    # Assert: a 1 in the visited cells, 0 everywhere else
    assert image[0].tolist() == [[1, 0, 0],
                                 [0, 1, 0],
                                 [0, 1, 0]]


def test_triplet_sampling_picks_a_positive_closer_than_the_negative():
    # ConvTraj trains on triplets: an anchor, a positive (similar) and a negative (less similar) trajectory.

    # Arrange: distances from the anchor (trajectory 0) to 300 trajectories; trajectory i is i/300 away
    distances = np.arange(300) / 300
    knn = np.argsort(distances)                  # the trajectories sorted from nearest to farthest

    # Act: pick 10 triplets
    positives, negatives = distance_sampling1(knn, 10, distances)

    # Assert: each positive is nearer than its negative, and the anchor itself is never picked
    for p, n in zip(positives, negatives):
        assert distances[p] < distances[n]
    assert 0 not in positives + negatives


def test_triplet_loss_is_zero_for_perfect_predictions_and_grows_with_wrong_ones():
    # Arrange: the true distances anchor-positive 0.2, anchor-negative 0.6, positive-negative 0.5
    loss_fn = TripletLoss(epochs=10)
    p_target, n_target, np_target = torch.tensor([0.2]), torch.tensor([0.6]), torch.tensor([0.5])
    wrong_p = torch.tensor([0.7])                # the model thinks the positive is farther than the negative

    # Act: the loss returns (rank loss, distance loss, total); we use the total
    perfect = loss_fn(None, 0, p_target, p_target, n_target, n_target, np_target, np_target)[2]
    wrong = loss_fn(None, 0, wrong_p, p_target, n_target, n_target, np_target, np_target)[2]

    # Assert
    assert perfect.item() == 0
    assert wrong.item() > 0


def test_loss_goes_down_when_the_model_trains():
    # Arrange: 4 trajectories and the distances we want the model to learn between them
    model = small_model()
    lon, lat, image = model_input(4)
    target = torch.tensor([[0.0, 0.2, 0.6, 0.8],
                           [0.2, 0.0, 0.4, 0.6],
                           [0.6, 0.4, 0.0, 0.2],
                           [0.8, 0.6, 0.2, 0.0]])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    def loss_now():
        embs = model.inference(lon, lat, image)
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

def test_database_has_the_convtraj_tables(conn):
    # Act
    with conn.cursor() as cur:
        cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'convtraj'")
        tables = {row[0] for row in cur}

    # Assert
    assert {"input_row", "file", "embedding", "training_log"} <= tables


def test_a_saved_model_loads_back_and_gives_the_same_embeddings(conn):
    # Arrange: a model and some input
    path = "exp/test_convtraj/model/roundtrip"
    model = small_model().eval()
    lon, lat, image = model_input(2)

    try:
        # Act: save it to convtraj.file and load it into a new model
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        db.save_bytes(path, buffer.getvalue())
        loaded = small_model().eval()
        loaded.load_state_dict(db.load_torch(path, map_location="cpu"))

        # Assert: both models give exactly the same embeddings
        with torch.no_grad():
            assert torch.equal(model.inference(lon, lat, image), loaded.inference(lon, lat, image))
    finally:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM convtraj.file WHERE path = %s", (path,))


def test_input_rows_put_train_first_then_query_then_base(conn):
    # ConvTraj expects its trajectories in one list ordered train | query | base (see prepare.py).

    # Arrange: a dataset of 5 trajectories in the database
    with conn.cursor() as cur:
        cur.execute("DELETE FROM data.dataset WHERE name = 'test_convtraj'")      # leftovers from a crashed run
        cur.execute("INSERT INTO data.dataset (name, n, merc_range) VALUES ('test_convtraj', 5, '{0,1,0,1}')")
        for i in range(5):
            cur.execute("INSERT INTO data.trajectory (dataset, idx, split, n_points, geom) "
                        "VALUES ('test_convtraj', %s, 'unused', 2, ST_GeomFromText('LINESTRING(0 0, 1 1)', 3857))", (i,))

    try:
        # Act: trajectories 3 and 4 are train, 0 is query, 1 and 2 are base
        db.save_input_rows("test_convtraj", train=[3, 4], query=[0], base=[1, 2])
        order, sizes = db.load_order("test_convtraj")

        # Assert
        assert order == [3, 4, 0, 1, 2]
        assert sizes == {"train_set": 2, "query_set": 1, "base_set": 2}
    finally:
        with conn.cursor() as cur:
            cur.execute("DELETE FROM data.dataset WHERE name = 'test_convtraj'")  # also deletes its rows


def test_sql_search_measures_straight_line_l2_distance_not_l1(conn):
    # Arrange: the query at (0,0), trajectory 1 at (3,0), trajectory 2 at (2,2)
    #   L1 (sum of the differences): 1 -> 3,  2 -> 2 + 2 = 4      so L1 would pick 1 first
    #   L2 (straight line):          1 -> 3,  2 -> sqrt(8) = 2.83  so L2 picks 2 first
    conn.execute("INSERT INTO data.dataset (name, n, merc_range) VALUES ('test_search', 3, '{0,1,0,1}')")
    try:
        for idx, vector in enumerate([[0, 0], [3, 0], [2, 2]]):
            conn.execute("""INSERT INTO data.trajectory (dataset, idx, split, n_points, geom)
                            VALUES ('test_search', %s, 'test', 2, ST_GeomFromText('LINESTRING(0 0, 1 1)', 3857))""",
                         (idx,))
            conn.execute("INSERT INTO convtraj.embedding (dataset, model, idx, embedding) VALUES ('test_search', 'm', %s, %s)",
                         (idx, vector))

        # Act
        rows = conn.execute("SELECT idx FROM convtraj.similar('test_search', 0, 2)").fetchall()

        # Assert: ConvTraj is trained with L2 distances, so its search uses L2 too
        assert [row[0] for row in rows] == [2, 1]
    finally:
        conn.execute("DELETE FROM data.dataset WHERE name = 'test_search'")
