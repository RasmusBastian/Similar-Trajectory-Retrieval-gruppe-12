# Tests for similarity search and the comparison metrics: TrajCL/search.py (the same functions as
# TSMini/search.py), models/scripts/compare_models.py (HR@10 and R10@50) and the SQL search function
# trajcl.similar in the database (database/db/init/04_trajcl.sql).
# Run from models/TrajCL/:   python -m pytest
# The database tests need the database running: docker compose up -d db
#
# Every test has three parts: Arrange (prepare the input), Act (run the code), Assert (check the result).

import math
import os
import sys

import numpy as np
import pytest

from search import exact_one_to_all, l1_to_all, pad_all, split_of
from utils import db

# compare_models.py lives in models/scripts/, outside TrajCL, so add that folder to the import path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "scripts"))
from compare_models import evaluate  # noqa: E402


def ranked_embeddings():
    """12 one-number embeddings 0, 1, ..., 11, and the exact distances from query 0 that match them perfectly."""
    embeddings = np.arange(12, dtype=np.float64).reshape(12, 1)
    exact = np.array([[math.inf] + list(range(1, 12))])  # query 0 is not its own neighbour
    return embeddings, exact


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


# ---------- search (unit) ----------

def test_l1_distance_to_all_skips_the_query_itself():
    # Arrange: three embeddings of two numbers each
    embeddings = np.array([[0, 0], [1, 2], [3, 0]], dtype=np.float64)

    # Act: distances from embedding 0 to all
    distances = l1_to_all(embeddings, 0)

    # Assert: |1|+|2| = 3 and |3|+|0| = 3, and the query gets infinity so it is never its own match
    assert distances.tolist() == [math.inf, 3, 3]


def test_exact_frechet_search_is_not_affected_by_padding():
    # Arrange: the query and two trajectories of different lengths (the short one gets padded)
    query = np.array([[0, 0], [1, 0], [2, 0]], dtype=np.float64)
    same_length = [[0, 1], [1, 1], [2, 1]]   # 1 metre above the query
    short = [[0, 3], [2, 3]]                 # 2 points, 3 metres above
    P, L = pad_all([np.array(same_length, dtype=np.float64), np.array(short, dtype=np.float64)])

    # Act
    distances = exact_one_to_all(query, P, L)

    # Assert: 1 for the parallel line; for the short one the middle point (1,0) is sqrt(10) from both its points
    assert distances == pytest.approx([1, math.sqrt(10)])


def test_split_of_names_the_part_of_the_dataset_a_trajectory_is_in():
    # Arrange: 20000 trajectories, so the training slice starts at int(0.7 * 20000) = 14000
    n = 20000

    # Act + Assert
    assert split_of(0, n).startswith("not used")
    assert split_of(14000, n).startswith("train")
    assert split_of(21000, n).startswith("eval")
    assert split_of(22000, n).startswith("test")


# ---------- metrics (unit) ----------

def test_perfect_embeddings_give_hr10_of_1():
    # Arrange
    embeddings, exact = ranked_embeddings()

    # Act
    result = evaluate(embeddings, [0], exact)

    # Assert: the embedding top-10 is exactly the true top-10
    assert result["hr10"] == 1.0


def test_one_neighbour_in_the_wrong_place_lowers_hr10_but_not_r10_at_50():
    # Arrange: swap trajectory 10 (a true top-10 neighbour) and trajectory 11 in the embedding ranking
    embeddings, exact = ranked_embeddings()
    embeddings[[10, 11]] = embeddings[[11, 10]]

    # Act
    result = evaluate(embeddings, [0], exact)

    # Assert: 9 of the true top-10 are in the embedding top-10, all 10 are in the top-50
    assert result["hr10"] == 0.9
    assert result["recall"]["50"] == 1.0


# ---------- search in the database (integration) ----------

def test_saved_embeddings_load_back_in_trajectory_order(conn):
    # Arrange: a dataset with 3 trajectories and one embedding each
    conn.execute("INSERT INTO data.dataset (name, n, merc_range) VALUES ('test_search', 3, '{0,1,0,1}')")
    for idx in range(3):
        conn.execute("""INSERT INTO data.trajectory (dataset, idx, split, n_points, geom)
                        VALUES ('test_search', %s, 'test', 2, ST_GeomFromText('LINESTRING(0 0, 1 1)', 3857))""",
                     (idx,))
    saved = np.array([[0, 0], [1, 0], [5, 0]], dtype=np.float32)
    try:
        # Act
        db.save_embeddings("test_search", "test_model", saved)
        loaded, model = db.load_embeddings("test_search")

        # Assert
        assert model == "test_model"
        assert np.array_equal(loaded, saved)
    finally:
        conn.execute("DELETE FROM data.dataset WHERE name = 'test_search'")


def test_sql_search_returns_the_nearest_embeddings_without_the_query(conn):
    # Arrange: 4 trajectories with embeddings at 0, 1, 5 and 2 on a line
    conn.execute("INSERT INTO data.dataset (name, n, merc_range) VALUES ('test_search', 4, '{0,1,0,1}')")
    for idx in range(4):
        conn.execute("""INSERT INTO data.trajectory (dataset, idx, split, n_points, geom)
                        VALUES ('test_search', %s, 'test', 2, ST_GeomFromText('LINESTRING(0 0, 1 1)', 3857))""",
                     (idx,))
    try:
        db.save_embeddings("test_search", "test_model", np.array([[0], [1], [5], [2]], dtype=np.float32))

        # Act: the 2 most similar trajectories to trajectory 0
        rows = conn.execute("SELECT idx FROM trajcl.similar('test_search', 0, 2)").fetchall()

        # Assert: trajectory 1 (distance 1) then trajectory 3 (distance 2); 0 itself is left out
        assert [row[0] for row in rows] == [1, 3]
    finally:
        conn.execute("DELETE FROM data.dataset WHERE name = 'test_search'")
