# Tests for the data preparation: coordinate conversion, the three ground-truth distance measures
# (prepare_data.py, also used by models/scripts/compute_ground_truth.py), the route builder in
# export_beijing.py, and the shared data schema in the database (database/db/init/02_data.sql).
# Run from models/TSMini/:   python -m pytest
# The database tests need the database running: docker compose up -d db
#
# Every test has three parts: Arrange (prepare the input), Act (run the code), Assert (check the result).

import math

import numpy as np
import psycopg
import pytest

from export_beijing import route_nodes
from prepare_data import dtw, frechet, hausdorff, lonlat_to_merc, make_matrix_fn, simi_matrix
from utils import db


def points(*xy):
    """A trajectory as the distance functions want it: a float array of shape (len, 2)."""
    return np.array(xy, dtype=np.float64)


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


# ---------- coordinate conversion ----------

def test_lonlat_to_merc_puts_0_0_at_origin_and_180_degrees_at_half_the_earth():
    # Arrange: the Web-Mercator x of longitude 180 is half the earth's circumference (pi * radius)
    half_circumference = math.pi * 6378137.0

    # Act
    origin = lonlat_to_merc(0, 0)
    east_edge = lonlat_to_merc(180, 0)

    # Assert (abs=1e-6: allow a micrometre of floating-point rounding)
    assert origin == pytest.approx((0, 0), abs=1e-6)
    assert east_edge == pytest.approx((half_circumference, 0), abs=1e-6)


# ---------- distance measures ----------

def test_frechet_of_two_parallel_lines_is_the_gap_between_them():
    # Arrange: two lines of 3 points, 1 metre apart
    a = points([0, 0], [1, 0], [2, 0])
    b = points([0, 1], [1, 1], [2, 1])

    # Act
    distance = frechet(a, len(a), b, len(b))

    # Assert: Frechet is the largest gap when walking both lines together
    assert distance == pytest.approx(1.0)


def test_dtw_of_two_parallel_lines_adds_up_the_gap_at_every_point():
    # Arrange: the same two lines as above
    a = points([0, 0], [1, 0], [2, 0])
    b = points([0, 1], [1, 1], [2, 1])

    # Act
    distance = dtw(a, len(a), b, len(b))

    # Assert: DTW sums the gaps, 1 + 1 + 1
    assert distance == pytest.approx(3.0)


def test_hausdorff_finds_the_point_furthest_from_the_other_trajectory():
    # Arrange: a goes from (0,0) to (10,0), b is only the point (0,0)
    a = points([0, 0], [10, 0])
    b = points([0, 0])

    # Act
    distance = hausdorff(a, len(a), b, len(b))

    # Assert: the point (10,0) is 10 metres from everything in b
    assert distance == pytest.approx(10.0)


def test_distance_matrix_holds_every_pair_once_above_the_diagonal():
    # Arrange: three horizontal lines at y = 0, 1 and 3
    trajs = [points([0, y], [1, y], [2, y]) for y in (0, 1, 3)]
    upper_matrix = make_matrix_fn(frechet)

    # Act
    matrix = simi_matrix(upper_matrix, trajs, "test")

    # Assert: the gaps 1, 3 and 2 sit above the diagonal, zeros on and below it
    assert np.allclose(matrix, [[0, 1, 3],
                                [0, 0, 2],
                                [0, 0, 0]])


# ---------- route builder (export_beijing.py) ----------

def test_route_nodes_joins_edges_into_one_node_list_without_repeats():
    # Arrange: edge 1 goes 10->20, edge 2 goes 20->30, edge 3 goes 40->50 (a gap after edge 2)
    edges = {1: (10, 20), 2: (20, 30), 3: (40, 50)}
    road_points = [[1], [2], [3]]  # each road point starts with the edge id

    # Act
    nodes = route_nodes(road_points, edges)

    # Assert: the shared node 20 appears once, and both ends around the gap are kept
    assert nodes == [10, 20, 30, 40, 50]


# ---------- database schema (integration) ----------

def test_a_trajectory_with_an_unknown_split_is_rejected(conn):
    # Arrange: a dataset to put the trajectory in
    conn.execute("INSERT INTO data.dataset (name, n, merc_range) VALUES ('test_schema', 1, '{0,1,0,1}')")
    try:
        # Act + Assert: 'validation' is not one of train/eval/test/unused, so the database refuses it
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute("""INSERT INTO data.trajectory (dataset, idx, split, n_points, geom)
                            VALUES ('test_schema', 0, 'validation', 2,
                                    ST_GeomFromText('LINESTRING(0 0, 1 1)', 3857))""")
    finally:
        conn.execute("DELETE FROM data.dataset WHERE name = 'test_schema'")


def test_deleting_a_dataset_also_deletes_its_trajectories(conn):
    # Arrange: a dataset with one trajectory
    conn.execute("INSERT INTO data.dataset (name, n, merc_range) VALUES ('test_schema', 1, '{0,1,0,1}')")
    conn.execute("""INSERT INTO data.trajectory (dataset, idx, split, n_points, geom)
                    VALUES ('test_schema', 0, 'train', 2, ST_GeomFromText('LINESTRING(0 0, 1 1)', 3857))""")

    # Act
    conn.execute("DELETE FROM data.dataset WHERE name = 'test_schema'")

    # Assert
    left = conn.execute("SELECT count(*) FROM data.trajectory WHERE dataset = 'test_schema'").fetchone()[0]
    assert left == 0
