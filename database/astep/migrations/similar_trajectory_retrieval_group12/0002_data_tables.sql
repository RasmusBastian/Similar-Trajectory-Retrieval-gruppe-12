-- Shared trajectory data and ground truth, used by all model implementations.
-- Single-schema version of database/db/init/02_data.sql (the local "data" schema).
-- PostGIS is already installed by the shared database's apply_migrations.py.

CREATE TABLE IF NOT EXISTS similar_trajectory_retrieval_group12.dataset (
    name       TEXT PRIMARY KEY,
    n          INT NOT NULL,
    merc_range DOUBLE PRECISION[] NOT NULL,
    source     TEXT
);

CREATE TABLE IF NOT EXISTS similar_trajectory_retrieval_group12.trajectory (
    dataset        TEXT NOT NULL REFERENCES similar_trajectory_retrieval_group12.dataset ON DELETE CASCADE,
    idx            INT NOT NULL,
    split          TEXT NOT NULL CHECK (split IN ('train', 'eval', 'test', 'unused')),
    n_points       INT NOT NULL,
    geom           geometry(LineString, 3857) NOT NULL,
    geom_wgs84     geometry(LineString, 4326) GENERATED ALWAYS AS (ST_Transform(geom, 4326)) STORED,
    PRIMARY KEY (dataset, idx)
);
CREATE INDEX IF NOT EXISTS trajectory_geom_wgs84_idx
    ON similar_trajectory_retrieval_group12.trajectory USING gist (geom_wgs84);

CREATE TABLE IF NOT EXISTS similar_trajectory_retrieval_group12.ground_truth_set (
    dataset      TEXT NOT NULL REFERENCES similar_trajectory_retrieval_group12.dataset ON DELETE CASCADE,
    measure      TEXT NOT NULL,
    max_distance DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (dataset, measure)
);

CREATE TABLE IF NOT EXISTS similar_trajectory_retrieval_group12.ground_truth (
    dataset   TEXT NOT NULL,
    measure   TEXT NOT NULL,
    split     TEXT NOT NULL CHECK (split IN ('train', 'eval', 'test')),
    row       INT NOT NULL,
    idx       INT NOT NULL,
    distances REAL[] NOT NULL,
    PRIMARY KEY (dataset, measure, split, row),
    FOREIGN KEY (dataset, measure) REFERENCES similar_trajectory_retrieval_group12.ground_truth_set ON DELETE CASCADE,
    FOREIGN KEY (dataset, idx) REFERENCES similar_trajectory_retrieval_group12.trajectory
);
