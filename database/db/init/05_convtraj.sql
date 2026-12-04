-- ConvTraj (CNN-based trajectory similarity learning, see models/ConvTraj/): its input layout, trained models and outputs.
-- Written and read directly by ConvTraj's scripts (models/ConvTraj/tools/db.py); see models/ConvTraj/train_pipeline.py.
-- Keep it re-runnable (IF NOT EXISTS / OR REPLACE).
--
-- ConvTraj reads its trajectories and ground truth (every measure: frechet, hausdorff, dtw) from the shared data
-- schema, like TSMini and TrajCL. Nothing in data.* is copied here.

CREATE SCHEMA IF NOT EXISTS convtraj;

-- Input: ConvTraj trains on one list ordered train | query | base. This maps row k of that list to a trajectory
-- (written by prepare.py from data.trajectory's splits, read by train.py and embed.py):
--   train = data split 'train' (7000), query = data split 'test' (2000), base = every other trajectory.
-- The train and query rows are in the same order as the rows of data.ground_truth's 'train' and 'test' splits,
-- so ConvTraj uses the ground-truth matrices as they are stored.
CREATE TABLE IF NOT EXISTS convtraj.input_row (
    dataset TEXT NOT NULL REFERENCES data.dataset ON DELETE CASCADE,
    row     INT NOT NULL,
    idx     INT NOT NULL,
    role    TEXT NOT NULL CHECK (role IN ('train', 'query', 'base')),
    PRIMARY KEY (dataset, row),
    UNIQUE (dataset, idx),
    FOREIGN KEY (dataset, idx) REFERENCES data.trajectory ON DELETE CASCADE
);

-- Output: 128-dimensional embedding of every trajectory (embed.py), for the normal model of each measure.
-- The Euclidean (L2) distance between two embeddings approximates the measure / max_distance.
CREATE TABLE IF NOT EXISTS convtraj.embedding (
    dataset   TEXT NOT NULL,
    model     TEXT NOT NULL,                     -- run name, e.g. beijing_20200_frechet, beijing_20200_hausdorff
    idx       INT NOT NULL,
    embedding REAL[] NOT NULL,
    PRIMARY KEY (dataset, model, idx),
    FOREIGN KEY (dataset, idx) REFERENCES data.trajectory ON DELETE CASCADE
);

-- Output: training logs (train_pipeline.py, run_measures.py, run_fraction_experiment.py)
CREATE TABLE IF NOT EXISTS convtraj.training_log (
    file_name TEXT PRIMARY KEY,
    content   TEXT NOT NULL
);

-- Output: trained models and test scores, path relative to models/ConvTraj/:
--   exp/<run>/model/<train flag>   model state_dict after the last epoch (train.py)
--   exp/<run>/metrics.json         HR@5, HR@20, R5@20 on the 2000 test trajectories (embed.py)
CREATE TABLE IF NOT EXISTS convtraj.file (
    path        TEXT PRIMARY KEY,
    size        BIGINT NOT NULL,
    imported_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    content     BYTEA NOT NULL
);

-- Top-k most similar trajectories to trajectory p_idx by embedding L2 distance (what ConvTraj's triplet loss trains).
-- Example: SELECT * FROM convtraj.similar('beijing_20200', 42953);
--          SELECT * FROM convtraj.similar('beijing_20200', 42953, 10, 'beijing_20200_hausdorff');
CREATE OR REPLACE FUNCTION convtraj.similar(p_dataset TEXT, p_idx INT, k INT DEFAULT 10, p_model TEXT DEFAULT NULL)
RETURNS TABLE (rank BIGINT, idx INT, l2_distance REAL, geom_wgs84 geometry)
LANGUAGE sql STABLE AS $$
    WITH q AS (
        SELECT model, embedding FROM convtraj.embedding
        WHERE dataset = p_dataset AND idx = p_idx AND (p_model IS NULL OR model = p_model)
        ORDER BY model <> p_dataset || '_frechet', model LIMIT 1   -- default: the Frechet model
    ), d AS (
        SELECT e.idx,
               sqrt((SELECT sum((a - b) * (a - b)) FROM unnest(e.embedding, q.embedding) AS u(a, b)))::REAL AS l2
        FROM convtraj.embedding e JOIN q ON e.model = q.model
        WHERE e.dataset = p_dataset AND e.idx <> p_idx
        ORDER BY l2 LIMIT k
    )
    SELECT row_number() OVER (ORDER BY d.l2), d.idx, d.l2, t.geom_wgs84
    FROM d JOIN data.trajectory t ON t.dataset = p_dataset AND t.idx = d.idx
    ORDER BY d.l2
$$;
