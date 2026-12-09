-- ConvTraj (CNN-based trajectory similarity learning) input layout, trained models and outputs.
-- Single-schema version of database/db/init/05_convtraj.sql (the local "convtraj" schema);
-- every table is prefixed convtraj_.

-- Input: ConvTraj trains on one list ordered train | query | base. This maps row k of that
-- list to a trajectory (written by prepare.py from the trajectory table's splits).
CREATE TABLE IF NOT EXISTS similar_trajectory_retrieval_group12.convtraj_input_row (
    dataset TEXT NOT NULL REFERENCES similar_trajectory_retrieval_group12.dataset ON DELETE CASCADE,
    row     INT NOT NULL,
    idx     INT NOT NULL,
    role    TEXT NOT NULL CHECK (role IN ('train', 'query', 'base')),
    PRIMARY KEY (dataset, row),
    UNIQUE (dataset, idx),
    FOREIGN KEY (dataset, idx) REFERENCES similar_trajectory_retrieval_group12.trajectory ON DELETE CASCADE
);

-- Output: 128-dimensional embedding of every trajectory (embed.py), for the normal model of each measure.
-- The Euclidean (L2) distance between two embeddings approximates the measure / max_distance.
CREATE TABLE IF NOT EXISTS similar_trajectory_retrieval_group12.convtraj_embedding (
    dataset   TEXT NOT NULL,
    model     TEXT NOT NULL,                     -- run name, e.g. beijing_20200_frechet
    idx       INT NOT NULL,
    embedding REAL[] NOT NULL,
    PRIMARY KEY (dataset, model, idx),
    FOREIGN KEY (dataset, idx) REFERENCES similar_trajectory_retrieval_group12.trajectory ON DELETE CASCADE
);

-- Output: training logs (train_pipeline.py, run_measures.py, run_fraction_experiment.py)
CREATE TABLE IF NOT EXISTS similar_trajectory_retrieval_group12.convtraj_training_log (
    file_name TEXT PRIMARY KEY,
    content   TEXT NOT NULL
);

-- Output: trained models and test scores, path relative to models/ConvTraj/.
CREATE TABLE IF NOT EXISTS similar_trajectory_retrieval_group12.convtraj_file (
    path        TEXT PRIMARY KEY,
    size        BIGINT NOT NULL,
    imported_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    content     BYTEA NOT NULL
);

-- Top-k most similar trajectories to trajectory p_idx by embedding L2 distance.
-- Example: SELECT * FROM similar_trajectory_retrieval_group12.convtraj_similar('beijing_20200', 42953);
CREATE OR REPLACE FUNCTION similar_trajectory_retrieval_group12.convtraj_similar(
    p_dataset TEXT, p_idx INT, k INT DEFAULT 10, p_model TEXT DEFAULT NULL)
RETURNS TABLE (rank BIGINT, idx INT, l2_distance REAL, geom_wgs84 geometry)
LANGUAGE sql STABLE AS $$
    WITH q AS (
        SELECT model, embedding FROM similar_trajectory_retrieval_group12.convtraj_embedding
        WHERE dataset = p_dataset AND idx = p_idx AND (p_model IS NULL OR model = p_model)
        ORDER BY model <> p_dataset || '_frechet', model LIMIT 1   -- default: the Frechet model
    ), d AS (
        SELECT e.idx,
               sqrt((SELECT sum((a - b) * (a - b)) FROM unnest(e.embedding, q.embedding) AS u(a, b)))::REAL AS l2
        FROM similar_trajectory_retrieval_group12.convtraj_embedding e JOIN q ON e.model = q.model
        WHERE e.dataset = p_dataset AND e.idx <> p_idx
        ORDER BY l2 LIMIT k
    )
    SELECT row_number() OVER (ORDER BY d.l2), d.idx, d.l2, t.geom_wgs84
    FROM d JOIN similar_trajectory_retrieval_group12.trajectory t ON t.dataset = p_dataset AND t.idx = d.idx
    ORDER BY d.l2
$$;
