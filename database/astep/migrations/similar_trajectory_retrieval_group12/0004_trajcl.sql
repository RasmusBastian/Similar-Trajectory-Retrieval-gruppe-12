-- TrajCL (contrastive trajectory similarity learning) trained models and outputs.
-- Single-schema version of database/db/init/04_trajcl.sql (the local "trajcl" schema);
-- every table is prefixed trajcl_.

-- TrajCL's bundled robustness-test inputs, split into individual trajectory rows.
CREATE TABLE IF NOT EXISTS similar_trajectory_retrieval_group12.trajcl_test_trajectory (
    dataset TEXT NOT NULL REFERENCES similar_trajectory_retrieval_group12.dataset ON DELETE CASCADE,
    variant TEXT NOT NULL CHECK (variant IN ('raw', 'downsampling', 'distort')),
    rate    DOUBLE PRECISION NOT NULL DEFAULT 0,
    role    TEXT NOT NULL CHECK (role IN ('query', 'database')),
    idx     INT NOT NULL,
    points  DOUBLE PRECISION[][] NOT NULL,
    PRIMARY KEY (dataset, variant, rate, role, idx)
);

-- Output: embedding of every trajectory from a fine-tuned model (TrajCL/embed.py).
-- The L1 distance between two embeddings approximates the measure the model was fine-tuned on.
CREATE TABLE IF NOT EXISTS similar_trajectory_retrieval_group12.trajcl_embedding (
    dataset   TEXT NOT NULL,
    model     TEXT NOT NULL,                     -- checkpoint file name in trajcl_file
    idx       INT NOT NULL,
    embedding REAL[] NOT NULL,
    PRIMARY KEY (dataset, model, idx),
    FOREIGN KEY (dataset, idx) REFERENCES similar_trajectory_retrieval_group12.trajectory ON DELETE CASCADE
);

-- Output: training logs (train.py, train_trajsimi.py, train_pipeline.py)
CREATE TABLE IF NOT EXISTS similar_trajectory_retrieval_group12.trajcl_training_log (
    file_name TEXT PRIMARY KEY,
    content   TEXT NOT NULL
);

-- Output: everything that is expensive to recompute (cell spaces, node2vec embeddings,
-- pre-trained and fine-tuned models), path relative to models/TrajCL/.
CREATE TABLE IF NOT EXISTS similar_trajectory_retrieval_group12.trajcl_file (
    path        TEXT PRIMARY KEY,
    size        BIGINT NOT NULL,
    imported_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    content     BYTEA NOT NULL
);

-- Top-k most similar trajectories to trajectory p_idx by embedding L1 distance.
-- Example: SELECT * FROM similar_trajectory_retrieval_group12.trajcl_similar('beijing_20200', 5);
CREATE OR REPLACE FUNCTION similar_trajectory_retrieval_group12.trajcl_similar(
    p_dataset TEXT, p_idx INT, k INT DEFAULT 10, p_model TEXT DEFAULT NULL)
RETURNS TABLE (rank BIGINT, idx INT, l1_distance REAL, geom_wgs84 geometry)
LANGUAGE sql STABLE AS $$
    WITH q AS (
        SELECT model, embedding FROM similar_trajectory_retrieval_group12.trajcl_embedding
        WHERE dataset = p_dataset AND idx = p_idx AND (p_model IS NULL OR model = p_model)
        ORDER BY model LIMIT 1
    ), d AS (
        SELECT e.idx,
               (SELECT sum(abs(a - b)) FROM unnest(e.embedding, q.embedding) AS u(a, b))::REAL AS l1
        FROM similar_trajectory_retrieval_group12.trajcl_embedding e JOIN q ON e.model = q.model
        WHERE e.dataset = p_dataset AND e.idx <> p_idx
        ORDER BY l1 LIMIT k
    )
    SELECT row_number() OVER (ORDER BY d.l1), d.idx, d.l1, t.geom_wgs84
    FROM d JOIN similar_trajectory_retrieval_group12.trajectory t ON t.dataset = p_dataset AND t.idx = d.idx
    ORDER BY d.l1
$$;
