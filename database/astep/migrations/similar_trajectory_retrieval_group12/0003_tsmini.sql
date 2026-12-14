-- TSMini model outputs. Single-schema version of database/db/init/03_tsmini.sql
-- (the local "tsmini" schema); every table is prefixed tsmini_.

-- Output: 128-dimensional embedding of every trajectory (TSMini/search.py embed).
-- The L1 distance between two embeddings approximates the measure the model was trained on.
CREATE TABLE IF NOT EXISTS similar_trajectory_retrieval_group12.tsmini_embedding (
    dataset   TEXT NOT NULL,
    model     TEXT NOT NULL,                     -- checkpoint file name in tsmini_file
    idx       INT NOT NULL,
    embedding REAL[] NOT NULL,
    PRIMARY KEY (dataset, model, idx),
    FOREIGN KEY (dataset, idx) REFERENCES similar_trajectory_retrieval_group12.trajectory ON DELETE CASCADE
);

-- Output: training logs (train_trajsimi.py)
CREATE TABLE IF NOT EXISTS similar_trajectory_retrieval_group12.tsmini_training_log (
    file_name TEXT PRIMARY KEY,
    content   TEXT NOT NULL
);

-- Output: the trained model, key 'exp/snapshots/<dataset>_trajsimi_TSMini_<measure>_best.pt' (train_trajsimi.py).
CREATE TABLE IF NOT EXISTS similar_trajectory_retrieval_group12.tsmini_file (
    path    TEXT PRIMARY KEY,
    size    BIGINT NOT NULL,
    content BYTEA NOT NULL
);

-- Top-k most similar trajectories to trajectory p_idx by embedding L1 distance.
-- Example: SELECT * FROM similar_trajectory_retrieval_group12.tsmini_similar('beijing_20200', 5);
CREATE OR REPLACE FUNCTION similar_trajectory_retrieval_group12.tsmini_similar(
    p_dataset TEXT, p_idx INT, k INT DEFAULT 10, p_model TEXT DEFAULT NULL)
RETURNS TABLE (rank BIGINT, idx INT, l1_distance REAL, geom_wgs84 geometry)
LANGUAGE sql STABLE AS $$
    WITH q AS (
        SELECT model, embedding FROM similar_trajectory_retrieval_group12.tsmini_embedding
        WHERE dataset = p_dataset AND idx = p_idx AND (p_model IS NULL OR model = p_model)
        ORDER BY model LIMIT 1
    ), d AS (
        SELECT e.idx,
               (SELECT sum(abs(a - b)) FROM unnest(e.embedding, q.embedding) AS u(a, b))::REAL AS l1
        FROM similar_trajectory_retrieval_group12.tsmini_embedding e JOIN q ON e.model = q.model
        WHERE e.dataset = p_dataset AND e.idx <> p_idx
        ORDER BY l1 LIMIT k
    )
    SELECT row_number() OVER (ORDER BY d.l1), d.idx, d.l1, t.geom_wgs84
    FROM d JOIN similar_trajectory_retrieval_group12.trajectory t ON t.dataset = p_dataset AND t.idx = d.idx
    ORDER BY d.l1
$$;
