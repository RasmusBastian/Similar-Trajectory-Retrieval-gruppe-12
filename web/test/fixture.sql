INSERT INTO data.dataset (name, n, merc_range, source)
VALUES ('beijing_20200', 14, ARRAY[]::DOUBLE PRECISION[], 'CI test fixture');

INSERT INTO data.trajectory (dataset, idx, split, n_points, geom)
SELECT
    'beijing_20200',
    idx,
    CASE
        WHEN idx = 0 THEN 'unused'
        WHEN idx = 13 THEN 'train'
        ELSE 'test'
    END,
    2,
    ST_Transform(
        ST_MakeLine(
            ST_SetSRID(ST_MakePoint(116.4 + idx::DOUBLE PRECISION * 0.001, 39.9), 4326),
            ST_SetSRID(ST_MakePoint(116.401 + idx::DOUBLE PRECISION * 0.001, 39.901), 4326)
        ),
        3857
    )
FROM generate_series(0, 13) AS trajectories(idx);

INSERT INTO data.ground_truth_set (dataset, measure, max_distance)
SELECT 'beijing_20200', measure, 1
FROM unnest(ARRAY['frechet', 'hausdorff', 'dtw']) AS measures(measure);

INSERT INTO data.ground_truth (dataset, measure, split, row, idx, distances)
SELECT
    'beijing_20200',
    measure,
    'test',
    row_num,
    row_num + 1,
    ARRAY(
        SELECT (abs(row_num - candidate_row) + 1)::REAL
        FROM generate_series(0, 11) AS candidates(candidate_row)
        ORDER BY candidate_row
    )
FROM unnest(ARRAY['frechet', 'hausdorff', 'dtw']) AS measures(measure)
CROSS JOIN generate_series(0, 11) AS rows(row_num);

INSERT INTO data.ground_truth (dataset, measure, split, row, idx, distances)
SELECT 'beijing_20200', measure, 'train', 0, 13, ARRAY[0::REAL]
FROM unnest(ARRAY['frechet', 'hausdorff', 'dtw']) AS measures(measure);

INSERT INTO tsmini.embedding (dataset, model, idx, embedding)
SELECT 'beijing_20200', 'beijing_20200_trajsimi_TSMini_' || measure || '_best.pt',
       idx, ARRAY[idx::REAL, (idx * idx)::REAL]
FROM unnest(ARRAY['frechet', 'hausdorff', 'dtw']) AS measures(measure)
CROSS JOIN generate_series(1, 12) AS trajectories(idx);

INSERT INTO trajcl.embedding (dataset, model, idx, embedding)
SELECT 'beijing_20200', 'beijing_20200_trajsimi_TrajCL_' || measure || '_best.pt',
       idx, ARRAY[idx::REAL, (idx * idx)::REAL]
FROM unnest(ARRAY['frechet', 'hausdorff', 'dtw']) AS measures(measure)
CROSS JOIN generate_series(1, 12) AS trajectories(idx);

INSERT INTO convtraj.embedding (dataset, model, idx, embedding)
SELECT 'beijing_20200', 'beijing_20200_' || measure,
       idx, ARRAY[idx::REAL, (idx * idx)::REAL]
FROM unnest(ARRAY['frechet', 'hausdorff', 'dtw']) AS measures(measure)
CROSS JOIN generate_series(1, 12) AS trajectories(idx);
