-- Copies every row of the local 4-schema layout (data, tsmini, trajcl, convtraj) into the
-- single aSTEP schema similar_trajectory_retrieval_group12 (tables created by migrations/).
-- Run by database/scripts/export_astep.py; insertion order follows the foreign keys.

-- data schema
INSERT INTO similar_trajectory_retrieval_group12.dataset (name, n, merc_range, source)
    SELECT name, n, merc_range, source FROM data.dataset;
INSERT INTO similar_trajectory_retrieval_group12.trajectory (dataset, idx, split, n_points, geom)
    SELECT dataset, idx, split, n_points, geom FROM data.trajectory;
INSERT INTO similar_trajectory_retrieval_group12.ground_truth_set (dataset, measure, max_distance)
    SELECT dataset, measure, max_distance FROM data.ground_truth_set;
INSERT INTO similar_trajectory_retrieval_group12.ground_truth (dataset, measure, split, row, idx, distances)
    SELECT dataset, measure, split, row, idx, distances FROM data.ground_truth;

-- tsmini schema
INSERT INTO similar_trajectory_retrieval_group12.tsmini_embedding (dataset, model, idx, embedding)
    SELECT dataset, model, idx, embedding FROM tsmini.embedding;
INSERT INTO similar_trajectory_retrieval_group12.tsmini_training_log (file_name, content)
    SELECT file_name, content FROM tsmini.training_log;
INSERT INTO similar_trajectory_retrieval_group12.tsmini_file (path, size, content)
    SELECT path, size, content FROM tsmini.file;

-- trajcl schema
INSERT INTO similar_trajectory_retrieval_group12.trajcl_test_trajectory (dataset, variant, rate, role, idx, points)
    SELECT dataset, variant, rate, role, idx, points FROM trajcl.test_trajectory;
INSERT INTO similar_trajectory_retrieval_group12.trajcl_embedding (dataset, model, idx, embedding)
    SELECT dataset, model, idx, embedding FROM trajcl.embedding;
INSERT INTO similar_trajectory_retrieval_group12.trajcl_training_log (file_name, content)
    SELECT file_name, content FROM trajcl.training_log;
INSERT INTO similar_trajectory_retrieval_group12.trajcl_file (path, size, imported_at, content)
    SELECT path, size, imported_at, content FROM trajcl.file;

-- convtraj schema
INSERT INTO similar_trajectory_retrieval_group12.convtraj_input_row (dataset, row, idx, role)
    SELECT dataset, row, idx, role FROM convtraj.input_row;
INSERT INTO similar_trajectory_retrieval_group12.convtraj_embedding (dataset, model, idx, embedding)
    SELECT dataset, model, idx, embedding FROM convtraj.embedding;
INSERT INTO similar_trajectory_retrieval_group12.convtraj_training_log (file_name, content)
    SELECT file_name, content FROM convtraj.training_log;
INSERT INTO similar_trajectory_retrieval_group12.convtraj_file (path, size, imported_at, content)
    SELECT path, size, imported_at, content FROM convtraj.file;
