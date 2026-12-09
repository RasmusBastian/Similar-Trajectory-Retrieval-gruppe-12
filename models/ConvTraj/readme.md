# Revisiting CNNs for Trajectory Similarity Learning (VLDB 2025)

The code officially implements the ConvTraj algorithm for trajectory distance computation approximation.

## datasets
The overall dataset and groundtruth can be found https://huggingface.co/datasets/Airchang/SDD

The Geolife dataset and groundtruth can be found https://drive.google.com/file/d/1mVQgXcXoCuICZFF5N3ySaz0fwGclQO-P/view?usp=drive_link.

The Porto dataset and groundtruth can be found https://drive.google.com/file/d/1s_XGg0hq-eOqGgohHfpEqOW65_W2uuS7/view?usp=sharing (Due to disk space limitations, only the DTW distance is included in this link. If you want to get other distance groundtruth, please contact me.)

The TrajCl-Porto dataset can be found https://drive.google.com/file/d/1SZJEBF3PUi8EAlx20l_0-jYTR0ksfJjw/view?usp=sharing

## Contributors

- Zhihao Chang: changzhihao@zju.edu.cn



## Reference
If you want to use this code, please cite:
```
@misc{chang2024revisiting,
      title={Revisiting CNNs for Trajectory Similarity Learning}, 
      author={Zhihao Chang and Linzhu Yu and Huan Li and Sai Wu and Gang Chen and Dongxiang Zhang},
      year={2024},
      eprint={2405.19761},
      archivePrefix={arXiv},
      primaryClass={cs.AI}
}
```

## Local changes in this project

Copied from upstream commit `dd4f1f1` (May 2025). Upstream has no license file and no requirements file.
Setup (Python 3.10–3.12; Python 3.13+ has no torch 2.5 wheels):

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python smoke_test.py    # synthetic data, checks that everything runs (~30 s)
```

### Training on Beijing

Uses the same trajectories, splits and ground truth (Frechet, Hausdorff or DTW) as TSMini and TrajCL, read straight
from the project database's shared `data` schema (`data.trajectory`, `data.ground_truth`). Everything ConvTraj makes is
kept in its own `convtraj` schema (`database/db/init/05_convtraj.sql`, helpers in `tools/db.py`). Start the database
and restore the team's dump first (see the root README).

```bash
.venv/bin/python train_pipeline.py --dataset beijing                       # prepare -> train (200 epochs) -> embed
.venv/bin/python train_pipeline.py --dataset beijing --from train --epochs 50
.venv/bin/python train_pipeline.py --dataset beijing --measure hausdorff   # or dtw; or run_measures.py for both
```

Or step by step:

```bash
.venv/bin/python prepare.py --dataset beijing      # convtraj.input_row, a few seconds
.venv/bin/python train.py --dataset beijing_20200 --train_flag beijing_20200_frechet --dist_type frechet     --epoch_num 200 --test_epoch 200 --root_write_path exp/beijing_20200
.venv/bin/python embed.py --dataset beijing        # HR@5/HR@20/R5@20, embeddings -> convtraj.embedding
```

| Step | Reads | Writes |
|---|---|---|
| `prepare.py` | `data.trajectory` (split column) | `convtraj.input_row` |
| `train.py --dataset` | `convtraj.input_row`, `data.trajectory`, `data.ground_truth` (train split of `--dist_type`) | model in `convtraj.file` `exp/<run>/model/<flag>`; embeddings in `exp/<run>/feature_dir/` (local scratch) |
| `embed.py` | `exp/<run>/feature_dir/`, `convtraj.input_row`, `data.ground_truth` (test split) | `convtraj.embedding` model `<prefix>_<measure>`, `convtraj.file` `exp/<run>/metrics.json` |

`<run>` is `beijing_20200` for Frechet and `beijing_20200_<measure>` otherwise. The pipelines keep the training
output in `convtraj.training_log`. Search the stored embeddings in SQL with
`SELECT * FROM convtraj.similar('beijing_20200', 42953, 10, 'beijing_20200_frechet');`.

How the data maps onto ConvTraj (details in `prepare.py` and `tools/db.py`):

- train = data split `train` (7000), query = data split `test` (2000), base = all others; this order is
  `convtraj.input_row`, and train/query are in the same order as the rows of `data.ground_truth`.
- Coordinates go from TSMini's Web-Mercator metres back to lon/lat, because ConvTraj's grid is in degrees (0.002° cells).
- Distances are divided by `max_distance` (float32), like TSMini does. The inputs are bit-identical to the files the
  earlier, file-based version of `prepare.py` wrote (checked for all three measures on 4/12-2026).
- `embed.py` evaluates on the 2000 test trajectories with the same `hitting_ratio` as TSMini and TrajCL,
  so the numbers are directly comparable. Embeddings are compared with L2 (TrajCL uses L1).
- `convtraj.embedding` has idx = `data.trajectory.idx`.
- `smoke_test.py` needs no database: it writes synthetic input files with `prepare.build()` and runs `train.py`
  with `--root_read_path`, upstream's file-based way.

### Results trained elsewhere: import_exp.py

Runs trained with the earlier, file-based scripts (an `exp/` folder) are checked against the database and imported
into the `convtraj` schema with `import_exp.py`:

```bash
.venv/bin/python import_exp.py --exp /path/to/exp --check-only --verify-model   # check only
.venv/bin/python import_exp.py --exp /path/to/exp                               # check and import
```

It recomputes every run's HR@5/HR@20/R5@20 from its embeddings and the test ground truth in `data.ground_truth` and
compares them with the run's `metrics.json`; `--verify-model` also reruns each model on the input `train.py --dataset`
reads from the database. Passing runs go to `convtraj.file` (model, metrics, config), the full models' embeddings to
`convtraj.embedding`, and `exp/log/*.log` to `convtraj.training_log`.

The team's Beijing runs (trained by Jesper on a GPU, imported 4/12-2026; 200 epochs, last epoch, seed 666):

| Run | Measure | Train trajectories | HR@5 | HR@20 | R5@20 |
|---|---|---:|---:|---:|---:|
| `beijing_20200` | Fréchet | 7000 | 0.7480 | 0.7963 | 0.9911 |
| `beijing_20200_hausdorff` | Hausdorff | 7000 | 0.7288 | 0.7973 | 0.9889 |
| `beijing_20200_dtw` | DTW | 7000 | 0.7090 | 0.8131 | 0.9823 |
| `beijing_20200_frac20` … `frac100` | Fréchet | 1400 … 7000 | see `../results/beijing_20200/convtraj_fraction_experiment.csv` | | |

### Differences from upstream

- `train.py`: falls back to Apple MPS or CPU instead of exiting without CUDA.
- `tools/function.py`: `set_dataset` reads split sizes from `meta.json`; `initialize_model` uses ConvTraj for any
  dataset folder (upstream only matched its own folder names).
- `train.py`: `--dataset` reads the input from the database (`tools/db.py`) instead of `--root_read_path`, and keeps
  the trained model in `convtraj.file`.
- `tools/pre_rep.py`: `image_encode` returns one float32 array instead of nested Python lists (same values,
  far less memory; Beijing's grid is ~175 x 140 cells per trajectory).
- `mynn/Traj_KNN.py`: checkpoints load with `map_location`; `data_prepare` also takes the train matrix itself instead
  of a path; the query x base test matrix is optional (it is never used in training); `extract_feature_from_path` no longer crashes on fewer than 10,240 trajectories.
- `config/new_config.py`: creates nested output folders.
- Added `prepare.py`, `embed.py`, `train_pipeline.py`, `run_measures.py`, `run_fraction_experiment.py`,
  `import_exp.py`, `tools/db.py`, `smoke_test.py`, `requirements.txt`.

### Possible future change: pick the best epoch on the eval split

Not done yet (noted 23/11-2026). Upstream ConvTraj trains a fixed number of epochs and keeps the model from the
last epoch (`mynn/Traj_KNN.py`, saved every `--test_epoch`). TSMini and TrajCL instead evaluate on the 1000-trajectory
eval split after every epoch, keep the epoch with the best HR (`*_best.pt`) and stop early when it stops improving
(`task/trajsimi.py` in both, as in their upstream code). So ConvTraj is currently at a small disadvantage in the comparison.

To make it equal: add the eval split to `prepare.py` (with its ground truth from `data.ground_truth`), evaluate HR@5 with
`embed.hitting_ratio` after each epoch in `NeuTrajTrainer.train`, and save only when it improves. Trade-off: the
comparison becomes fairer, but ConvTraj is then no longer run exactly as its authors did, so list it under
"Differences from upstream" if it is added.

Beijing results without this change (200 epochs, last epoch): HR@5 0.747, HR@20 0.796, R5@20 0.992.
