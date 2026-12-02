# TrajCL: Contrastive Trajectory Similarity Learning with Dual-Feature Attention

------------------------------------------

Author's note in 2025:

If you're working on a graduation project or trying to compare a SOTA trajectory similarity method in a paper, I recommend checking out my latest work, [TSMini](https://github.com/changyanchuan/TSMini). It's not only methodologically simpler, but I also refactored a lot of the code in this repo, so it runs much faster with lower memory overall.

The experimental results are very strong — honestly better than many existing methods. With little luck, the paper just hasn’t been accepted yet. Thank you.

------------------------------------------


This is a pytorch implementation of the [TrajCL paper](https://arxiv.org/pdf/2210.05155.pdf):

```
@inproceedings{chang2023contrastive,
  title={Contrastive Trajectory Similarity Learning with Dual-Feature Attention},
  author={Chang, Yanchuan and Qi, Jianzhong and Liang, Yuxuan and Tanin, Egemen},
  booktitle={2023 IEEE 39th International Conference on Data Engineering (ICDE)},
  pages={2933--2945},
  year={2023},
  organization={IEEE}
}
```


## Contact
Email changyanchuan@gmail.com if you have any queries.

## Use in this project

Copied from upstream commit `fbc98f5`. This project uses one dataset, Beijing (`beijing_20200`), and TrajCL reads
and writes **only the project database** (PostgreSQL/PostGIS from `docker compose up -d db`), never local files.
All database access is in `utils/db.py`:

| What | Where |
|---|---|
| trajectories, Frechet ground truth (shared with TSMini) | `data.dataset`, `data.trajectory`, `data.ground_truth` |
| robustness test sets | `trajcl.test_trajectory` |
| cell space, node2vec cell embeddings, all checkpoints | `trajcl.file` (keys like `data/beijing_20200_cell100_cellspace.pkl`, `exp/snapshots/beijing_20200_TrajCL_best.pt`) |
| one embedding per trajectory | `trajcl.embedding` |
| training logs | `trajcl.training_log` |

The connection defaults to `localhost:5433`, database `trajectories`, user/password `str`; override `PGHOST`,
`PGPORT`, `PGUSER`, `PGPASSWORD` or `PGDATABASE` if yours differs. This setup targets WSL/Linux on CPU, with Python 3.11:

```bash
uv venv --python 3.11 --prompt TrajCL .venv
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements.txt
.venv/bin/python smoke_test.py    # synthetic data in the database (dataset 'smoke_test', removed afterwards)
```

### Training on Beijing

Restore the team's database dump first (see the root README), then:

```bash
python train_pipeline.py --dataset beijing                 # run every step that is not in the database yet
python train_pipeline.py --dataset beijing --from finetune # redo fine-tuning and embedding
```

| Step | Script | Output |
|---|---|---|
| prepare | `prepare_beijing.py` | `trajcl.test_trajectory` |
| node2vec | `prepare_beijing.py --node2vec` | cell space and cell embeddings in `trajcl.file` |
| pretrain | `train.py --dataset beijing` | `exp/snapshots/beijing_20200_TrajCL_best.pt` in `trajcl.file` |
| finetune | `train_trajsimi.py --dataset beijing --trajsimi_measure_fn_name frechet` | `exp/snapshots/beijing_20200_trajsimi_TrajCL_frechet_best.pt` in `trajcl.file` |
| embed | `embed.py --dataset beijing --trajsimi_measure_fn_name frechet` | `trajcl.embedding` |

A step is skipped when its output is already in the database, so nothing is trained twice. Fine-tuning uses
`--trajsimi_measure_fn_name frechet`, as the default in `config.py` is EDwP.

From PowerShell in the repository root, compare TrajCL's embedding search with exact Frechet search for Beijing trajectory 210:

```powershell
python models/scripts/query_models.py --model trajcl --idx 210
```

Replace `210` with an existing trajectory index (`0`–`49933`). Use `--k` to change the number of displayed matches or `--rerank` to change the exact reranking candidate count.

`search.py` does the same search in Python, with plots (reads `data.trajectory`, `trajcl.embedding` and the pipeline
logs in `trajcl.training_log`; the png files go where `--plot` / `--grid` say):

```bash
python search.py query --idx 5 --k 10 --plot q.png --grid g.png
python search.py eval --nq 100 --plot eval.png
python search.py curves --plot curves.png
```

### Training-set size experiment

`run_fraction_experiment.py` fine-tunes the pre-trained model on 20/40/60/80/100% of the 7,000 training
trajectories (`train_trajsimi.py --trajsimi_train_frac`, same eval/test sets and batches per epoch). Each model is
saved as `..._best_frac<pct>.pt` in `trajcl.file` and each run's output in `trajcl.training_log`
(`fraction_<prefix>_<pct>pct.log`); the scores go to `../results/<prefix>/trajcl_fraction_experiment.csv`.
Fractions already in that file are skipped.

### Differences from upstream

Changes that can affect results:

- `model/dual_attention.py`: `repeat` is now `repeat_interleave`. Upstream gave attention heads the spatial masks of other trajectories in the batch, so embeddings depended on batching.
- `model/node2vec_.py`, `utils/preprocessing.py`: `init_cellspace` can start walks only from cells that trajectories visit, which Beijing uses. Walks can still enter unvisited cells, so those cells get some training too.
- `utils/data_loader.py`: pre-training uses at most the first 70% of trajectories, so small datasets don't train on the eval and test slices.
- `requirements.txt`: torch 2.1.1 and current libraries replace Python 3.7 and torch 1.8.1.

Compatibility and speed, with no intended effect on results:

- `model/moco.py`: removed a hard-coded `.cuda()`.
- `utils/tool_funcs.py`: NVIDIA monitoring is optional.
- `model/node2vec_.py`: saved cell embeddings are detached from autograd.
- `model/trajcl.py`: removed `set_detect_anomaly`, which made batches about 8 times slower. `test()` sets database sizes as fractions of the database.
- `utils/preprocessing.py` (renamed from upstream's dataset-specific script), without its raw-CSV cleaning and file-based ground truth: `traj_dist` is optional, `iteritems` is now `items`, and a `num_cores` crash is fixed.
- `config.py`: `beijing` is the only dataset; file paths are keys in `trajcl.file`.
- All file reads and writes go through `utils/db.py` (the project database). Node2vec stores its best model once at the end instead of after every better epoch.
- Added `prepare_beijing.py`, `train_pipeline.py` and `smoke_test.py`.
