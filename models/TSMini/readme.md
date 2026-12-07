# TSMini - K Nearest Neighbor-Guided Trajectory Similarity Learning

The offcial pytorch implementation of TSMini.
```
@article{chang2025k,
  title={K Nearest Neighbor-Guided Trajectory Similarity Learning},
  author={Chang, Yanchuan and Cai, Xu and Jensen, Christian S and Qi, Jianzhong},
  journal={arXiv preprint arXiv:2502.00285},
  year={2025}
}
```

## Use in this project

This project uses one dataset, Beijing (`beijing_20200`). Training and search read it from the
project PostgreSQL/PostGIS database (`docker compose up -d db` and restore the team's dump, see the root README),
and write their results back to it, never to local files. Only the dataset-building scripts below use files.

Scripts, in the order the data flows:

| Script | What it does |
|---|---|
| `export_beijing.py` | Exports map-matched Beijing trajectories from the aSTEP database to `data/beijing_matching_result.csv`. |
| `prepare_data.py` | Turns that CSV into `data/beijing_20200.h5` and the Frechet ground truth `data/beijing_20200_traj_simi_dict_frechet.pkl`. |
| `import_to_db.py` | Loads those two files into the `data` schema (`docker compose run --rm --build tsmini-import`). |
| `train_trajsimi.py` | Trains TSMini on the 10,000-trajectory slice from `data.trajectory` / `data.ground_truth`; saves the best model in `tsmini.file` and the log in `tsmini.training_log`. |
| `search.py` | `embed` writes one vector per trajectory to `tsmini.embedding`; `query` / `eval` search them and compare with exact Frechet. |
| `run_fraction_experiment.py` | Trains on 20/40/60/80/100% of the training trajectories (`--trajsimi_train_frac`); models as `..._best_frac<pct>.pt` in `tsmini.file`, output in `tsmini.training_log`, scores in `../results/<prefix>/tsmini_fraction_experiment.csv`. |

```bash
pip install -r requirements.txt
python train_trajsimi.py --dataset beijing --trajsimi_measure_fn_name frechet --trajsimi_epoch 30   # training (not needed for search)
python search.py embed                       # embeddings of the model in tsmini.file
python search.py query --idx 5 --k 10        # most similar trajectories to #5
python search.py eval  --nq 200              # embedding search vs exact search
```

The connection defaults to `localhost:5433`, database `trajectories`, user/password `str`; override it with the
`PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD` and `PGDATABASE` environment variables. `patch_tsmini.py` holds the
edits made to the upstream code (the `beijing` dataset and optional NVIDIA monitoring).
