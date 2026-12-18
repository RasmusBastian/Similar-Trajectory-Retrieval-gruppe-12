# Similar Trajectory Retrieval (aSTEP, group 12)

Given a query trajectory, find the top-k most similar trajectories. We compare three learned models,
**TSMini**, **TrajCL** and **ConvTraj**, against exact distance measures (Fréchet, Hausdorff, DTW) on 49,934
map-matched taxi trajectories from Beijing.

## Try it

The demo and the shared database run on the aSTEP server. On the AAU network (or AAU VPN), open:

**<http://cs-astep02.srv.aau.dk/similar-trajectories/>**

Nothing has to be installed for this. The rest of this README is only needed to run the project on your own computer.

## Repository structure

| Folder | What it holds |
|---|---|
| `web/` | The demo: a Node.js server and a web page that show a model's top-k matches next to the ground truth on a map |
| `models/TSMini`, `models/TrajCL`, `models/ConvTraj` | The three models, adapted to read from and write to the database |
| `models/scripts/` | Ground truth, querying and comparison of the models |
| `models/results/` | Comparison results and plots |
| `database/` | Database schema (`db/init/*.sql`), the dump script, and the single-schema layout used on aSTEP's shared database (`astep/`) |
| `kubernetes/` | Deployment of the demo on the aSTEP server (`k8s/web.yaml`) |
| `models/mapmatching/` | Earlier experiment: FMM map matching |

## Run it locally

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/), [Node.js 22+](https://nodejs.org/) and
Python 3 (only for restoring the dump).

**1. Start the database** (PostgreSQL 17 + PostGIS on `localhost:5433`, user/password `str`, database `trajectories`):

```bash
docker compose up -d db
```

**2. Restore the data.** The data comes as one database dump of about 1.5 GB.
Which can be downloaded from here https://drive.google.com/drive/folders/1_5Q4qIzw_aeS8HECceUmjyPNy1MBkVhO?usp=sharing 
* Put the `.dump` file in `database/shared/` and run:

```bash
python database/scripts/database_dump.py restore database/shared/beijing_20200_<date>.dump
```

The dump holds everything: trajectories, ground truth, trained models, embeddings and training logs.

**3. Start the demo:**

```bash
cd web
npm install
npm start
```

Open <http://localhost:3000>.

Useful Docker commands: `docker compose down` stops the database (data is kept), `docker compose down -v` also
deletes the data. If port 5433 is taken, copy `.env.example` to `.env` and change `DB_PORT`. The demo and the models
connect to `localhost:5433` by default; set the `PGHOST`, `PGPORT`, `PGUSER`, `PGPASSWORD` and `PGDATABASE`
environment variables to use another database.

## The database

All data and results live in the database: the models read their input from it and write their models, embeddings and logs back to it.

| Schema | Tables | Holds |
|---|---|---|
| `data` | `dataset`, `trajectory` | The trajectories, split into train 7,000 / eval 1,000 / test 2,000 / unused. Shared by all models |
| | `ground_truth_set`, `ground_truth` | Exact distances between the trajectories of each split, for Fréchet, Hausdorff and DTW |
| `tsmini`, `trajcl`, `convtraj` | `file`, `embedding`, `training_log` | Each model's trained models, one embedding per trajectory, and training logs |
| | `trajcl.test_trajectory` | TrajCL's robustness test sets (downsampled and distorted trajectories) |
| | `convtraj.input_row` | The order ConvTraj reads the trajectories in (train, then query, then the rest) |

Each model is trained once per measure (Fréchet, Hausdorff and DTW), and each model schema has a search function.
For example, the 10 trajectories most similar to trajectory 5 with the TSMini model trained on Fréchet:

```sql
SELECT * FROM tsmini.similar('beijing_20200', 5, 10, 'beijing_20200_trajsimi_TSMini_frechet_best.pt');
```

Always give the model name (the last argument): without it, TSMini and TrajCL pick the first model alphabetically,
which is the DTW model. Open a SQL prompt with `docker compose exec db psql -U str -d trajectories`, or use any
PostgreSQL client on `localhost:5433`.

TSMini and TrajCL compare embeddings with L1 distance, and ConvTraj with L2, because that is what each model was trained with.

## The models (optional)

The models are already trained and stored in the dump, so this is only needed to train again.
Each model has its own Python environment (Python 3.11):

```bash
cd models/TrajCL                       # or TSMini, ConvTraj
python -m venv .venv
.venv/Scripts/activate                 # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

| Model | Paper | Train | Embeddings |
|---|---|---|---|
| TSMini | [Chang et al., 2025](https://arxiv.org/abs/2502.00285) | `python train_trajsimi.py --dataset beijing --trajsimi_measure_fn_name frechet` | `python search.py embed` |
| TrajCL | [Chang et al., ICDE 2023](https://arxiv.org/abs/2210.05155) | `python train_pipeline.py --dataset beijing` (all steps, incl. embeddings) | – |
| ConvTraj | [Chang et al., VLDB 2025](https://arxiv.org/abs/2405.19761) | `python train_pipeline.py --dataset beijing [--measure hausdorff\|dtw]` (all steps) | – |

All three train on the same trajectories, splits and ground truth, so their results can be compared directly.
`run_fraction_experiment.py` in each model folder trains on 20–100 % of the training data.

How each model's code differs from the original is listed in its own readme (`models/<model>/readme.md`).

**Comparing the models** (from the repository root, with TrajCL's Python environment):

```bash
python models/scripts/compare_models.py --prefix beijing_20200 --nq 100      # HR@10 and recall vs exact Fréchet
python models/scripts/compare_ground_truths.py --prefix beijing_20200        # Fréchet vs Hausdorff vs DTW
python models/scripts/query_models.py --model tsmini --idx 210              # one query, embedding vs exact search
```

## Tests

All tests run automatically in GitHub Actions on every pull request (`.github/workflows/ci.yml`).
To run them locally, start the database first (`docker compose up -d db`):

| What | Run from | Command |
|---|---|---|
| Models, data preparation and search (pytest) | `models/TSMini`, `models/TrajCL`, `models/ConvTraj` | `pip install pytest`, then `python -m pytest` |
| Demo | `web/` | `npm test` |

## Deployment

Every push to main builds the demo (`web/`) and deploys it to the aSTEP server with `.github/workflows/deploy.yml`
and `kubernetes/k8s/web.yaml`. This only runs in the astep-aau copy of the repository. On aSTEP's shared database
all tables live in one schema, `similar_trajectory_retrieval_group12`; see
[database/astep/README.md](database/astep/README.md).
