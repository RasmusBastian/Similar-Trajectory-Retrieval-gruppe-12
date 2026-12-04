# Similar Trajectory Retrieval (aSTEP, group 12)

Task 5: given a query trajectory, retrieve the Top-K most similar historical trajectories,
represented as sequences of road segments.

## Quick start (Docker)

The only requirement is [Docker Desktop](https://www.docker.com/products/docker-desktop/)
(Windows, macOS or Linux). From the repository root:

```bash
docker compose up -d
```

This starts PostgreSQL only. It creates an empty database and applies the schemas in `database/db/init/`:

| Service | What it does | Where |
|---|---|---|
| `db` | PostgreSQL 17 + PostGIS | `localhost:5433` (user `str`, password `str`, database `trajectories`) |

Start the API separately when needed: `docker compose --profile api up -d --build api`.

```bash
docker compose ps                  # status
docker compose --profile api logs -f api  # follow the API log
docker compose down                # stop (data is kept)
docker compose down -v             # stop and delete the database (next up re-creates the empty schemas)
docker compose up -d --build       # rebuild after code changes
```

Look at the data with any PostgreSQL client (e.g. the VS Code "PostgreSQL" extension, DBeaver or pgAdmin)
on `localhost:5433`, or directly in the container:

```bash
docker compose exec db psql -U str -d trajectories
```

The database uses port 5433 rather than 5432 so it does not clash with a locally installed PostgreSQL.
If 5433 or 5038 is taken, copy `.env.example` to `.env` and change `DB_PORT` / `API_PORT`.

## Structure

The repository is grouped into five areas:

```
database/    SQL schemas, database scripts, and shared database snapshots
models/      TSMini, TrajCL, ConvTraj, map matching, comparison scripts (models/scripts) and results (models/results)
frontend/    ASP.NET Core API and core domain
kubernetes/  Kubernetes manifests and server deployment notes
tests/       .NET and Python test configuration
```

Everything other groups are responsible for sits behind an interface in `frontend/src/TrajectoryRetrieval.Core/Abstractions`
(`ITrajectorySource`, `IMapMatcher`, `ITrajectorySimilarity`, `ITravelTimeEstimator`).
We build our own simple implementations first and swap in the other groups' solutions later
through dependency injection in `Program.cs`. `ITrajectoryRetriever` is our own core logic.
## Database setup and structure

Database initialization installs PostGIS and creates the shared `data` schema and the `tsmini`, `trajcl` and `convtraj` model schemas.
There are no Harbin road-network or travel-time tables in the project database.

### Local database setup

Compose starts PostgreSQL with PostGIS. The `dbdata` named volume persists rows between container restarts; `docker compose down` keeps it, while `docker compose down -v` deletes it. SQL files in `database/db/init/` run only when that volume is first created. They create the PostGIS extension, the shared `data` schema, and the `tsmini`, `trajcl` and `convtraj` model schemas, with their tables, indexes, and similarity functions; they do not seed dataset rows.
If your database volume is older than the shared `data` schema, start from a fresh volume (`docker compose down -v`,
then `docker compose up -d db`) and restore the team's database dump (see below). If it only lacks the `convtraj`
schema, add it without losing anything (the script is re-runnable):

```powershell
Get-Content database/db/init/05_convtraj.sql | docker compose exec -T db psql -U str -d trajectories
```

| Connection location | Host | Port | Database | User / password |
|---|---|---:|---|---|
| Windows/macOS/Linux host or database client | `localhost` | `5433` | `trajectories` | `str` / `str` |
| Another Compose service | `db` | `5432` | `trajectories` | `str` / `str` |

The local database inspected on 2026-11-20 is PostgreSQL 17.6 with PostGIS 3.5.3. Default `docker compose up -d` runs the database only. The API and the `tsmini-import` job are optional Compose profiles/one-off services.

### Schema ownership and tables

The `data` schema owns datasets, trajectories and ground truth shared by all models. `tsmini`, `trajcl` and `convtraj` own their model-specific embeddings, files and logs; all reference the shared `data` rows.

| Schema | Table | Purpose / key relationships |
|---|---|---|
| `data` | `dataset` | Dataset metadata: name, row count, Web Mercator bounds, source. Parent of trajectories and ground-truth sets. |
| `data` | `trajectory` | One row per `(dataset, idx)`, with point count, train/eval/test/unused split, projected `geom` in EPSG:3857, and generated `geom_wgs84` in EPSG:4326. |
| `data` | `ground_truth_set` | Measure and normalization maximum per dataset: Fréchet, Hausdorff and DTW. |
| `data` | `ground_truth` | Full symmetric distance matrices, stored as one `REAL[]` per trajectory row and split. References the measure set and trajectory. |
| `tsmini` | `embedding` | TSMini vector per `(dataset, model, idx)`; a 128-number `REAL[]` for the current model, referencing `data.trajectory`. |
| `tsmini` | `file` | Checkpoints/other TSMini artifacts as `BYTEA`, with path and size. |
| `tsmini` | `training_log` | TSMini training log text, keyed by filename. |
| `trajcl` | `test_trajectory` | Robustness inputs keyed by dataset, variant, rate, role and index; references `data.dataset`. |
| `trajcl` | `embedding` | TrajCL vector per `(dataset, model, idx)`; a 256-number `REAL[]` referencing `data.trajectory`. |
| `trajcl` | `file` | Cell-space data, node2vec cell embeddings, and trained checkpoints as `BYTEA`. |
| `trajcl` | `training_log` | TrajCL training and pipeline log text, keyed by filename. |
| `convtraj` | `input_row` | ConvTraj's train/query/base row order over `data.trajectory` (train = split train, query = split test). |
| `convtraj` | `embedding` | ConvTraj vector per `(dataset, model, idx)`; a 128-number `REAL[]`, one model per measure (`beijing_20200_frechet`, `..._hausdorff`, `..._dtw`). |
| `convtraj` | `file` | Trained ConvTraj models and their test scores (`exp/<run>/metrics.json`) as `BYTEA`. |
| `convtraj` | `training_log` | ConvTraj training log text, keyed by filename. |

All three model schemas expose a `similar(dataset, idx, k, model)` function. It ranks stored vectors by embedding distance (L1 for TSMini and TrajCL, L2 for ConvTraj, which is what each model trains) and returns rank, trajectory index, distance, and WGS84 geometry. `models/scripts/query_models.py` also calculates exact discrete Fréchet distance in PostGIS and reports top-k overlap and top-candidate reranking recall.

### Current local database contents

The inspected local database contains only the Beijing dataset `beijing_20200`:

| Relation / data | Current contents |
|---|---|
| `data.dataset` | 1 dataset, 49,934 trajectories |
| `data.trajectory` | 7,000 train, 1,000 eval, 2,000 test, 39,934 unused |
| `data.ground_truth_set` / `data.ground_truth` | 3 measures (Fréchet, Hausdorff, DTW); 10,000 rows each across train/eval/test |
| `convtraj.input_row` | 49,934 rows: 7,000 train, 2,000 query, 40,934 base |
| `convtraj.embedding` | 49,934 ConvTraj vectors (128 dimensions) per measure: `beijing_20200_frechet`, `_hausdorff`, `_dtw` |
| `convtraj.file` / `convtraj.training_log` | 8 trained models (3 measures + 5 training-set fractions) with metrics and configs; 7 logs (imported with `models/ConvTraj/import_exp.py`) |
| `tsmini.embedding` | 49,934 TSMini vectors, 128 dimensions |
| `trajcl.embedding` | 49,934 TrajCL vectors, 256 dimensions |
| `trajcl.test_trajectory` | 120,857 rows across raw, downsampling, and distortion test settings |
| `tsmini.file` / `trajcl.file` | 1 TSMini artifact; 5 TrajCL artifacts/checkpoints |
| `tsmini.training_log` / `trajcl.training_log` | 1 TSMini log; 7 TrajCL logs |

At inspection, PostgreSQL reported a total database size of 887 MB. Counts and size change when models are trained again.

### Getting the data: restore the database dump

The team shares everything as one PostgreSQL dump in the team's Google Drive folder: the Beijing trajectories and
ground truth, TrajCL's test sets and node2vec cell embeddings, all trained models, embeddings and training logs.
Put the `.dump` and its `.sha256` file in `database/shared/` (ignored by git), then:

```powershell
docker compose up -d db
python database/scripts/database_dump.py restore database/shared/beijing_20200_<date>.dump
```

Restore checks the checksum and replaces the contents of the local `trajectories` database. After that, every
command below runs without any local data files.

### Everything runs from the database

TSMini, TrajCL and ConvTraj read their inputs from the database and write every result straight back to it; no command
reads local dataset files or keeps checkpoints or logs only locally.

| Command | Reads | Writes |
|---|---|---|
| TSMini `train_trajsimi.py --dataset beijing` | `data.*` | model in `tsmini.file`, log in `tsmini.training_log` |
| TSMini `search.py embed` | `data.trajectory`, model in `tsmini.file` | `tsmini.embedding` |
| TSMini `search.py query` / `eval` | `data.trajectory`, `tsmini.embedding` | nothing |
| TrajCL `train_pipeline.py --dataset beijing` | `data.*`, `trajcl.*` | test sets, cell embeddings, models, embeddings and logs in `trajcl.*` |
| ConvTraj `train_pipeline.py --dataset beijing [--measure hausdorff]` | `data.*`, `convtraj.*` | input order, model, scores, embeddings and log in `convtraj.*` |

Run TSMini's scripts from `models/TSMini/` and TrajCL's from `models/TrajCL/`. TrajCL's pipeline skips every step
whose output is already in the database (see `models/TrajCL/readme.md`). The connection defaults to localhost port
5433, database `trajectories`, user/password `str`. Override these in PowerShell only if your Docker database uses
different settings:

```powershell
$env:PGHOST = "localhost"
$env:PGPORT = "5433"
$env:PGUSER = "str"
$env:PGPASSWORD = "str"
$env:PGDATABASE = "trajectories"
```

Building the dataset itself is only needed for a new dataset: `models/TSMini/export_beijing.py` ->
`models/TSMini/prepare_data.py` -> `docker compose run --rm --build tsmini-import`.

Another ground-truth measure for a dataset that is already in the database is computed from `data.trajectory` with
the same distance functions as `prepare_data.py`, and stored in the same layout as Fréchet (train/eval/test, full
matrices in metres). This is how Hausdorff and DTW were added (~5 minutes on 4 cores):

```powershell
python models/scripts/compute_ground_truth.py --measures hausdorff dtw
python models/scripts/compute_ground_truth.py --measures frechet --check   # recompute and compare, writes nothing
```

### Sharing your results: make a new dump

After training, create a fresh, checksummed dump and upload both files to the shared folder:

```powershell
python database/scripts/database_dump.py dump database/shared/beijing_20200_<date>.dump
```

Model names are fixed (e.g. `exp/snapshots/beijing_20200_TrajCL_best.pt`), so **agree who trains which model**
before starting, and restore the newest dump before you train, otherwise one person's results replace another's.

### Querying the trained models

Run from PowerShell in the repository root after `docker compose up -d db`. This prints embedding rank, L1 distance, exact route Fréchet distance in metres, whether each match is in the true exact top 10, and top-50 reranking recall. Exact Fréchet is calculated against all Beijing trajectories; the database is only read:

```powershell
python models/scripts/query_models.py --model tsmini --idx 210
python models/scripts/query_models.py --model trajcl --idx 210
```

Replace `210` with a trajectory index from `0` to `49933`. Use `--k 5` to show 5 embedding matches or `--rerank 100` to rerank the nearest 100 embedding candidates. The query is by an existing trajectory index, not a new raw GPS route.

TSMini inputs use `data.dataset`, `data.trajectory`, and `data.ground_truth`. TrajCL's robustness inputs
use `trajcl.test_trajectory`; cell-space data and model files are stored in `trajcl.file`.

### Comparing the models

Both scripts only read the database and write their output to `models/results/<prefix>/`. Run them from the
repository root with TrajCL's Python environment (it has numpy, pandas, psycopg and matplotlib):

```powershell
python models/scripts/compare_models.py --prefix beijing_20200 --nq 100 --query 5   # TSMini vs TrajCL vs exact Fréchet
python models/scripts/compare_ground_truths.py --prefix beijing_20200               # Fréchet vs Hausdorff vs DTW
python models/scripts/compare_query.py --idx 42953 --k 5                            # the same, for one query
```

`compare_query.py` prints one query's top-k under every measure side by side, the rank each candidate has under the
other measures, and the overlap. It only prints, writes nothing. The query must be in the train, eval or test split
(test is idx 42953–44952), and its neighbours are searched within the same split.

`compare_models.py` uses `tsmini.embedding` and `trajcl.embedding` (the full-data models; pick others with
`--tsmini-model` / `--trajcl-model`) and the test scores in each model's `training_log`. `compare_ground_truths.py`
compares every measure in `data.ground_truth_set`, so it needs at least two measures imported.

### Training-set size experiment

`run_fraction_experiment.py` in `models/TSMini`, `models/TrajCL` and `models/ConvTraj` trains each model on 20, 40,
60, 80 and 100% of the 7,000 training trajectories (same eval/test sets), and appends the test scores to
`models/results/<prefix>/<model>_fraction_experiment.csv`. All three read and write the database
(models in `<schema>.file`, e.g. `..._best_frac<pct>.pt` or ConvTraj's `exp/<prefix>_frac<pct>/model/...`,
output in `<schema>.training_log`).

### ConvTraj

[ConvTraj](models/ConvTraj/) (VLDB 2025, CNN-based) trains on the same trajectories, splits and ground truth
(Fréchet, Hausdorff or DTW) as TSMini and TrajCL, and reports the same HR@5/HR@20/R5@20 on the test split. See
[models/ConvTraj/readme.md](models/ConvTraj/readme.md):

```bash
cd models/ConvTraj && python train_pipeline.py --dataset beijing                  # Fréchet
cd models/ConvTraj && python train_pipeline.py --dataset beijing --measure dtw    # or hausdorff
```

`train.py --dataset` reads the trajectories and ground truth straight from the `data` schema, in the order given by
`convtraj.input_row`; models, scores, embeddings and logs go to the `convtraj` schema. Only `models/ConvTraj/exp/<run>/`
is still written locally, as scratch space for upstream's training code (ignored by git).

## C#

Requires the [.NET 10 SDK](https://dotnet.microsoft.com/download).

```bash
dotnet build frontend/src/TrajectoryRetrieval.Api/TrajectoryRetrieval.Api.csproj -c Release
dotnet test tests/dotnet/TrajectoryRetrieval.Tests/TrajectoryRetrieval.Tests.csproj -c Release
dotnet run --project frontend/src/TrajectoryRetrieval.Api   # http://localhost:5038/health
```
You can also run the API from its project folder:
```bash
cd frontend/src/TrajectoryRetrieval.Api
dotnet run
```

When run outside Docker, the API connects to the Docker database on `localhost:5433`
(`ConnectionStrings:Default` in `appsettings.json`). Stop the `api` container first
(`docker compose stop api`) if you want to use port 5038 for `dotnet run`.

## Python

TSMini, TrajCL, ConvTraj, and map matching each have their own `requirements.txt`. Create the environment from the project folder whose code you plan to run. For example, for TrajCL:

```powershell
cd models/TrajCL
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python smoke_test.py
```

The `tsmini-import` job runs in Docker and does not require installing the model dependencies on the host.
