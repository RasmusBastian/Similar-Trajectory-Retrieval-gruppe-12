# aSTEP deployment: one schema for everything

aSTEP's shared PostgreSQL database ([astep-aau/Database](https://github.com/astep-aau/Database))
gives every group exactly **one schema**. Ours is `similar_trajectory_retrieval_group12`.
Locally the project keeps its four schemas (`data`, `tsmini`, `trajcl`, `convtraj`); this folder
maps that layout onto the single schema for deployment. Because the three model schemas each have
an `embedding`, `file` and `training_log` table, the tables are prefixed when merged:

| Local (docker-compose)                             | aSTEP (`similar_trajectory_retrieval_group12.`)         |
|----------------------------------------------------|---------------------------------------------------------|
| `data.dataset` / `.trajectory` / `.ground_truth_set` / `.ground_truth` | `dataset` / `trajectory` / `ground_truth_set` / `ground_truth` |
| `tsmini.embedding` / `.training_log` / `.file`     | `tsmini_embedding` / `tsmini_training_log` / `tsmini_file` |
| `tsmini.similar(...)`                              | `tsmini_similar(...)`                                   |
| `trajcl.test_trajectory` / `.embedding` / `.training_log` / `.file` | `trajcl_test_trajectory` / `trajcl_embedding` / `trajcl_training_log` / `trajcl_file` |
| `trajcl.similar(...)`                              | `trajcl_similar(...)`                                   |
| `convtraj.input_row` / `.embedding` / `.training_log` / `.file` | `convtraj_input_row` / `convtraj_embedding` / `convtraj_training_log` / `convtraj_file` |
| `convtraj.similar(...)`                            | `convtraj_similar(...)`                                 |

## What is in this folder

- `migrations/similar_trajectory_retrieval_group12/` — numbered migrations in the exact format
  the aSTEP Database repo expects (`CREATE SCHEMA` first, then tables and functions, all
  re-runnable). The shared database already installs PostGIS, so no extension file is needed.
- `staging_data.sql` — copies every row of the local four schemas into the single schema
  (used by the export script below, and by CI to validate the layout).

## 1. Register the schema on aSTEP

Open a PR against [astep-aau/Database](https://github.com/astep-aau/Database) that copies
`migrations/similar_trajectory_retrieval_group12/` into its `migrations/files/` folder
(task folders are the convention there, e.g. `attribute_prediction/`, `map_matching/`).
`apply_migrations.py` runs each file once, tracked in `schema_migrations`, so on the next
deployment the empty single-schema layout exists in the shared database.

## 2. Export the data in the single-schema layout

With the local database running (`docker compose up -d`):

```bash
python database/scripts/export_astep.py dump/astep_group12.dump
```

This builds a temporary `similar_trajectory_retrieval_group12` staging schema in the local
database, copies all rows into it, writes a verified custom-format `pg_dump` of only that
schema (plus a `.sha256` checksum), and drops the staging schema again. The local four-schema
layout is never modified. Use `--keep-schema` to inspect the staging copy afterwards.

## 3. Load the dump into the shared database

Copy the dump to the aSTEP Postgres pod (see the astep-aau/Database README for shell access),
then:

```bash
pg_restore --exit-on-error --clean --if-exists --no-owner --no-acl \
    -d "$POSTGRES_DB" astep_group12.dump
```

The dump contains both the tables and the data of our schema only, so `--clean --if-exists`
replaces exactly the tables the migrations created (and nothing of any other group's).

## The demo web app

`web/server.js` reads `DB_SCHEMA`: unset it uses the local four-schema layout; set to
`similar_trajectory_retrieval_group12` it uses the single-schema layout. The deployment in
`kubernetes/k8s/web.yaml` sets it, and CI runs the web tests against both layouts.

Note: the model training/evaluation scripts (`models/`) still talk to the local four-schema
database only — they run offline, not on aSTEP, so nothing there needs the single schema.
