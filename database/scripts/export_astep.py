"""Export the local database as a single-schema dump for the shared aSTEP database.

aSTEP's shared PostgreSQL gives every group one schema. This script copies the local
4-schema layout (data, tsmini, trajcl, convtraj) into similar_trajectory_retrieval_group12
(same tables, prefixed names; see database/astep/migrations/), writes a verified custom-format
pg_dump of only that schema, and drops the staging copy again. The local layout is untouched.

Usage (database running via docker compose up -d):
    python database/scripts/export_astep.py dump/astep_group12.dump

Restore on the aSTEP server (replaces the schema's tables and data):
    pg_restore --exit-on-error --clean --if-exists --no-owner --no-acl \
        -d "$POSTGRES_DB" astep_group12.dump
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

from database_dump import ROOT, checksum, docker_command, stream_to_process

SCHEMA = "similar_trajectory_retrieval_group12"
ASTEP_DIR = ROOT / "database" / "astep"
MIGRATIONS = sorted((ASTEP_DIR / "migrations" / SCHEMA).glob("*.sql"))
STAGING = ASTEP_DIR / "staging_data.sql"


def run_sql(sql: str) -> None:
    subprocess.run(docker_command("psql", "-v", "ON_ERROR_STOP=1", "-q", "-U", "str", "-d", "trajectories"),
                   cwd=ROOT, input=sql.encode(), check=True)


def export(path: Path, keep: bool) -> int:
    if not MIGRATIONS:
        print(f"No migration files found in {ASTEP_DIR / 'migrations' / SCHEMA}", file=sys.stderr)
        return 2

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    try:
        print(f"Building the {SCHEMA} staging schema ...")
        run_sql(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;")
        for migration in MIGRATIONS:
            print(f"  applying {migration.name}")
            run_sql(migration.read_text(encoding="utf-8"))
        print(f"  copying rows ({STAGING.name})")
        run_sql(STAGING.read_text(encoding="utf-8"))

        print("Writing a compressed single-schema dump to", path)
        command = docker_command("pg_dump", "--format=custom", "--compress=6", "--no-owner", "--no-acl",
                                 f"--schema={SCHEMA}", "-U", "str", "-d", "trajectories")
        with partial.open("wb") as target:
            result = subprocess.run(command, cwd=ROOT, stdout=target, check=False)
        if result.returncode:
            return result.returncode
        os.replace(partial, path)

        print("Verifying the archive with pg_restore ...")
        if stream_to_process(path, docker_command("pg_restore", "--list"), discard_output=True):
            path.unlink(missing_ok=True)
            raise RuntimeError("pg_restore could not read the generated archive")

        digest = checksum(path)
        sidecar = path.with_name(path.name + ".sha256")
        sidecar.write_text(f"{digest}  {path.name}\n", encoding="ascii")
        print(f"Dump ready: {path} ({path.stat().st_size / 1_000_000:.1f} MB)")
        print(f"SHA-256: {digest}")
        return 0
    except FileNotFoundError as exc:
        print(f"Could not run {exc.filename}; make sure Docker Desktop is running.", file=sys.stderr)
        return 127
    except subprocess.CalledProcessError as exc:
        print(f"SQL failed with exit code {exc.returncode}.", file=sys.stderr)
        return exc.returncode
    finally:
        partial.unlink(missing_ok=True)
        if not keep:
            try:
                run_sql(f"DROP SCHEMA IF EXISTS {SCHEMA} CASCADE;")
                print(f"Dropped the local staging schema {SCHEMA}.")
            except (subprocess.CalledProcessError, FileNotFoundError):
                print(f"Could not drop the staging schema; remove it with: DROP SCHEMA {SCHEMA} CASCADE;",
                      file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path, help="output file, e.g. dump/astep_group12.dump")
    parser.add_argument("--keep-schema", action="store_true",
                        help=f"keep the local {SCHEMA} staging schema after the dump (for inspection)")
    args = parser.parse_args()
    return export(args.path.resolve(), args.keep_schema)


if __name__ == "__main__":
    raise SystemExit(main())
