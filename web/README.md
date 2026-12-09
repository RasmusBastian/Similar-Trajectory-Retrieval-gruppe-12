# Demo UI

Web page for the exam demo: compares a model's top-k similar trajectories with the ground truth on a map.

Requires Node.js 22+, Docker Desktop and the project database with the team's dump restored
(see [Getting the data](../README.md#getting-the-data-restore-the-database-dump) in the main README).

## Run

From the repository root, start the database if it is not running:

```bash
docker compose up -d db
```

Then:

```bash
cd web
npm install
npm start
```

Open <http://localhost:3000>. Run the tests with `npm test` (needs the restored demo database locally; CI uses a small PostGIS fixture).
