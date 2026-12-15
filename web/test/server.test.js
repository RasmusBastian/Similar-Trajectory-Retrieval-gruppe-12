// Tests for the API in server.js, run against the demo database.
// Run from web/:   $env:PGPORT = "5435"; npm test
// (the database must be running: docker start str-demo-db)

import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import { app, db, MODELS, validateSearch, overlap, toLatLon } from "../server.js";

let server;
let baseUrl;

before(async () => {
  // Fail early with a clear message if the database is not reachable.
  try {
    await db.query("SELECT 1");
  } catch (error) {
    throw new Error(`Cannot reach the database on port ${db.options.port} (${error.code}). ` +
      `Start it with "docker start str-demo-db" and set $env:PGPORT = "5435".`);
  }
  // Port 0 = let the operating system pick a free port.
  server = app.listen(0);
  await new Promise((resolve) => server.once("listening", resolve));
  baseUrl = `http://localhost:${server.address().port}`;
});

after(async () => {
  server?.close();
  await db.end();
});

/** Calls the API and returns the HTTP status and the JSON body. */
async function get(path) {
  const response = await fetch(baseUrl + path);
  return { status: response.status, body: await response.json() };
}

// ---------- GET /api/options ----------

test("options lists the three models, all implemented", async () => {
  const { status, body } = await get("/api/options");

  assert.equal(status, 200);
  assert.deepEqual(body.models.map((m) => m.id), ["tsmini", "trajcl", "convtraj"]);
  assert.ok(body.models.every((m) => m.implemented));
});

test("options has k limits 1-50 with default 10", async () => {
  const { body } = await get("/api/options");

  assert.deepEqual(body.k, { min: 1, max: 50, default: 10 });
});

test("options says which measures and models have data in beijing_20200", async () => {
  const { body } = await get("/api/options");
  const beijing = body.datasets.find((d) => d.name === "beijing_20200");

  assert.ok(beijing, "beijing_20200 should be in the database");
  assert.ok(beijing.measures.includes("frechet"));
  assert.ok(beijing.models.includes("tsmini"));
  assert.ok(beijing.models.includes("trajcl"));
});

// ---------- GET /api/datasets/:dataset/queries ----------

test("queries returns sorted trajectory ids with Fréchet ground truth", async () => {
  const { status, body } = await get("/api/datasets/beijing_20200/queries?measure=frechet");

  assert.equal(status, 200);
  assert.ok(body.ids.length > 0);
  assert.ok(body.ids.every(Number.isInteger));
  assert.deepEqual(body.ids, [...body.ids].sort((a, b) => a - b));
});

test("queries only uses the test split", async () => {
  const { body } = await get("/api/datasets/beijing_20200/queries?measure=frechet");
  const { rows } = await db.query(
    `SELECT count(*)::int AS n FROM data.ground_truth
     WHERE dataset = 'beijing_20200' AND measure = 'frechet' AND split = 'test'`);

  assert.equal(body.ids.length, rows[0].n);
});

test("queries is empty for a dataset without ground truth", async () => {
  const { status, body } = await get("/api/datasets/no_such_dataset/queries?measure=frechet");

  assert.equal(status, 200);
  assert.deepEqual(body.ids, []);
});

test("queries rejects an unknown measure with an error message", async () => {
  const { status, body } = await get("/api/datasets/beijing_20200/queries?measure=euclid");

  assert.equal(status, 400);
  assert.match(body.error, /Unknown measure/);
});

// ---------- Helper functions (no database needed) ----------

test("validateSearch accepts a valid search", () => {
  assert.equal(validateSearch({ dataset: "beijing_20200", model: "tsmini", measure: "frechet", query: 5, k: 10 }), null);
});

test("validateSearch explains what is wrong", () => {
  const valid = { dataset: "beijing_20200", model: "tsmini", measure: "frechet", query: 5, k: 10 };

  assert.match(validateSearch({ ...valid, dataset: "" }), /dataset/);
  assert.match(validateSearch({ ...valid, model: "unknown" }), /Unknown model/);
  assert.match(validateSearch({ ...valid, measure: "euclid" }), /Unknown measure/);
  assert.match(validateSearch({ ...valid, query: NaN }), /query/);
  assert.match(validateSearch({ ...valid, k: 0 }), /k must be/);
  assert.match(validateSearch({ ...valid, k: 51 }), /k must be/);
});

test("overlap counts shared ids regardless of order", () => {
  assert.deepEqual(overlap([5, 1, 9, 7], [1, 2, 5, 7]), { hits: 3, k: 4, recall: 0.75 });
  assert.deepEqual(overlap([1, 2], [3, 4]), { hits: 0, k: 2, recall: 0 });
  assert.deepEqual(overlap([1, 2], []), { hits: 0, k: 0, recall: 0 }); // no division by zero
});

test("toLatLon swaps GeoJSON's [lon, lat] to [lat, lon]", () => {
  const geoJson = '{"type":"LineString","coordinates":[[116.4,39.9],[116.41,39.91]]}';

  assert.deepEqual(toLatLon(geoJson), [[39.9, 116.4], [39.91, 116.41]]);
});

// ---------- GET /api/search ----------

/** The first id that can be used as query, so the tests do not depend on specific ids. */
async function firstQueryId() {
  const { body } = await get("/api/datasets/beijing_20200/queries?measure=frechet");
  return body.ids[0];
}

// One test per model and measure: 3 x 3 = 9 tests
for (const model of ["tsmini", "trajcl", "convtraj"]) {
  for (const measure of ["frechet", "hausdorff", "dtw"]) {
    test(`search with ${model} on ${measure} uses the ${measure}-trained model and returns k results`, async () => {
      const query = await firstQueryId();
      const { status, body } = await get(
        `/api/search?dataset=beijing_20200&model=${model}&measure=${measure}&query=${query}&k=5`);

      assert.equal(status, 200);
      assert.equal(body.query.idx, query);
      assert.equal(body.query.split, "test");
      assert.equal(body.modelTopK.length, 5);
      assert.equal(body.groundTruthTopK.length, 5);
      assert.match(body.checkpoint, new RegExp(measure, "i"), "the model must be trained on the chosen measure");
    });
  }
}

test("search results are ranked 1..k, closest first, and never include the query itself", async () => {
  const query = await firstQueryId();
  const { body } = await get(`/api/search?dataset=beijing_20200&model=tsmini&measure=frechet&query=${query}&k=10`);

  for (const list of [body.modelTopK, body.groundTruthTopK]) {
    assert.deepEqual(list.map((r) => r.rank), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    const distances = list.map((r) => r.distance);
    assert.deepEqual(distances, [...distances].sort((a, b) => a - b));
    assert.ok(list.every((r) => r.idx !== query));
  }
});

test("search ranks TSMini and TrajCL by L1 and ConvTraj by L2, the distance each model is trained with", async () => {
  const query = await firstQueryId();
  const expected = { tsmini: "l1", trajcl: "l1", convtraj: "l2" };

  for (const [model, distance] of Object.entries(expected)) {
    const { body } = await get(`/api/search?dataset=beijing_20200&model=${model}&measure=frechet&query=${query}&k=1`);
    const top = body.modelTopK[0];

    // Compute the distance ourselves from the two embeddings in the database
    const table = MODELS.find((m) => m.id === model).table;
    const { rows } = await db.query(
      `SELECT idx, embedding FROM ${table} WHERE dataset = 'beijing_20200' AND model = $1 AND idx = ANY($2)`,
      [body.checkpoint, [query, top.idx]]);
    const a = rows.find((r) => r.idx === query).embedding;
    const b = rows.find((r) => r.idx === top.idx).embedding;
    const l1 = a.reduce((sum, x, i) => sum + Math.abs(x - b[i]), 0);
    const l2 = Math.sqrt(a.reduce((sum, x, i) => sum + (x - b[i]) ** 2, 0));

    assert.equal(body.embeddingDistance, distance);
    const ours = distance === "l1" ? l1 : l2;
    assert.ok(Math.abs(top.distance - ours) <= 1e-5 * ours, `${model}: ${top.distance} vs ${ours}`);
  }
});

test("search overlap matches the two lists", async () => {
  const query = await firstQueryId();
  const { body } = await get(`/api/search?dataset=beijing_20200&model=tsmini&measure=frechet&query=${query}&k=10`);
  const truthIds = new Set(body.groundTruthTopK.map((r) => r.idx));
  const shared = body.modelTopK.filter((r) => truthIds.has(r.idx)).length;

  assert.equal(body.overlap.hits, shared);
  assert.equal(body.overlap.k, 10);
});

test("search paths are [lat, lon] points inside Beijing", async () => {
  const query = await firstQueryId();
  const { body } = await get(`/api/search?dataset=beijing_20200&model=tsmini&measure=frechet&query=${query}&k=3`);

  for (const [lat, lon] of body.query.path) {
    assert.ok(lat > 39 && lat < 41, `latitude ${lat} should be around 40 (Beijing)`);
    assert.ok(lon > 115 && lon < 118, `longitude ${lon} should be around 116 (Beijing)`);
  }
});

test("search gives 400 for invalid parameters and 404 for a query without ground truth", async () => {
  const bad = await get("/api/search?dataset=beijing_20200&model=unknown&measure=frechet&query=1");
  assert.equal(bad.status, 400);
  assert.match(bad.body.error, /Unknown model/);

  // Trajectory 0 exists, but is not in the train/eval/test splits, so it has no ground truth (404)
  const missing = await get("/api/search?dataset=beijing_20200&model=tsmini&measure=frechet&query=0");
  assert.equal(missing.status, 404);
  assert.match(missing.body.error, /not in the test split/);
});

test("search only accepts queries from the test split, the same ids /queries returns", async () => {
  // A trajectory from the train split has ground truth, but the models were trained on it
  const { rows } = await db.query(
    `SELECT min(idx) AS idx FROM data.ground_truth
     WHERE dataset = 'beijing_20200' AND measure = 'frechet' AND split = 'train'`);
  const trainId = rows[0].idx;
  const { body: queries } = await get("/api/datasets/beijing_20200/queries?measure=frechet");
  assert.ok(!queries.ids.includes(trainId), "a train trajectory should not be offered as query");

  const { status, body } = await get(
    `/api/search?dataset=beijing_20200&model=tsmini&measure=frechet&query=${trainId}`);
  assert.equal(status, 404);
  assert.match(body.error, /not in the test split/);
});
