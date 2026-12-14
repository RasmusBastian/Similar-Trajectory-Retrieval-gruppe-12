// Tests that the site works under a sub-path, as on the aSTEP server (BASE_PATH=/similar-trajectories).
// No database needed: only the page, the redirect and the relative API paths are checked.

import { test, before, after } from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { withBasePath, db } from "../server.js";

const BASE = "/similar-trajectories";
let server;
let baseUrl;

before(async () => {
  server = withBasePath(BASE + "/").listen(0);
  await new Promise((resolve) => server.once("listening", resolve));
  baseUrl = `http://localhost:${server.address().port}`;
});

after(async () => {
  server?.close();
  await db.end();
});

test("the page and its files are served under the base path", async () => {
  for (const file of ["/", "/style.css", "/app.js", "/hub.js"]) {
    const response = await fetch(baseUrl + BASE + file);
    assert.equal(response.status, 200, file);
  }
});

test("the base path without trailing slash redirects to it with a slash", async () => {
  const response = await fetch(baseUrl + BASE + "?x=1", { redirect: "manual" });
  assert.equal(response.status, 301);
  assert.equal(response.headers.get("location"), BASE + "/?x=1");
});

test("nothing is served at the root of the server", async () => {
  const response = await fetch(baseUrl + "/app.js");
  assert.equal(response.status, 404);
});

test("the page uses relative paths, so it works under any base path", async () => {
  const js = await readFile(new URL("../public/app.js", import.meta.url), "utf8");
  const html = await readFile(new URL("../public/index.html", import.meta.url), "utf8");
  assert.doesNotMatch(js, /api\(\s*[`"']\//, "app.js calls the API with a leading slash");
  assert.doesNotMatch(html, /(href|src)="\/(?!\/)/, "index.html links to a file with a leading slash");
});
