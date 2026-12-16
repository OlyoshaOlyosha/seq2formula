import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { runAction } = require("../static/logic.js");

test("switching tasks stops a running or paused run", () => {
  assert.equal(runAction("running"), "stop");
  assert.equal(runAction("paused"), "stop");
});

test("a finished run is stopped and the view reset", () => {
  assert.equal(runAction("finished"), "stop-and-idle");
});

test("idle does nothing", () => {
  assert.equal(runAction("idle"), null);
});
