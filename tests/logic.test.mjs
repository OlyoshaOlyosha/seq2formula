import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { runAction, errorKey } = require("../static/logic.js");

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

test("parameterized server errors keep their numbers", () => {
  assert.deepEqual(errorKey("speed must be within 0.5..1000"), {
    key: "speed must be within {0}..{1}",
    args: ["0.5", "1000"],
  });
  assert.deepEqual(errorKey("gps must be within 0.5..1000"), {
    key: "speed must be within {0}..{1}",
    args: ["0.5", "1000"],
  });
  assert.deepEqual(errorKey("unknown puzzle: t9-nope"), {
    key: "unknown puzzle: {0}",
    args: ["t9-nope"],
  });
});

test("fixed server errors map to themselves as keys", () => {
  assert.deepEqual(errorKey("no active run"), { key: "no active run", args: [] });
  assert.deepEqual(errorKey("no such saved sequence"), {
    key: "no such saved sequence",
    args: [],
  });
});

test("an unknown message is left as it is", () => {
  assert.equal(errorKey("something else broke"), null);
  assert.equal(errorKey(undefined), null);
});
