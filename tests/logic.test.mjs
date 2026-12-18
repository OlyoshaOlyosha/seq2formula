import { test } from "node:test";
import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { runAction, errorKey, parseTerms, textToLatex, displayFormula, searchSummary } = require("../static/logic.js");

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
  assert.deepEqual(errorKey("the target formula did not parse: missing ')' at position 3"), {
    key: "the target formula did not parse: {0}",
    args: ["missing ')' at position 3"],
  });
  assert.deepEqual(errorKey("the target is undefined at n = -2.5"), {
    key: "the target is undefined at n = {0}",
    args: ["-2.5"],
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

test("a stored formula text becomes LaTeX", () => {
  assert.equal(textToLatex("n + 1"), "n + 1");
  assert.equal(textToLatex("sqrt(n) + 1"), "\\sqrt{n} + 1");
  assert.equal(textToLatex("prev * 2"), "a_{n-1} \\cdot 2");
  assert.equal(textToLatex("n mod 3"), "n \\bmod 3");
  assert.equal(textToLatex("2 ^ n / 2"), "\\frac{{2}^{n}}{2}");
  assert.equal(textToLatex("abs(n - 3)!"), "\\left|n - 3\\right|!");
  assert.equal(textToLatex("ceil(2.3)"), "\\left\\lceil 2.3 \\right\\rceil");
});

test("a piecewise text becomes a cases block", () => {
  assert.equal(
    textToLatex("if n > 3 then 1 else 0"),
    "\\begin{cases}1 & \\text{if } n > 3 \\\\ 0 & \\text{otherwise}\\end{cases}",
  );
});

test("the nested example from a lineage row parses", () => {
  assert.equal(
    textToLatex("n + n / n + n ^ 2 + n ^ 3"),
    "n + \\frac{n}{n} + {n}^{2} + {n}^{3}",
  );
});

test("unparseable text is reported as null", () => {
  assert.equal(textToLatex("weird @@"), null);
  assert.equal(textToLatex(""), null);
});

test("the search summary counts every scored tree", () => {
  assert.deepEqual(searchSummary(10, 500, 1), { generations: 10, trees: 5000 });
  assert.deepEqual(searchSummary(10, 500, 4), { generations: 10, trees: 20000 });
  assert.deepEqual(searchSummary(undefined, 500, undefined), { generations: 0, trees: 0 });
  assert.deepEqual(searchSummary(5, 0, 0), { generations: 5, trees: 0 });
});

test("displayed formula text spells prev as the previous term", () => {
  assert.equal(displayFormula("prev ^ 2 + 1"), "aₙ₋₁ ^ 2 + 1");
  assert.equal(displayFormula("n + 1"), "n + 1");
  assert.equal(displayFormula(undefined), undefined);
});

test("one number parses (a constant-formula search)", () => {
  assert.deepEqual(parseTerms("3.14159"), [3.14159]);
});

test("1 to 32 numbers are accepted, more are not", () => {
  assert.equal(parseTerms("1 2 4 8 16").length, 5);
  assert.equal(parseTerms(Array.from({ length: 32 }, (_, i) => i + 1).join(" ")).length, 32);
  assert.throws(() => parseTerms(Array.from({ length: 33 }, (_, i) => i + 1).join(" ")), /1 to 32/);
  assert.throws(() => parseTerms(""), /empty/);
  assert.throws(() => parseTerms("1 x"), /numbers/);
});
