// Pure decision logic shared by the page (app.js) and tests/logic.test.mjs.
// Loaded as a plain script before app.js, so `runAction` is a global there.

// What switching to another sequence/puzzle must do with the current run:
// nothing when idle, stop a running/paused one, and also reset the view of
// a finished run (the server's stop is a no-op there).
function runAction(status) {
  if (status === "idle") return null;
  if (status === "finished") return "stop-and-idle";
  return "stop";
}

// Parse the sequence field. One number is a search for a constant formula,
// so 1..32 values are accepted.
function parseTerms(text) {
  const parts = text.split(/[\s,;]+/).filter(Boolean);
  if (!parts.length) throw new Error("the sequence is empty");
  const terms = parts.map(Number);
  if (terms.some((t) => !isFinite(t))) throw new Error("not all values are numbers");
  if (terms.length < 1 || terms.length > 32) throw new Error("a sequence must be 1 to 32 members long");
  return terms;
}

// Map a server error message to the i18n key that renders it (with its
// arguments), or null when it is not one of the known messages. The API
// stays English; the page translates at display time.
const ERROR_PATTERNS = [
  [/^(?:speed|gps) must be within ([0-9.]+)\.\.([0-9.]+)$/, "speed must be within {0}..{1}"],
  [/^population must be within (\d+)\.\.(\d+)$/, "population must be within {0}..{1}"],
  [/^max_generations must be within (\d+)\.\.(\d+)$/, "max_generations must be within {0}..{1}"],
  [/^parsimony must be within ([0-9.]+)\.\.([0-9.]+)$/, "parsimony must be within {0}..{1}"],
  [/^seed must be within (\d+)\.\.(.+)$/, "seed must be within {0}..{1}"],
  [/^portfolio must be within (\d+)\.\.(\d+)$/, "portfolio must be within {0}..{1}"],
  [/^unknown puzzle: (.+)$/, "unknown puzzle: {0}"],
  [/^each (\w+) must be \[x, y\]$/, "each {0} must be [x, y]"],
  [/^unknown grammar tokens: (.+)$/, "unknown grammar tokens: {0}"],
  [/^the target formula did not parse: (.+)$/, "the target formula did not parse: {0}"],
  [/^the target is undefined at n = (.+)$/, "the target is undefined at n = {0}"],
];

const ERROR_MESSAGES = new Set([
  "no active run",
  "run already finished",
  "continue needs a finished run",
  "the run was stopped; start a new one",
  "action must be pause|resume|step|stop|continue",
  "at least one operator must be enabled",
  "at least one feature must be enabled",
  "curve mode requires points",
  "curve mode requires strokes",
  "provide terms or puzzle_id",
  "terms must be finite numbers within 1e9",
  "no such drawing",
  "no such saved sequence",
  "name must be 1..60 characters",
  "the target uses every enabled operator; enable another one",
]);

function errorKey(text) {
  const msg = String(text || "");
  for (const [re, key] of ERROR_PATTERNS) {
    const m = re.exec(msg);
    if (m) return { key, args: m.slice(1) };
  }
  if (ERROR_MESSAGES.has(msg)) return { key: msg, args: [] };
  return null;
}

// ---- formula text -> LaTeX ------------------------------------------
// Old history entries store only the formula text (nodes.rs to_text), not
// the AST. This renders that text for KaTeX so their lineage is readable
// too; null means "not understood" and the caller shows the raw text.

const TEX_FUNCS = {
  sqrt: (x) => `\\sqrt{${x}}`,
  cbrt: (x) => `\\sqrt[3]{${x}}`,
  abs: (x) => `\\left|${x}\\right|`,
  floor: (x) => `\\left\\lfloor ${x} \\right\\rfloor`,
  ceil: (x) => `\\left\\lceil ${x} \\right\\rceil`,
  ln: (x) => `\\ln\\left(${x}\\right)`,
  sin: (x) => `\\sin\\left(${x}\\right)`,
  cos: (x) => `\\cos\\left(${x}\\right)`,
  tan: (x) => `\\tan\\left(${x}\\right)`,
};

// Index of the `)` matching the `(` at `open`, or -1.
function matchingParen(s, open) {
  let depth = 0;
  for (let i = open; i < s.length; i += 1) {
    if (s[i] === "(") depth += 1;
    else if (s[i] === ")") {
      depth -= 1;
      if (depth === 0) return i;
    }
  }
  return -1;
}

// Split at the top-level operator token, outside parentheses: the leftmost
// when `fromLeft`, else the rightmost. [left, op, right] or null.
function splitTop(s, ops, fromLeft) {
  let depth = 0;
  const idx = Array.from(s, (_, i) => i);
  const order = fromLeft ? idx : idx.reverse();
  for (const i of order) {
    const ch = s[i];
    if (ch === ")") depth += 1;
    else if (ch === "(") depth -= 1;
    else if (depth === 0 && i > 0) {
      for (const op of ops) {
        if (s.startsWith(op, i)) return [s.slice(0, i), op.trim(), s.slice(i + op.length)];
      }
    }
  }
  return null;
}

function texAtom(s) {
  const t = s.trim();
  if (!t) throw new Error("empty");
  if (t.startsWith("(") && matchingParen(t, 0) === t.length - 1) return texExpr(t.slice(1, -1));
  if (t === "prev") return "a_{n-1}";
  if (t === "n") return "n";
  const m = /^(-?\d+(?:\.\d+)?)(?:e([+-]?\d+))?$/.exec(t);
  if (m) return m[2] ? `${m[1]} \\cdot 10^{${Number(m[2])}}` : m[1];
  if (t.endsWith("!")) return `${texAtom(t.slice(0, -1))}!`;
  if (t.startsWith("-")) return `-${texAtom(t.slice(1))}`;
  for (const [name, fn] of Object.entries(TEX_FUNCS)) {
    const head = `${name}(`;
    if (t.startsWith(head) && matchingParen(t, name.length) === t.length - 1) {
      return fn(texExpr(t.slice(head.length, -1)));
    }
  }
  throw new Error(`unknown atom ${t}`);
}

function texExpr(s) {
  const t = s.trim();
  const cond = splitTop(t, [" then "], false);
  if (t.startsWith("if ") && cond) {
    const [_, , rest] = cond;
    const alt = splitTop(rest, [" else "], false);
    if (!alt) throw new Error("if without else");
    const head = cond[0].slice(3);
    return `\\begin{cases}${texExpr(alt[0])} & \\text{if } ${texExpr(head)} \\\\ ${texExpr(alt[2])} & \\text{otherwise}\\end{cases}`;
  }
  const cmp = splitTop(t, [" < ", " > "], false);
  if (cmp) return `${texExpr(cmp[0])} ${cmp[1]} ${texExpr(cmp[2])}`;
  const add = splitTop(t, [" + ", " - "], false);
  if (add) return `${texExpr(add[0])} ${add[1]} ${texExpr(add[2])}`;
  const mul = splitTop(t, [" * ", " / ", " mod "], false);
  if (mul) {
    if (mul[1] === "/") return `\\frac{${texExpr(mul[0])}}{${texExpr(mul[2])}}`;
    if (mul[1] === "mod") return `${texExpr(mul[0])} \\bmod ${texExpr(mul[2])}`;
    return `${texExpr(mul[0])} \\cdot ${texExpr(mul[2])}`;
  }
  const pow = splitTop(t, [" ^ "], true);
  if (pow) return `{${texExpr(pow[0])}}^{${texExpr(pow[2])}}`;
  return texAtom(t);
}

function textToLatex(text) {
  try {
    return texExpr(String(text || ""));
  } catch {
    return null;
  }
}

// How much the search covered when it stopped: one generation scores a
// whole population in every portfolio engine.
function searchSummary(generations, population, portfolio) {
  const g = Math.max(0, Math.floor(Number(generations) || 0));
  const p = Math.max(0, Math.floor(Number(population) || 0));
  const k = Math.max(1, Math.floor(Number(portfolio) || 1));
  return { generations: g, trees: g * p * k };
}

// The stored formula text spells the recurrence terminal `prev`; the page
// shows it as the previous term's symbol. Display only - the API text and
// the grammar token stay `prev`.
function displayFormula(text) {
  if (typeof text !== "string") return text;
  return text.replace(/\bprev\b/g, "aₙ₋₁");
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { runAction, errorKey, parseTerms, textToLatex, displayFormula, searchSummary };
}
