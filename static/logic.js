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
];

const ERROR_MESSAGES = new Set([
  "no active run",
  "run already finished",
  "continue needs a finished solved run",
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

if (typeof module !== "undefined" && module.exports) {
  module.exports = { runAction, errorKey };
}
