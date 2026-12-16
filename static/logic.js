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

if (typeof module !== "undefined" && module.exports) {
  module.exports = { runAction };
}
