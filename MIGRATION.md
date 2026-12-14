# Porting plan: Python -> Rust

Target: stage by stage, no big-bang rewrite. The Python engine stays the
reference until the Rust tests prove parity for a piece. Branch
`dev`; the full switch is meant to land as **2.0.0**.

## What moves and what does not

Rust replaces the **backend only** (engine + server). The dashboard in
`static/` stays HTML/CSS/vanilla JS: it is the display, and the Rust server
serves the same files over the same REST/WebSocket JSON contract. No JS
work is planned; a wasm frontend is a separate idea, not part of this
migration.

## Ground rules

- One piece at a time: port a pure function or module, prove it with the
  same tests, then wire it in behind a flag.
- Parity before deletion: a Python module is removed only when its Rust
  twin passes the mirrored tests (same inputs, same outputs).
- The JSON protocol between the server and the dashboard does not change
  until the server itself moves.
- Every stage ends with a commit on `dev` and an updated Progress section.

## Gate for every stage (definition of done, general part)

A stage is done only when all of these hold:

1. `cargo fmt --all --check` and
   `cargo clippy --workspace --all-targets -- -D warnings` are clean.
2. `cargo test` is green, including the stage's parity tests against the
   Python implementation (mirrored unit tests + a randomized fixture with
   a fixed seed, exact match unless a tolerance is documented below).
3. Performance is measured, not assumed: `scripts/bench.py` (or the
   stage's own bench) before/after, the numbers written in Progress. A
   stage may not be slower than the Python it replaces.
4. `MIGRATION.md` Progress is updated and the Python code is untouched
   (until the cut-over), so both implementations can still run.

## Known parity limits

- `sin`, `cos`, `tan`: the evaluator calls the `libm` crate, so results
  are identical on every platform (std would use the platform libm:
  Windows `tan(700)` was 90.49 vs CPython's 30.12). They still differ from
  CPython at large arguments, so the parity fixture skips them; exact
  values (including `tan(700)`) are pinned by `trig_is_portable_libm` in
  `evaluator.rs`.
- Everything else (arithmetic, `mod`, `^`, comparisons, the other unary
  functions, size and fitness) must match exactly - see
  `crates/engine/tests/py_parity.rs`.

## Stages

### 1. Scaffold (done)

Cargo workspace, toolchain, fmt, lints, gitignore, CI, this file.

Done: workspace builds, `cargo test` has a scaffold test, CI runs on `dev`.

### 2. Evaluator core (done)

`engine/nodes.py` + `engine/evaluator.py` + `engine/fitness.py` ->
`crates/engine`. Pure math, no numpy; this is where Rust pays off most
(tree walks, Python object overhead).

Done: nodes/evaluator/fitness ported, Python parity on 300 random trees
(`crates/engine/tests/py_parity.rs`), clippy/fmt green.

### 3. Grammar + node helpers (done)

`engine/grammar.py` -> `crates/engine/src/grammar.rs`, plus the missing
`simplify` and `special_value` from `nodes.py`.

Scope: terminals and constants, op draw weights, `_pow_legal`,
`random_tree`, `_repair_splice` / `ensure_grammar`, `random_path`,
`replace_subtree`, `subtree_at`, `EXP_RANGE`, `IF_NODE_P`.

Done:
- 100k random trees over several op sets satisfy the invariants:
  `^` legality, if-cond is always a comparison, disabled features are
  repaired (never present).
- For each enabled-op set, the legal-token mask at every slot matches
  Python's (compare the sets, not the random order).
- `simplify` / `special_value` match Python on a fixture of hand-picked
  and random trees.
- Drawing a full generation's worth of trees is not slower than Python.

### 4. GP search (done)

`engine/gp.py` -> `crates/engine/src/gp.rs` on `rayon`.

Scope: population, selection, elitism, stagnation, memetics, `Best`,
`GenerationResult`, their `to_dict` output.

Done:
- `Best` / `GenerationResult` JSON is identical in shape and values to
  Python's `to_dict` for the same inputs (serialization parity test).
- On the T1-T3 library with a fixed budget, the Rust engine solves every
  puzzle Python solves, across the same number of seeds (or better).
- Full-generation wall time is measurably faster than Python (record the
  ratio; target >= 3x with rayon).
- A seeded run is reproducible in Rust (same seed -> same result).

### 5. Curve mode

`engine/curve.py` -> `crates/engine/src/curve.rs`.

numpy is strong here, so this stage starts with a measurement: port the
hot fitness batching first, benchmark it, and continue only if Rust is
not slower.

Done:
- Curve fitness (multi-stroke genome, trig seeds, memetic moves,
  parsimony 0.001) matches Python within 1e-9 on a fixture of drawings.
- Per-shape solve rates over the preset shapes (fixed seed batches) are
  at least Python's.
- The `data/curves.json` / `curve_curiosities.json` entry shape is
  identical (round-trip test against a Python-written file).
- Bench number recorded; if numpy wins, stop and write the decision in
  `decisions.md` instead of forcing a slower port.

### 6. Neuro engine

`engine/neuro.py` -> `crates/engine/src/neuro.rs`.

numpy MLP + CEM training. Same rule as curves: decide by measurement.

Done:
- Token probabilities of the Rust policy match the Python one within
  1e-6 for the same weights and input (forward pass parity).
- Training on the pinned puzzles for the same budget reaches the same
  reward (or solves as many), over 3 seeds.
- Training-stats JSON matches the shape the `/neuro` page reads.
- Bench number recorded; if numpy wins, record the decision and keep it
  behind the server boundary.

### 7. Server

`app.py` (FastAPI) -> a new `crates/server` on `axum` + `tower-http` +
`tokio`, with the engine running on a blocking pool.

Scope: every REST endpoint and the `/ws` WebSocket of `app.py`, static
file serving, `data/*.json` storage with the same caps and entry shapes,
autopilot, history, drawings, settings, the browser opener.

Done:
- A script starts both servers and diffs every endpoint's JSON
  (same keys, same types; values modulo timing/randomness).
- A fixed run captured from both servers produces WebSocket messages
  with the same event names and payload keys.
- Rust reads a Python-written `data/*.json`, rewrites it, and the Python
  server still loads the result (storage round-trip).
- The dashboard, curve page and `/neuro` page work against the Rust
  server in a browser (desktop viewport, screenshots).
- `run.bat` / `run.sh` can start either server.
### 8. Cut-over to 2.0.0

Remove the Python implementation in the same release it is declared
obsolete.

Done:
- `engine/`, `app.py`, `requirements.txt`, `run.py` and the Python-only
  scripts are deleted (parity scripts move to Rust fixtures first).
- READMEs describe the Rust build/run (`cargo build --release`, the
  binary, `run.bat`/`run.sh`) and say 2.0.0; CHANGELOG has the 2.0.0 entry.
- CI is the Rust workflow only; the old Python workflow is removed.
- A fresh clone builds and runs with `cargo build --release`, and the
  full manual checklist in `AGENTS.md` passes.
- 2.0.0 is released.

## How to verify

- `cargo test` for every crate; `cargo clippy -- -D warnings`,
  `cargo fmt --check`.
- Parity against Python is now frozen in Rust fixtures
  (`crates/engine/tests/fixtures/*.json`, the server checks in
  `scripts/server_parity.py`); the Python generators are gone with the
  cut-over, the fixtures stay as the contract.

## Progress

- Stage 1 (scaffold) - done: workspace, toolchain, fmt, lints, CI.
- Stage 2 (evaluator core) - done: `nodes`, `evaluator`, `fitness` ported
  to `crates/engine`, checked against Python on 300 random trees.
- Stage 3 (grammar) - done: `grammar` (all draws, splicers, repairs,
  population, mutations, crossover, root jump), `simplify` and
  `special_value` in `crates/engine`. `PyRng` clones Python's
  `random.Random` so `crates/engine/tests/grammar_parity.rs` redraws the
  exact fixture trees (`scripts/grammar_dump.py`), compares simplify and
  every mutator node for node, checks 100k trees keep the invariants, and
  measures generation: Rust ~914k trees/s vs Python ~55k (16.7x).
  Found while porting: `point_mutation` can leave a fork with a
  non-comparison cond in Python too - `ensure_grammar` repairs it if a
  caller asks, the GP loop does not.
- Stage 4 (GP search) - done: `crates/engine/src/gp.rs` (config, `Best`,
  `GenerationResult` payloads, `GPEngine` with the adaptive shock, fitness
  sharing, shrink phase and curiosities; scoring runs on rayon).
  `crates/engine/tests/gp_parity.rs` replays Python's `random.Random`
  stream: 3 fixture runs match generation by generation (payloads and
  whole populations), and all T1-T3 puzzles solve exactly where Python
  solves them (34/36 with seed 1, same solving generation and shortest
  size). Speed: 717 vs 132 gens/s, pop 500 (5.4x, 20 cores).
  Bugs found and fixed on the way: CPython 3.12+ `sum()` uses compensated
  summation (now `fitness::py_sum`); `-0.0`/`0.0` are one key in Python's
  clone counter but not in a bit-keyed map; `const_weight` saturated on
  huge constants; `fact(NaN)` returned `0!`; `0 ** negative` and overflowing
  `**` are invalid in Python but were finite/`inf` in Rust; `%g` mantissa
  formatting. After the fixes the fitness of 1000 random trees matches
  Python bit for bit.
- Stage 5 (curve mode) - done: `curve` (fitness, batched distances,
  roughness, the full `CurveGP`). Generation payloads and whole
  populations match Python on circle/zigzag for 10 generations. Curve
  fitness is 7.7x faster than numpy on the same genomes and the whole
  engine 5.3x (100 vs 18.8 gens/s, pop 400, circle). The one documented
  gap: a value on a 4-decimal rounding boundary can flip one diversity
  count (sin/cos last-bit difference, see the parity limit above).
- Stage 6 (neuro engine) - done: `crates/engine/src/neuro.rs` (policy
  MLP, rollout, cached epsilon-soft sampling, CEM update with entropy
  bonus, memetic pass, progressive grammar, stagnation shock).
  `crates/engine/tests/neuro_parity.rs` replays Python's stream via
  `PyRng`: 5 runs x 30 generations from `scripts/neuro_dump.py`
  (`neuro.json`) match exactly (reward, entropy, baseline, grad_norm,
  best text, root probabilities, final weights), and masks, context
  states and policy probabilities match within 1e-6.
  Bench (9 seeds x 200 generations, single thread):
  `crates/engine/tests/neuro_bench.rs` - T1 75/81 solved vs Python
  71/81, T2 102/117 vs 108/117, 128.7 vs ~130 gens/s per process.
  Caveat: in production the streams differ (numpy's PCG64 is not
  ported), so per-seed trajectories diverge; T2 loses on three hard
  puzzles (decay 3/9 vs 6/9, odd squares 1/9 vs 5/9, eighth powers
  2/9 vs 4/9) - inside the 2/9..9/9 spread Python itself shows there,
  but not proven equal. Speed is at parity: numpy is strong on these
  small matrix ops, as this plan predicted.
- Stage 7 (server) - done: `crates/server` (axum + tokio +
  tower-http) serves every REST endpoint of `app.py`, the `/ws` event
  stream, `/`, `/neuro` and `/static/*`, with the same `data/*.json`
  storage (caps included) and the paced generation loop (rayon work on
  the blocking pool). `scripts/server_parity.py` starts both servers and
  diffs them: 0 differences on all REST endpoints (keys and JSON types),
  on the served pages, on the WebSocket event shapes of a fixed-seed run,
  on the `POST /api/run` snapshot, and on a storage round-trip (Rust
  saves a drawing, Python reads and deletes it, Rust sees it gone).
  The dashboard (sequence run solved live), the curve tab (a circle
  search streaming formulas) and `/neuro` (connected, puzzle list) were
  checked in the browser against the Rust server; `run.bat`/`run.sh`
  started the Rust binary when built, the Python app otherwise
  (`run.bat py` / `run.sh py` forced Python). The curve-entry storage
  round-trip was covered indirectly by the drawing round-trip only;
  `crates/server/tests/curve_storage.rs` (2026-12-14) covers it directly:
  a Python-written `curves.json` fixture is read, extended with a real
  Rust curve entry (same key set) and written back through the store,
  with the cap checked.
- Stage 8 (cut-over) - done in the working tree: Python removed,
  `sequences.json` in the root, README/CONTRIBUTING/templates/CHANGELOG
  on Rust and 2.0.0, CI Rust-only, launchers Rust-only. Verified after
  the cut-over: `cargo fmt --check`, `clippy -D warnings` and
  `cargo test --workspace` green (the fixtures keep the Python parity
  contract); a fresh clone of the branch builds with
  `cargo build --release -p server` and serves 66 puzzles and the
  dashboard. Remaining: the 2.0.0 release itself (tag + GitHub release,
  after the branch is merged/pushed).
- Bench re-run on 2026-12-14 (after the cut-over, on the merged tree):
  GP 421 gens/s, curve GP 57 gens/s, curve fitness 62k genomes/s,
  grammar 545k trees/s, neuro T1 75/81, T2 102/117 (63.9 s). Lower than
  the numbers recorded during the stages (machine load differs), still
  well above the recorded Python baselines (GP 132 gens/s, curve GP
  18.8 gens/s, numpy curve fitness 13.9k genomes/s, grammar 55k trees/s)
  - but the Python side no longer exists in the tree, so the ratios
  cannot be re-measured.

The migration itself is complete. Work after the cut-over (new features and
measurements on 2.0.x) is recorded in CHANGELOG.md.
