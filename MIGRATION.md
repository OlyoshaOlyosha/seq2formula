# Porting plan: Python -> Rust

Target: stage by stage, no big-bang rewrite. The Python engine stays the
reference until the Rust tests prove parity for a piece. Branch
`dev`; the full switch is meant to land as **2.0.0**.

## Ground rules

- One piece at a time: port a pure function or module, prove it with the
  same tests, then wire it in behind a flag.
- Parity before deletion: a Python module is removed only when its Rust
  twin passes the mirrored tests (same inputs, same outputs).
- The JSON protocol between the server and the dashboard does not change
  until the server itself moves.

## Stages

1. **Scaffold** (done): Cargo workspace, toolchain, fmt, lints, gitignore.
2. **Evaluator core** - `engine/nodes.py` + `engine/evaluator.py` ->
   `crates/engine`. Pure math, no numpy; this is where Rust pays off most
   (tree walks, Python object overhead).
3. **Grammar + fitness** - `engine/grammar.py`, `engine/fitness.py`
   (score_candidate already has a verified port on `rust-port/score-candidate`
   to lift into the crate).
4. **GP search** - `engine/gp.py` on `rayon`.
5. **Curve mode** - `engine/curve.py`. numpy is strong here: port only
   after measuring that the Rust version is not slower.
6. **Neuro engine** - `engine/neuro.py` (numpy MLP; revisit later).
7. **Server** - `app.py` FastAPI -> `axum` + `tower-http`, same REST/WS
   contract, static/ still served.
8. **Cut over** - Python removed, README/CHANGELOG say 2.0.0.

## How to verify

- `cargo test` for every crate; `cargo clippy -- -D warnings`,
  `cargo fmt --check`.
- Cross-check against Python with pytest fixtures shared by both sides
  (the recordings on `rust-port/score-candidate` are a good start).
- `scripts/bench.py` for before/after numbers.
