"""Benchmark curve fitness: Python (numpy) vs the Rust crate.

Usage (from the repo root):
    PYTHONPATH=. python scripts/bench_curve.py
    cargo test -p engine --release --test curve_parity bench_curve_fitness -- --ignored --nocapture

Both score the same fixture genomes (from scripts/curve_dump.py) against
their targets, 20 repetitions.
"""

import json
import time

from engine.curve import CurveConfig, CurveGP
from engine.nodes import from_dict, simplify
from scripts.sweep_curves import presets

REPS = 20


def main() -> None:
    data = json.load(open("crates/engine/tests/fixtures/curve.json", encoding="utf-8"))
    parsimony = data["parsimony"]
    cases = [c for c in data["cases"] if c.get("batched") is None]
    gp = CurveGP([presets()["circle"]], CurveConfig(seed=0, population=1))
    genomes = [tuple((from_dict(x), from_dict(y)) for x, y in c["genome"])
               for c in cases]
    start = time.perf_counter()
    for _ in range(REPS):
        for g in genomes:
            gp._score(g, parsimony)
    elapsed = time.perf_counter() - start
    total = REPS * len(genomes)
    print(f"python curve: {total / elapsed:.2f} genomes/s "
          f"({elapsed:.3f}s for {total})")


if __name__ == "__main__":
    main()
