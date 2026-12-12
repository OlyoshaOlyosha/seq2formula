"""Benchmark the GP engine: Python reference vs the Rust crate.

Usage (from the repo root):
    PYTHONPATH=. python scripts/bench_gp.py
    cargo test -p engine --release --test gp_parity bench_gp -- --ignored --nocapture

Both run the same config: population 500, default settings, the squares
sequence [1, 4, 9, 16, 25, 36], seed 1.
"""

import time

from engine.gp import GPConfig, GPEngine

GENERATIONS = 50


def main() -> None:
    engine = GPEngine([1.0, 4.0, 9.0, 16.0, 25.0, 36.0], GPConfig(seed=1))
    start = time.perf_counter()
    for _ in range(GENERATIONS):
        engine.step()
    elapsed = time.perf_counter() - start
    print(f"python gp: {GENERATIONS / elapsed:.2f} gens/s ({elapsed:.2f}s for {GENERATIONS})")


if __name__ == "__main__":
    main()
