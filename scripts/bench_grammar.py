"""Benchmark tree generation: Python grammar vs the Rust crate.

Usage (from the repo root):
    PYTHONPATH=. python scripts/bench_grammar.py            # Python only
    PYTHONPATH=. python scripts/bench_grammar.py --rust     # Rust via cargo test --release

The Rust number comes from `cargo test -p engine --release --test grammar_parity
bench_generation -- --nocapture`, which prints trees/second.
"""

import random
import sys
import time

from engine import grammar as g

OPS = ("+", "-", "*", "/", "^", "mod", "<", ">")
FUNCS = ("sqrt", "cbrt", "fact", "abs", "floor", "sin", "cos", "tan", "ln")
SPECIALS = (3.141592653589793, 2.718281828459045)
TREES = 20_000


def run_python() -> float:
    rng = random.Random(1)
    start = time.perf_counter()
    for i in range(TREES):
        g.random_tree(rng, 2 + i % 6, i % 2 == 0, OPS, FUNCS, SPECIALS)
    elapsed = time.perf_counter() - start
    print(f"python: {TREES / elapsed:,.0f} trees/s ({elapsed:.2f}s for {TREES})")
    return TREES / elapsed


def main() -> None:
    run_python()
    if "--rust" in sys.argv:
        print("run: cargo test -p engine --release --test grammar_parity "
              "bench_generation -- --nocapture")


if __name__ == "__main__":
    main()
