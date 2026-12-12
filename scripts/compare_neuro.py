"""Per-puzzle solve comparison: run the Rust bench data and Python side by side.

Prints, for each puzzle, how many seeds each engine solved, so a real gap
is visible instead of a total.
"""

import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.bench_neuro import load_puzzles, run_one  # noqa: E402

SEEDS = list(range(9))
GENS = 200


def rust_side():
    """Run the Rust bench with per-puzzle output."""
    out = subprocess.run(
        ["cargo", "test", "-p", "engine", "--release", "--test",
         "neuro_bench", "--", "--ignored", "--nocapture", "bench_neuro_per_puzzle"],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    rows = {}
    for line in out.stdout.splitlines():
        if line.startswith("PUZZLE "):
            _, name, solved = line.split(" ", 2)
            rows[name] = int(solved)
    if not rows:
        print(out.stdout[-3000:])
        print(out.stderr[-3000:])
    return rows


def python_side(tier):
    jobs = [(p["name"], p["terms"], s, GENS) for p in load_puzzles(tier) for s in SEEDS]
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(run_one, jobs))
    rows = {}
    for r in results:
        rows.setdefault(r["name"], 0)
        rows[r["name"]] += 1 if r["solved"] else 0
    return rows


def main():
    rust = rust_side()
    for tier in (1, 2):
        py = python_side(tier)
        for name, n in py.items():
            print(f"T{tier} {name}: python {n}/9  rust {rust.get(name, '?')}/9")


if __name__ == "__main__":
    main()
