"""Dump T1-T3 solve results from the Python GP engine.

Run from the repo root:
    PYTHONPATH=. python scripts/solve_dump.py > crates/engine/tests/fixtures/solve_t123.json

`crates/engine/tests/gp_parity.rs` replays every puzzle with the same seed
through the `PyRng` clone and requires the same solved flag and the same
solving generation - the Rust engine must not solve less than Python.
"""

import json

from engine.gp import GPConfig, GPEngine

GENERATIONS = 100
SEED = 1


def main() -> None:
    puzzles = json.load(open("engine/sequences.json", encoding="utf-8"))["puzzles"]
    runs = []
    for puzzle in puzzles:
        if puzzle["tier"] > 3:
            continue
        seq = [float(v) for v in puzzle["terms"]]
        engine = GPEngine(seq, GPConfig(seed=SEED, max_generations=GENERATIONS))
        for _ in range(GENERATIONS):
            if engine.done:
                break
            engine.step()
        runs.append({
            "id": puzzle["id"],
            "tier": puzzle["tier"],
            "seq": seq,
            "solved": engine.solved,
            "solved_gen": engine.solved_gen,
            "shortest_size": None if engine.shortest_exact is None
            else engine.shortest_exact.score.size,
            "best_error": engine.best_ever.score.error,
        })
    print(json.dumps(runs))


if __name__ == "__main__":
    main()
