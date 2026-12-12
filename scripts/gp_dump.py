"""Dump GP generations from the Python reference engine as JSON.

Run from the repo root:
    PYTHONPATH=. python scripts/gp_dump.py > crates/engine/tests/fixtures/gp.json

`crates/engine/tests/gp_parity.rs` replays the same configs with the
`PyRng` clone and compares every generation's payload (minus timing).
"""

import json

from engine.gp import GPConfig, GPEngine
from engine.nodes import simplify, size, to_text, weighted_size

RUNS = [
    # (name, seq, seed, population, generations, extra config)
    # sin/cos/tan excluded: their libm argument reduction differs between
    # Rust and Python at large args (see MIGRATION.md parity limits).
    ("linear-all", [1.0, 2.0, 4.0, 8.0, 16.0], 3, 60, 12,
     {"allowed_funcs": ("sqrt", "cbrt", "fact", "abs", "floor", "ln"),
      "allowed_consts": None}),
    ("squares", [1.0, 4.0, 9.0, 16.0, 25.0, 36.0], 11, 80, 30, {}),
    ("fib", [1.0, 1.0, 2.0, 3.0, 5.0, 8.0], 5, 60, 12, {"allowed_ops": ("+", "-", "*", "/"),
                                                           "stagnation_window": 5}),
]


def strip(payload: dict) -> dict:
    out = dict(payload)
    out.pop("elapsed_ms", None)
    return out


def main() -> None:
    data = []
    for name, seq, seed, pop, gens, extra in RUNS:
        cfg = GPConfig(population=pop, seed=seed, max_generations=gens, **extra)
        engine = GPEngine(seq, cfg)
        steps = []
        pops = []
        scored_texts = []
        for _ in range(gens):
            steps.append(strip(engine.step().payload()))
            pops.append([[to_text(node), size(node)] for node in engine.population])
            scored_texts.append([[to_text(sn), size(sn), int(weighted_size(sn))] for sn in
                                 (simplify(node, engine.ops) for node in engine.population)])
        data.append({
            "name": name,
            "seq": seq,
            "seed": seed,
            "population": pop,
            "generations": gens,
            "config": {
                "allowed_ops": None if cfg.allowed_ops is None else list(cfg.allowed_ops),
                "allowed_funcs": None if cfg.allowed_funcs is None else list(cfg.allowed_funcs),
                "allowed_consts": None if cfg.allowed_consts is None else list(cfg.allowed_consts),
                "stagnation_window": cfg.stagnation_window,
                "max_depth": cfg.max_depth,
            },
            "steps": steps,
            "populations": pops,
            "scored": scored_texts,
            "curiosities": engine.curiosity_payloads(5),
        })
    print(json.dumps(data, ensure_ascii=False))


if __name__ == "__main__":
    main()
