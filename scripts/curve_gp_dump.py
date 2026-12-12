"""Dump curve-engine parity cases for the Rust port.

Usage (from the repo root):
    PYTHONPATH=. python scripts/curve_gp_dump.py > crates/engine/tests/fixtures/curve_gp.json

Runs seeded CurveGP generations on a preset shape and records every
generation's payload plus the whole population, exactly like gp_dump.py
for the sequence engine.
"""

import json
import math

from engine.curve import CurveConfig, CurveGP
from engine.nodes import to_dict
from scripts.sweep_curves import presets

GENERATIONS = 10
POPULATION = 40


def tag(value):
    if value is None:
        return None
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value


def main() -> None:
    out = {"runs": []}
    for shape, seed in (("circle", 1), ("zigzag", 7)):
        gp = CurveGP([presets()[shape]], CurveConfig(seed=seed, population=POPULATION))
        run = {"shape": shape, "target": presets()[shape], "seed": seed, "gens": [],
               "populations": []}
        for _ in range(GENERATIONS):
            res = gp.step()
            payload = res.payload()
            payload["elapsed_ms"] = 0.0  # timing is not comparable
            run["gens"].append(payload)
            run["populations"].append(
                [[[to_dict(x), to_dict(y)] for x, y in genome]
                 for genome in gp.population])
            run.setdefault("vkeys", []).append([
                (lambda sc: sc.vkey.hex() if sc.vkey is not None else "")(
                    gp._score(genome, gp.cfg.parsimony))
                for genome in gp.population])
            run.setdefault("xs_head", []).append([
                (lambda sc: None if sc.xs is None else
                 [round(v, 12) for v in sc.xs[0]][:8])(
                    gp._score(genome, gp.cfg.parsimony))
                for genome in gp.population])
        out["runs"].append(run)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
