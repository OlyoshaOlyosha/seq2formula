"""Dump curve-fitness parity cases for the Rust port.

Usage (from the repo root):
    PYTHONPATH=. python scripts/curve_dump.py > crates/engine/tests/fixtures/curve.json

For each preset shape it builds a CurveGP, scores the seeded population with
the per-genome path (`_score`) and records the batched distance/roughness
values of the first generation's curves, so the Rust twin can be compared
value by value.
"""

import json
import math

import numpy as np

from engine.curve import CurveConfig, CurveGP
from engine.nodes import simplify, to_dict
from scripts.sweep_curves import presets

SHAPES = ("circle", "heart", "zigzag")
POPULATION = 30


def tag(value: float) -> float | str:
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value


def main() -> None:
    out = {"parsimony": CurveConfig().parsimony, "cases": []}
    for shape in SHAPES:
        pts = presets()[shape]
        gp = CurveGP([pts], CurveConfig(seed=0, population=POPULATION))
        for genome in gp.population:
            simp = tuple((simplify(x, gp.ops), simplify(y, gp.ops))
                         for x, y in genome)
            sc = gp._score(simp, gp.cfg.parsimony)
            case = {
                "shape": shape,
                "target": pts,
                "genome": [[to_dict(x), to_dict(y)] for x, y in simp],
                "fitness": tag(sc.fitness),
                "error": tag(sc.error),
                "exact": sc.exact,
                "size": sc.size,
                "vkey": sc.vkey.hex() if sc.vkey is not None else "",
                "xs": None if sc.xs is None else sc.xs,
                "ys": None if sc.ys is None else sc.ys,
            }
            out["cases"].append(case)
        # Batched path on the first generation's sampled curves.
        fps = []
        for genome in gp.population:
            simp = tuple((simplify(x, gp.ops), simplify(y, gp.ops))
                         for x, y in genome)
            xs_all, ys_all, _ = gp._sample(simp)
            fps.append((xs_all, ys_all))
        valid = [(xs, ys) for xs, ys in fps if xs is not None]
        if valid:
            curves = np.empty((len(valid), 128, 2))
            for row, (xs, ys) in enumerate(valid):
                curves[row, :, 0] = xs[0]
                curves[row, :, 1] = ys[0]
            d_ct, d_tc = gp._batch_errors(curves, gp.targets[0].array)
            rough = gp._roughness_batch(curves)
            out["cases"].append({
                "shape": shape,
                "batched": True,
                "target": pts,
                "xs": [xs[0] for xs, _ in valid],
                "ys": [ys[0] for _, ys in valid],
                "d_ct": [tag(float(v)) for v in d_ct],
                "d_tc": [tag(float(v)) for v in d_tc],
                "rough": [tag(float(v)) for v in rough],
            })
    print(json.dumps(out))


if __name__ == "__main__":
    main()
