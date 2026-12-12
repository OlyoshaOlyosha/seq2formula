"""Dump the Python neuro engine's behavior for the Rust parity tests.

Writes one JSON document with everything the Rust port must reproduce:
the vocabulary layout, per-stage token masks, legal-token masks for every
(budget, mode, stage), the initial policy weights, context state vectors
and the policy's raw forward probabilities, plus N generations of
training payloads (minus the timing) with the final policy weights.

Usage: PYTHONPATH=. python scripts/neuro_dump.py > crates/engine/tests/fixtures/neuro.json
"""

import json
import math

import numpy as np

from engine.neuro import NeuroConfig, NeuroEngine, MASK_CMP, MASK_NORMAL, MASK_POW

GENS = 30
SEED = 1
TERMS = [
    [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    [1, 3, 5, 7, 9, 11, 13, 15, 17, 19],
    [2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    [3, 6, 9, 12, 15, 18, 21, 24, 27, 30],
    [1, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125,
     0.00390625, 0.001953125],
]


def flat(a):
    return [float(v) for v in np.asarray(a, dtype=float).ravel()]


def clean(v):
    """JSON-safe: NaN/inf become tagged strings."""
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if math.isinf(v):
            return "inf" if v > 0 else "-inf"
        return v
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    return v


def engine_block(eng):
    cfg = eng.cfg
    weights = {}
    for name in ("w1", "b1", "w2", "b2", "w3", "b3"):
        a = np.asarray(getattr(eng.policy, name), dtype=float)
        weights[name] = {"shape": list(a.shape), "data": flat(a)}

    masks = {}
    for budget in range(1, cfg.max_depth + 1):
        for mode, mode_name in ((MASK_NORMAL, "normal"),
                                (MASK_POW, "pow"), (MASK_CMP, "cmp")):
            for stage in range(eng.max_stage + 1):
                masks[f"{budget}:{mode_name}:{stage}"] = flat(
                    eng._legal_mask(budget, mode, stage))

    states = {}
    fwd = {}  # first state key of each unique input row -> probabilities
    seen = set()
    for budget in range(0, cfg.max_depth + 1):
        for slot in range(6):
            for last_id in range(len(eng.vocab)):
                sv = np.asarray(eng._state_vec(budget, slot, last_id),
                                dtype=float)
                key = f"{budget}:{slot}:{last_id}"
                states[key] = flat(sv)
                row = tuple(states[key])
                if row not in seen:
                    seen.add(row)
                    p, _ = eng.policy.forward(sv[None, :])
                    fwd[key] = flat(p[0])
    return {
        "vocab": list(eng.vocab),
        "const_ids": list(eng.const_ids),
        "exp_ids": list(eng.exp_ids),
        "tok_stage": {str(k): v for k, v in eng._tok_stage.items()},
        "max_stage": eng.max_stage,
        "progressive": eng.progressive,
        "in_dim": eng.in_dim,
        "puzzle_feats": flat(eng.puzzle_feats),
        "weights": weights,
        "masks": masks,
        "states": states,
        "forward": fwd,
    }


def run(terms):
    eng = NeuroEngine([float(v) for v in terms], NeuroConfig(seed=SEED))
    block = engine_block(eng)
    gens = []
    for _ in range(GENS):
        res = eng.step()
        stats = dict(res.stats)
        root_probs = stats.pop("root_probs")
        gens.append({
            "gen": res.gen,
            "best": res.best.payload(),
            "new_best": res.new_best,
            "solved_now": res.solved_now,
            "solved": res.solved,
            "shock": res.shock,
            "top": res.top,
            "stats": clean(stats),
            "root_probs": [[t, float(p)] for t, p in root_probs],
        })
    final = {}
    for name in ("w1", "b1", "w2", "b2", "w3", "b3"):
        final[name] = flat(getattr(eng.policy, name))
    return {"engine": block, "gens": gens, "final_weights": final,
            "solved": eng.solved,
            "best_error": eng.best_ever.score.error if eng.best_ever else "nan"}


def main():
    out = {"seed": SEED, "config": {
        "population": 256, "max_depth": 6, "lr": 0.02, "entropy_beta": 0.02,
        "baseline_decay": 0.9, "parsimony": 0.001,
    }, "runs": [run(t) for t in TERMS]}
    print(json.dumps(clean(out)))


if __name__ == "__main__":
    main()
