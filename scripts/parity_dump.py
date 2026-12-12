"""Generate random trees, dump them as JSON, print the Python results as JSON.

Run from the repo root:  python scripts/parity_dump.py > parity.json
Then check the Rust side reads and scores the same trees.
"""

import json
import math
import random

from engine.evaluator import evaluate, evaluate_all
from engine.fitness import score_candidate
from engine.nodes import (
    VAR,
    BinOp,
    Const,
    If,
    Neg,
    UnOp,
    from_dict,
    to_dict,
)

BIN_OPS = ("+", "-", "*", "/", "mod", "^", "<", ">")
# sin/cos/tan are left out on purpose: their libm implementations differ
# between Rust and Python at large arguments (argument reduction), so they
# cannot match bit-for-bit. Everything else must.
UNARY = ("sqrt", "cbrt", "fact", "abs", "floor", "ln")
CONSTS = (0.0, 1.0, 2.0, 3.0, -1.0, -3.0, 0.5, -0.5, 1.5, 10.0, 100.0)


def rand_tree(rng, depth):
    if depth <= 0 or rng.random() < 0.3:
        return VAR if rng.random() < 0.5 else Const(rng.choice(CONSTS))
    kind = rng.random()
    if kind < 0.5:
        return BinOp(rng.choice(BIN_OPS), rand_tree(rng, depth - 1), rand_tree(rng, depth - 1))
    if kind < 0.75:
        return UnOp(rng.choice(UNARY), rand_tree(rng, depth - 1))
    if kind < 0.85:
        return Neg(rand_tree(rng, depth - 1))
    return If(rand_tree(rng, depth - 1), rand_tree(rng, depth - 1), rand_tree(rng, depth - 1))


def enc(value):
    """JSON-safe float: non-finite numbers become tags."""
    if value is None:
        return None
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return value


def main():
    rng = random.Random(7)
    cases = []
    for _ in range(1000):
        tree = rand_tree(rng, 3)
        seq = [float(rng.randint(1, 20)) for _ in range(rng.randint(1, 6))]
        score = score_candidate(tree, seq, 0.02)
        # Same n range as evaluate_all (n = 1..len(seq)), so the point
        # check never hits a term the sequence check has not seen.
        at = float(rng.randint(1, len(seq)))
        cases.append({
            "tree": to_dict(tree),
            "seq": seq,
            "at": at,
            "evaluate": enc(evaluate(tree, at)),
            "evaluate_all": None if evaluate_all(tree, len(seq)) is None
            else [enc(v) for v in evaluate_all(tree, len(seq))],
            "fitness": enc(score.fitness),
            "error": enc(score.error),
            "exact": score.exact,
            "size": score.size,
        })
    print(json.dumps(cases, ensure_ascii=False))


if __name__ == "__main__":
    main()
