"""Dump grammar parity data: random trees per op set, invariants, simplify, specials.

Run from the repo root:  python scripts/grammar_dump.py > crates/engine/tests/fixtures/grammar.json

The Rust side (crates/engine/tests/grammar_parity.rs) regenerates the same
trees with the same RNG and checks the same invariants, then compares
simplify / special_value against the recorded Python results.
"""

import json
import random
import sys

from engine import grammar as g
from engine.nodes import (
    CMP_OPS,
    VAR,
    BinOp,
    Const,
    If,
    Neg,
    UnOp,
    from_dict,
    simplify,
    size,
    special_value,
    to_dict,
)

# (name, ops, funcs, specials) - the op sets the dashboard can enable.
OP_SETS = [
    ("v1", ("+", "-", "*", "/", "^", "mod"), (), ()),
    ("no_pow", ("+", "-", "*", "/", "mod"), (), ()),
    ("funcs", ("+", "-", "*", "/", "^", "mod"), ("sqrt", "abs", "fact"), ()),
    ("specials", ("+", "-", "*", "/", "^", "mod"), (), (3.141592653589793, 2.718281828459045)),
    ("cmp", ("+", "-", "*", "/", "^", "mod", "<", ">"), (), ()),
    ("all", ("+", "-", "*", "/", "^", "mod", "<", ">"),
     ("sqrt", "cbrt", "fact", "abs", "floor", "sin", "cos", "tan", "ln"),
     (3.141592653589793, 2.718281828459045)),
]

TREES = 500  # per op set; the Rust test runs 100k invariant checks itself


def violated(node, ops, funcs):
    """Grammar invariants, as a list of violation strings (empty = valid)."""
    out = []

    def walk(n, in_cond):
        if isinstance(n, BinOp):
            if in_cond and n.op not in CMP_OPS:
                out.append("cond-not-cmp")
            if n.op == "^" and not g._pow_legal(n.left, n.right):
                out.append("pow-illegal")
            if n.op not in ops:
                out.append(f"op-not-enabled:{n.op}")
            walk(n.left, False)
            walk(n.right, False)
        elif isinstance(n, If):
            if not any(op in CMP_OPS for op in ops):
                out.append("if-not-enabled")
            if not (isinstance(n.cond, BinOp) and n.cond.op in CMP_OPS):
                out.append("cond-not-cmp-node")
            walk(n.cond, True)
            walk(n.then, False)
            walk(n.otherwise, False)
        elif isinstance(n, UnOp):
            if n.name not in funcs:
                out.append(f"func-not-enabled:{n.name}")
            walk(n.child, False)
        elif isinstance(n, Neg):
            walk(n.child, False)

    walk(node, False)
    return out


def main():
    data = {"op_sets": []}
    for name, ops, funcs, specials in OP_SETS:
        rng = random.Random(1234)
        trees = []
        for i in range(TREES):
            depth = 2 + i % 5
            method = "full" if i % 2 == 0 else "grow"
            tree = g.random_tree(rng, depth, method, ops, funcs, specials)
            bad = violated(tree, ops, funcs)
            if bad:
                print(f"INVARIANT BROKEN {name}: {bad}", file=sys.stderr)
            trees.append({
                "tree": to_dict(tree),
                "depth": depth,
                "method": method,
                "size": size(tree),
                # Python's simplify result, compared by Rust
                "simplified": to_dict(simplify(tree, ops)),
            })
        # the mutators must keep the invariants too
        mutated = []
        for tree in [from_dict(t["tree"]) for t in trees[:100]]:
            for fn, kwargs in (
                (g.point_mutation, {"ops": ops, "funcs": funcs, "specials": specials}),
                # subtree_mutation repairs its splice (^ and if-cond); the
                # bare point/shrink mutators can leave a non-comparison cond
                # (a known Python quirk, gp.py does not re-check it either)
                (g.subtree_mutation, {"ops": ops, "funcs": funcs, "specials": specials}),
                (g.shrink_mutation, {"specials": specials}),
            ):
                out = fn(rng, tree, **kwargs)
                repaired = g.ensure_grammar(out, rng, ops, funcs, specials)
                mutated.append({"tree": to_dict(tree), "op": fn.__name__,
                                "out": to_dict(out), "repaired": to_dict(repaired),
                                "bad": violated(out, ops, funcs),
                                "bad_repaired": violated(repaired, ops, funcs)})
        # initial_population is deterministic per seed
        rng2 = random.Random(99)
        pop = g.initial_population(rng2, 20, 6, ops, funcs, specials)
        data["op_sets"].append({
            "name": name,
            "ops": list(ops),
            "funcs": list(funcs),
            "specials": list(specials),
            "trees": trees,
            "mutated": mutated,
            "population": [to_dict(t) for t in pop],
        })
    data["specials"] = {"pi": special_value("pi"), "e": special_value("e"),
                        "nope": special_value("nope")}
    data["exp_range"] = list(g.EXP_RANGE)
    data["base_range"] = list(g.BASE_RANGE)
    data["max_init_depth"] = g.MAX_INIT_DEPTH
    data["if_node_p"] = g.IF_NODE_P
    data["unary_node_p"] = g.UNARY_NODE_P
    data["special_const_p"] = g.SPECIAL_CONST_P
    data["half_const_p"] = g.HALF_CONST_P
    data["large_const_p"] = g.LARGE_CONST_P
    data["const_range"] = list(g.CONST_RANGE)
    data["half_consts"] = list(g.HALF_CONSTS)
    data["large_consts"] = list(g.LARGE_CONSTS)
    data["binary_ops"] = list(g.BINARY_OPS)
    print(json.dumps(data, ensure_ascii=False))


if __name__ == "__main__":
    main()
