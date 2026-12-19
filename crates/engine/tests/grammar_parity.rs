//! Grammar parity against the Python reference.
//!
//! `crates/engine/tests/fixtures/grammar.json` is produced by
//! `PYTHONPATH=. python scripts/grammar_dump.py`. Each op set records 500
//! trees drawn by Python's `random.Random(1234)` with `random_tree`, their
//! Python `simplify` results, the mutator outputs (raw and repaired) and a
//! seeded `initial_population`. This test re-draws the same trees with the
//! `PyRng` clone and compares everything node for node.

// Test code may panic on bad fixtures - that is a test failure, not a crash.
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use engine::grammar::{
    BINARY_OPS, CMP_OPS, HALF_CONSTS, LARGE_CONSTS, MAX_INIT_DEPTH, PyRng, ensure_grammar,
    initial_population, point_mutation, random_tree, shrink_mutation, subtree_mutation,
};
use engine::nodes::{BinOpKind, Node, UnaryFn, simplify};
use serde_json::Value;

fn fixtures() -> Value {
    let raw = include_str!("fixtures/grammar.json");
    serde_json::from_str(raw).expect("grammar.json is valid JSON")
}

fn ops(names: &[Value]) -> Vec<BinOpKind> {
    names.iter().map(|v| BinOpKind::from_str_opt(v.as_str().unwrap()).unwrap()).collect()
}

fn funcs(names: &[Value]) -> Vec<UnaryFn> {
    names.iter().map(|v| UnaryFn::from_str_opt(v.as_str().unwrap()).unwrap()).collect()
}

fn floats(values: &[Value]) -> Vec<f64> {
    values.iter().map(|v| v.as_f64().unwrap()).collect()
}

fn node(value: &Value) -> Node {
    Node::from_json(value).expect("fixture tree parses")
}

#[test]
fn random_trees_and_simplify_match_python() {
    let data = fixtures();
    for set in data["op_sets"].as_array().unwrap() {
        let name = set["name"].as_str().unwrap();
        let op_set = ops(set["ops"].as_array().unwrap());
        let func_set = funcs(set["funcs"].as_array().unwrap());
        let specials = floats(set["specials"].as_array().unwrap());
        let mut rng = PyRng::new(1234);
        for (i, case) in set["trees"].as_array().unwrap().iter().enumerate() {
            let depth = case["depth"].as_u64().unwrap() as usize;
            let grow = case["method"].as_str().unwrap() == "grow";
            let tree = random_tree(
                &mut rng, depth, grow, &op_set, &func_set, &specials, false, false, false, false,
            );
            assert_eq!(tree, node(&case["tree"]), "{name}: tree {i} differs from Python");
            assert_eq!(tree.size(), case["size"].as_u64().unwrap() as usize);
            let simplified = simplify(&tree, &op_set);
            assert_eq!(
                simplified,
                node(&case["simplified"]),
                "{name}: simplify of tree {i} differs from Python\n  tree: {}\n  rust: {}\n  py:   {}",
                tree.to_text(),
                simplified.to_text(),
                node(&case["simplified"]).to_text()
            );
        }
    }
}

#[test]
fn mutators_match_python() {
    let data = fixtures();
    for set in data["op_sets"].as_array().unwrap() {
        let name = set["name"].as_str().unwrap();
        let op_set = ops(set["ops"].as_array().unwrap());
        let func_set = funcs(set["funcs"].as_array().unwrap());
        let specials = floats(set["specials"].as_array().unwrap());
        // Replay the generator's RNG state: trees first, then the mutators.
        let mut rng = PyRng::new(1234);
        for case in set["trees"].as_array().unwrap() {
            let depth = case["depth"].as_u64().unwrap() as usize;
            let grow = case["method"].as_str().unwrap() == "grow";
            let _ = random_tree(
                &mut rng, depth, grow, &op_set, &func_set, &specials, false, false, false, false,
            );
        }
        for (i, case) in set["mutated"].as_array().unwrap().iter().enumerate() {
            let tree = node(&case["tree"]);
            let op = case["op"].as_str().unwrap();
            let out = match op {
                "point_mutation" => point_mutation(&mut rng, &tree, &op_set, &func_set, &specials),
                "subtree_mutation" => subtree_mutation(
                    &mut rng,
                    &tree,
                    MAX_INIT_DEPTH,
                    &op_set,
                    &func_set,
                    &specials,
                    false,
                    false,
                    false,
                    false,
                ),
                "shrink_mutation" => shrink_mutation(&mut rng, &tree, &specials),
                other => panic!("unknown mutator {other}"),
            };
            assert_eq!(out, node(&case["out"]), "{name}: {op} {i} differs from Python");
            let repaired = ensure_grammar(&out, &mut rng, &op_set, &func_set, false, false, false);
            assert_eq!(
                repaired,
                node(&case["repaired"]),
                "{name}: ensure_grammar after {op} {i} differs from Python"
            );
        }
    }
}

#[test]
fn initial_population_matches_python() {
    let data = fixtures();
    for set in data["op_sets"].as_array().unwrap() {
        let name = set["name"].as_str().unwrap();
        let op_set = ops(set["ops"].as_array().unwrap());
        let func_set = funcs(set["funcs"].as_array().unwrap());
        let specials = floats(set["specials"].as_array().unwrap());
        let mut rng = PyRng::new(99);
        let pop = initial_population(
            &mut rng, 20, 6, &op_set, &func_set, &specials, false, false, false, false,
        );
        let expected: Vec<Node> = set["population"].as_array().unwrap().iter().map(node).collect();
        assert_eq!(pop, expected, "{name}: initial_population differs from Python");
    }
}

#[test]
fn hundred_thousand_trees_keep_the_invariants() {
    // The stage gate: 100k random trees over every op set satisfy the
    // grammar invariants - ^ legality, if-cond is a comparison, and no
    // disabled feature ever appears.
    let op_sets: Vec<(Vec<BinOpKind>, Vec<UnaryFn>, Vec<f64>)> = vec![
        (BINARY_OPS.to_vec(), vec![], vec![]),
        (
            BINARY_OPS.iter().copied().chain(CMP_OPS).collect(),
            UnaryFn::ALL.to_vec(),
            vec![engine::nodes::PI, engine::nodes::E],
        ),
    ];
    let mut rng = engine::grammar::StdRng::new(2024);
    let mut checked = 0usize;
    for (ops, funcs, specials) in &op_sets {
        for i in 0..50_000 {
            let tree = random_tree(
                &mut rng,
                2 + i % 6,
                i % 2 == 0,
                ops,
                funcs,
                specials,
                false,
                false,
                false,
                false,
            );
            check_invariants(&tree, ops, funcs);
            checked += 1;
        }
    }
    assert_eq!(checked, 100_000);
}

fn check_invariants(node: &Node, ops: &[BinOpKind], funcs: &[UnaryFn]) {
    match node {
        Node::BinOp(op, left, right) => {
            assert!(ops.contains(op), "disabled op {op:?} appeared");
            if *op == BinOpKind::Pow {
                assert!(
                    engine::grammar::pow_legal(left, right),
                    "^ with an illegal exponent: {}",
                    node.to_text()
                );
            }
            check_invariants(left, ops, funcs);
            check_invariants(right, ops, funcs);
        }
        Node::If(cond, then, otherwise) => {
            assert!(engine::grammar::if_enabled(ops), "if without comparisons");
            assert!(
                matches!(&**cond, Node::BinOp(op, _, _) if CMP_OPS.contains(op)),
                "if-cond is not a comparison: {}",
                cond.to_text()
            );
            check_invariants(cond, ops, funcs);
            check_invariants(then, ops, funcs);
            check_invariants(otherwise, ops, funcs);
        }
        Node::UnOp(name, child) => {
            assert!(funcs.contains(name), "disabled function {name:?} appeared");
            check_invariants(child, ops, funcs);
        }
        Node::Neg(child) => check_invariants(child, ops, funcs),
        Node::Prev => panic!("prev appeared without recurrence"),
        // The sum chip is off in every parity run.
        Node::Sum(_) => panic!("sum appeared without the sum chip"),
        Node::Const(_) | Node::Var => {}
    }
}

#[test]
fn bench_generation() {
    // Not a gate: prints the throughput to compare with the recorded
    // Python baseline. Run with --release --nocapture.
    if cfg!(debug_assertions) {
        return;
    }
    let ops: Vec<BinOpKind> = BINARY_OPS.iter().copied().chain(CMP_OPS).collect();
    let funcs = UnaryFn::ALL.to_vec();
    let specials = [engine::nodes::PI, engine::nodes::E];
    let trees = 20_000u32;
    let mut rng = engine::grammar::StdRng::new(1);
    let start = std::time::Instant::now();
    for i in 0..trees {
        let tree = random_tree(
            &mut rng,
            2 + (i as usize) % 6,
            i % 2 == 0,
            &ops,
            &funcs,
            &specials,
            false,
            false,
            false,
            false,
        );
        std::hint::black_box(tree);
    }
    let elapsed = start.elapsed().as_secs_f64();
    println!("rust: {:.0} trees/s ({elapsed:.2}s for {trees})", f64::from(trees) / elapsed);
}

#[test]
fn constants_match_python() {
    let data = fixtures();
    assert_eq!(
        BINARY_OPS.map(BinOpKind::as_str).to_vec(),
        data["binary_ops"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect::<Vec<_>>()
    );
    assert_eq!(floats(data["half_consts"].as_array().unwrap()), HALF_CONSTS.to_vec());
    assert_eq!(floats(data["large_consts"].as_array().unwrap()), LARGE_CONSTS.to_vec());
    let (ela, elb) =
        (data["exp_range"][0].as_i64().unwrap(), data["exp_range"][1].as_i64().unwrap());
    assert_eq!((ela, elb), engine::grammar::EXP_RANGE);
    let (bla, blb) =
        (data["base_range"][0].as_i64().unwrap(), data["base_range"][1].as_i64().unwrap());
    assert_eq!((bla, blb), engine::grammar::BASE_RANGE);
    assert_eq!(data["max_init_depth"].as_u64().unwrap() as usize, MAX_INIT_DEPTH);
    assert_eq!(data["specials"]["pi"].as_f64(), engine::grammar::special_value("pi"));
    assert_eq!(data["specials"]["e"].as_f64(), engine::grammar::special_value("e"));
    assert!(data["specials"]["nope"].is_null());
    assert!(engine::grammar::special_value("nope").is_none());
    // CMP_OPS is the comparison subset of the op set
    assert!(CMP_OPS.iter().all(|op| !BINARY_OPS.contains(op)));
}
