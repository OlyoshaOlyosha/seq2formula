//! Parity with the Python engine on 300 random trees.
//!
//! The fixture is produced by `scripts/parity_dump.py` (run from the repo
//! root with `PYTHONPATH=.`). Each case carries a tree in the JSON form,
//! a target sequence and the Python results; the Rust port must match
//! every one. Regenerate the fixture whenever the AST or evaluator
//! changes on either side.

// Test code: unwrap/expect/panic are the idiomatic failure tools here.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use engine::evaluate;
use engine::fitness::score_candidate;
use engine::nodes::Node;
use serde_json::Value;

#[test]
fn matches_python_on_random_trees() {
    let raw = include_str!("fixtures/parity.json");
    let cases: Vec<Value> = serde_json::from_str(raw).expect("fixture parses");
    assert_eq!(cases.len(), 1000);

    for (i, case) in cases.iter().enumerate() {
        let tree = Node::from_json(&case["tree"]).unwrap_or_else(|e| panic!("case {i}: {e}"));
        let seq: Vec<f64> = case["seq"]
            .as_array()
            .expect("seq is a list")
            .iter()
            .map(|v| v.as_f64().expect("seq number"))
            .collect();

        // evaluate() at one point inside the sequence range.
        let got = evaluate(&tree, case["at"].as_f64().expect("at"));
        let want = num(&case["evaluate"]);
        assert!(same(got, want), "case {i}: evaluate {got} != {want}");

        // evaluate_all() over the sequence length.
        match &case["evaluate_all"] {
            Value::Null => {
                assert_eq!(
                    engine::evaluate_all(&tree, seq.len()),
                    None,
                    "case {i}: evaluate_all should be None"
                );
            }
            Value::Array(values) => {
                let want: Vec<f64> = values.iter().map(num).collect();
                assert_eq!(
                    engine::evaluate_all(&tree, seq.len()),
                    Some(want.clone()),
                    "case {i}: evaluate_all"
                );
            }
            other => panic!("case {i}: bad evaluate_all {other}"),
        }

        // The full score.
        let score = score_candidate(&tree, &seq, 0.02);
        assert!(same(score.fitness, num(&case["fitness"])), "case {i}: fitness");
        assert!(same(score.error, num(&case["error"])), "case {i}: error");
        assert_eq!(score.exact, case["exact"].as_bool().expect("exact"), "case {i}: exact");
        assert_eq!(score.size, case["size"].as_u64().expect("size") as usize, "case {i}: size");
    }
}

/// Decode a number or one of the "nan" / "inf" / "-inf" tags.
fn num(value: &Value) -> f64 {
    match value {
        Value::Number(n) => n.as_f64().expect("float"),
        Value::String(tag) => match tag.as_str() {
            "nan" => f64::NAN,
            "inf" => f64::INFINITY,
            "-inf" => f64::NEG_INFINITY,
            other => panic!("bad number tag {other}"),
        },
        other => panic!("bad number {other}"),
    }
}

/// Exact comparison that treats NaN as equal to NaN. Rust and Python
/// agree bit for bit here now (the one real difference found was the
/// compensated sum in Python's `sum()`, mirrored in `fitness::py_sum`), so
/// no tolerance is needed - it would hide regressions like a naive sum.
#[allow(clippy::float_cmp)] // exact comparison on purpose
fn same(a: f64, b: f64) -> bool {
    if a.is_nan() || b.is_nan() {
        return a.is_nan() && b.is_nan();
    }
    // 0.0 == -0.0: a signed zero can differ where Python returns an int 0
    // (math.floor) - the value is the same.
    a == b
}
