//! GP parity against the Python reference.
//!
//! `crates/engine/tests/fixtures/gp.json` is produced by
//! `PYTHONPATH=. python scripts/gp_dump.py`. Each run replays the same
//! config with the `PyRng` clone of Python's `random.Random`; every
//! generation's payload (minus timing) must match exactly, and so must the
//! curiosity gallery.

#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

use engine::gp::{GPConfig, GPEngine};
use engine::grammar::PyRng;
use engine::nodes::{BinOpKind, UnaryFn};
use serde_json::Value;

fn fixtures() -> Vec<Value> {
    let raw = include_str!("fixtures/gp.json");
    let data: Value = serde_json::from_str(raw).expect("gp.json is valid JSON");
    data.as_array().expect("gp.json is a list").clone()
}

fn config(run: &Value) -> GPConfig {
    let cfg = &run["config"];
    let mut config = GPConfig {
        population: run["population"].as_u64().unwrap() as usize,
        seed: Some(run["seed"].as_u64().unwrap()),
        max_generations: run["generations"].as_u64().unwrap(),
        max_depth: cfg["max_depth"].as_u64().unwrap() as usize,
        stagnation_window: cfg["stagnation_window"].as_u64().unwrap(),
        ..GPConfig::default()
    };
    config.allowed_ops = cfg["allowed_ops"].as_array().map(|ops| {
        ops.iter().map(|v| BinOpKind::from_str_opt(v.as_str().unwrap()).unwrap()).collect()
    });
    config.allowed_funcs = cfg["allowed_funcs"].as_array().map(|funcs| {
        funcs.iter().map(|v| UnaryFn::from_str_opt(v.as_str().unwrap()).unwrap()).collect()
    });
    config.allowed_consts = cfg["allowed_consts"]
        .as_array()
        .map(|consts| consts.iter().map(|v| v.as_str().unwrap().to_string()).collect());
    config
}

/// JSON numbers as f64: Python may emit `1` where Rust emits `1.0` (n is an
/// int in Python's `evaluate_all`), and the two are the same JSON value.
fn normalize(value: &Value) -> Value {
    match value {
        Value::Number(n) => Value::from(n.as_f64().unwrap_or(0.0)),
        Value::Array(items) => Value::Array(items.iter().map(normalize).collect()),
        Value::Object(map) => {
            Value::Object(map.iter().map(|(k, v)| (k.clone(), normalize(v))).collect())
        }
        other => other.clone(),
    }
}

/// Every differing leaf path, up to 12.
fn all_diffs(a: &Value, b: &Value, path: &str) -> Vec<String> {
    let mut out = Vec::new();
    collect_diffs(a, b, path, &mut out);
    out.truncate(12);
    out
}

fn collect_diffs(a: &Value, b: &Value, path: &str, out: &mut Vec<String>) {
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            for (k, v) in x {
                collect_diffs(v, y.get(k).unwrap_or(&Value::Null), &format!("{path}.{k}"), out);
            }
            for k in y.keys().filter(|k| !x.contains_key(*k)) {
                out.push(format!("{path}.{k}: only in python: {}", y[k]));
            }
        }
        (Value::Array(x), Value::Array(y)) => {
            for (i, (v, w)) in x.iter().zip(y).enumerate() {
                collect_diffs(v, w, &format!("{path}[{i}]"), out);
            }
            if x.len() != y.len() {
                out.push(format!("{path}: length {} vs {}", x.len(), y.len()));
            }
        }
        _ if a != b => out.push(format!("{path}: rust {a} vs python {b}")),
        _ => {}
    }
}

fn seq(run: &Value) -> Vec<f64> {
    run["seq"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

#[test]
fn generations_match_python() {
    for run in fixtures() {
        let name = run["name"].as_str().unwrap();
        let config = config(&run);
        let mut engine: GPEngine<PyRng> =
            GPEngine::with_rng(seq(&run), config, PyRng::new(run["seed"].as_u64().unwrap()));
        for (i, expected) in run["steps"].as_array().unwrap().iter().enumerate() {
            let mut got = engine.step().payload();
            let mut want = expected.clone();
            // timing is machine-dependent
            got.as_object_mut().unwrap().remove("elapsed_ms");
            want.as_object_mut().unwrap().remove("elapsed_ms");
            let (got_n, want_n) = (normalize(&got), normalize(&want));
            if !run["populations"].is_null() {
                let pop: Vec<String> =
                    engine.population.iter().map(engine::nodes::Node::to_text).collect();
                let expected: Vec<String> = run["populations"][i]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v[0].as_str().unwrap().to_string())
                    .collect();
                for (k, (r, w)) in pop.iter().zip(&expected).enumerate() {
                    assert_eq!(r, w, "{name}: gen {i} population[{k}] differs");
                }
                for (k, node) in engine.population.iter().enumerate() {
                    let simplified = engine::nodes::simplify(node, &engine.ops);
                    assert_eq!(
                        simplified.to_text(),
                        run["scored"][i][k][0].as_str().unwrap(),
                        "{name}: gen {i} simplify of population[{k}] differs"
                    );
                    assert_eq!(
                        simplified.size(),
                        run["scored"][i][k][1].as_u64().unwrap() as usize,
                        "{name}: gen {i} size of population[{k}] differs"
                    );
                    assert_eq!(
                        simplified.weighted_size().trunc() as usize,
                        run["scored"][i][k][2].as_u64().unwrap() as usize,
                        "{name}: gen {i} weighted size of population[{k}] differs: {}",
                        simplified.to_text()
                    );
                }
            }
            assert!(
                got_n == want_n,
                "{name}: generation {i} payload differs from Python:
{}",
                all_diffs(&got_n, &want_n, "$").join(
                    "
"
                )
            );
        }
        let curiosities = normalize(&Value::Array(engine.curiosity_payloads(5)));
        assert_eq!(
            curiosities,
            normalize(&run["curiosities"]),
            "{name}: curiosity gallery differs from Python"
        );
    }
}

#[test]
fn a_seeded_run_is_reproducible() {
    let config =
        GPConfig { population: 40, seed: Some(9), max_generations: 5, ..GPConfig::default() };
    let seq = vec![1.0, 2.0, 4.0, 8.0];
    let mut a = GPEngine::new(seq.clone(), config.clone());
    let mut b = GPEngine::new(seq, config);
    for _ in 0..5 {
        let mut pa = a.step().payload();
        let mut pb = b.step().payload();
        pa.as_object_mut().unwrap().remove("elapsed_ms");
        pb.as_object_mut().unwrap().remove("elapsed_ms");
        assert_eq!(pa, pb, "same seed must replay the same run");
    }
}

#[test]
#[ignore = "benchmark: cargo test -p engine --release --test gp_parity bench_gp -- --ignored --nocapture"]
fn bench_gp() {
    // Same config as scripts/bench_gp.py: pop 500, defaults, seed 1.
    // PyRng so the Rust run follows the exact same trajectory as Python's.
    let mut engine = GPEngine::with_rng(
        vec![1.0, 4.0, 9.0, 16.0, 25.0, 36.0],
        GPConfig {
            seed: Some(1),
            adaptive_rates: std::env::var("ADAPTIVE").is_ok_and(|v| v == "1"),
            ..GPConfig::default()
        },
        PyRng::new(1),
    );
    let generations = 50u32;
    let start = std::time::Instant::now();
    for _ in 0..generations {
        engine.step();
    }
    let elapsed = start.elapsed().as_secs_f64();
    println!(
        "rust gp: {:.2} gens/s ({elapsed:.2}s for {generations})",
        f64::from(generations) / elapsed
    );
}

#[test]
fn solves_the_t123_library_like_python() {
    // scripts/solve_dump.py: every T1-T3 puzzle, seed 1, 100 generations.
    // The Rust engine must solve every puzzle Python solved, at the same
    // generation (the RNG stream is identical).
    let raw = include_str!("fixtures/solve_t123.json");
    let runs: Vec<Value> = serde_json::from_str(raw).expect("solve fixture");
    let (mut solved, mut total) = (0, 0);
    for run in &runs {
        total += 1;
        let seq: Vec<f64> =
            run["seq"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
        let mut engine = GPEngine::with_rng(
            seq,
            GPConfig { seed: Some(1), max_generations: 100, ..GPConfig::default() },
            PyRng::new(1),
        );
        for _ in 0..100 {
            if engine.done() {
                break;
            }
            engine.step();
        }
        let id = run["id"].as_str().unwrap();
        assert_eq!(engine.solved, run["solved"].as_bool().unwrap(), "{id}: solved flag");
        if engine.solved {
            solved += 1;
            assert_eq!(engine.solved_gen, run["solved_gen"].as_u64(), "{id}: solving generation");
            assert_eq!(
                engine.shortest_exact.as_ref().map(|b| b.score.size),
                run["shortest_size"].as_u64().map(|v| v as usize),
                "{id}: shortest exact size"
            );
        }
    }
    assert_eq!(solved, 34, "34 of {total} T1-T3 puzzles solve with seed 1");
}
