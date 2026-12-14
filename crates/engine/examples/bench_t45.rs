//! Measure the `(expr)^k` option on the T4/T5 puzzles, 9 seeds each.
//!
//! Run with the option off and on over the same grammar and seeds:
//! `cargo run --release --example bench_t45 -- gp|neuro`
//! Prints per-tier solve counts and the elapsed time for each setting.
// A measurement script: panicking on missing input is fine.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use engine::{BinOpKind, GPConfig, GPEngine, NeuroConfig, NeuroEngine, UnaryFn};
use rayon::prelude::*;
use serde_json::Value;

const SEEDS: u64 = 9;
const GP_GENS: u64 = 500;
const NEURO_GENS: u64 = 200;

fn puzzles() -> Vec<Value> {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../sequences.json");
    let text = std::fs::read_to_string(path).expect("sequences.json");
    let data: Value = serde_json::from_str(&text).expect("valid json");
    data["puzzles"].as_array().expect("puzzles").clone()
}

/// Grammar features a puzzle asks for: default chips plus its `requires`.
fn features(p: &Value) -> (Vec<BinOpKind>, Vec<UnaryFn>, Vec<String>, bool) {
    let mut ops =
        vec![BinOpKind::Add, BinOpKind::Sub, BinOpKind::Mul, BinOpKind::Div, BinOpKind::Pow];
    let mut funcs: Vec<UnaryFn> = Vec::new();
    let mut consts: Vec<String> = Vec::new();
    let mut recur = false;
    for req in p["requires"].as_array().into_iter().flatten() {
        let token = req.as_str().unwrap_or("");
        if let Some(f) = UnaryFn::from_str_opt(token) {
            funcs.push(f);
            continue;
        }
        match token {
            "mod" => ops.push(BinOpKind::Mod),
            "if" => ops.extend([BinOpKind::Lt, BinOpKind::Gt]),
            "pi" => consts.push("pi".into()),
            "e" => consts.push("e".into()),
            "prev" => recur = true,
            _ => {}
        }
    }
    (ops, funcs, consts, recur)
}

fn terms(p: &Value) -> Vec<f64> {
    p["terms"].as_array().unwrap().iter().filter_map(Value::as_f64).collect()
}

/// (T4 solved, T5 solved) for one puzzle over all seeds.
fn gp_counts(p: &Value, expr_base: bool) -> (usize, usize) {
    let (ops, funcs, consts, recur) = features(p);
    let t = terms(p);
    let mut solved = 0;
    for seed in 1..=SEEDS {
        let cfg = GPConfig {
            seed: Some(seed),
            max_generations: GP_GENS,
            allowed_ops: Some(ops.clone()),
            allowed_funcs: Some(funcs.clone()),
            allowed_consts: Some(consts.clone()),
            recurrence: recur,
            expr_base,
            ..GPConfig::default()
        };
        let mut eng = GPEngine::new(t.clone(), cfg);
        while !eng.done() && !eng.solved {
            eng.step();
        }
        if eng.solved {
            solved += 1;
        }
    }
    if p["tier"].as_u64().unwrap_or(0) == 4 { (solved, 0) } else { (0, solved) }
}

fn neuro_counts(p: &Value, expr_base: bool) -> (usize, usize) {
    let (mut ops, funcs, consts, _) = features(p);
    if !ops.contains(&BinOpKind::Pow) {
        ops.push(BinOpKind::Pow);
    }
    let t = terms(p);
    let mut solved = 0;
    for seed in 1..=SEEDS {
        let mut cfg = NeuroConfig {
            seed,
            max_generations: NEURO_GENS,
            allowed_ops: ops.clone(),
            allowed_funcs: funcs.clone(),
            expr_base,
            ..NeuroConfig::default()
        };
        for c in &consts {
            if let Some(v) = engine::special_value(c) {
                cfg.allowed_consts.push(v);
            }
        }
        let mut eng = NeuroEngine::new(&t, cfg);
        while !eng.done() && !eng.solved {
            eng.step();
        }
        if eng.solved {
            solved += 1;
        }
    }
    if p["tier"].as_u64().unwrap_or(0) == 4 { (solved, 0) } else { (0, solved) }
}

fn sweep(expr_base: bool, neuro: bool) -> (usize, usize, f64) {
    let start = std::time::Instant::now();
    let puzzles: Vec<Value> =
        puzzles().into_iter().filter(|p| p["tier"].as_u64().unwrap_or(0) >= 4).collect();
    let (t4, t5) = puzzles
        .par_iter()
        .map(|p| if neuro { neuro_counts(p, expr_base) } else { gp_counts(p, expr_base) })
        .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    (t4, t5, start.elapsed().as_secs_f64())
}

fn main() {
    let neuro = std::env::args().nth(1).as_deref() == Some("neuro");
    let mode = if neuro { "neuro" } else { "gp" };
    let (t4_off, t5_off, off_s) = sweep(false, neuro);
    let (t4_on, t5_on, on_s) = sweep(true, neuro);
    println!("{mode}: {SEEDS} seeds, T4/T5");
    println!("  off: T4 {t4_off}  T5 {t5_off}  ({off_s:.1}s)");
    println!("  on:  T4 {t4_on}  T5 {t5_on}  ({on_s:.1}s)");
}
