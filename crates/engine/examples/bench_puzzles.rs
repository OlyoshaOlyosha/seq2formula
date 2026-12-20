//! Per-puzzle solve counts for a few T5 puzzles, 9 seeds, GP and neuro.
//!
//! `cargo run --release --example bench_puzzles -- <mode> <expr_base:0|1> [ids...]`
//! Env: `CONJ=1` turns on the conjugate-pair chip, `GENS` overrides generations.
//! A measurement script: panicking on missing input is fine.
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

fn gp_solved(p: &Value, expr_base: bool) -> usize {
    let (ops, funcs, consts, recur) = features(p);
    let t = terms(p);
    (1..=SEEDS)
        .filter(|&seed| {
            // `FUNCS=asin,acos,exp` adds optional functions on top of the
            // puzzle's own requirements, for dilution measurements.
            let mut funcs = funcs.clone();
            if let Ok(extra) = std::env::var("FUNCS") {
                for name in extra.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    if let Some(f) = UnaryFn::from_str_opt(name) {
                        if !funcs.contains(&f) {
                            funcs.push(f);
                        }
                    }
                }
            }
            let cfg = GPConfig {
                seed: Some(seed),
                max_generations: std::env::var("GENS")
                    .ok()
                    .and_then(|g| g.parse().ok())
                    .unwrap_or(GP_GENS),
                allowed_ops: Some(ops.clone()),
                allowed_funcs: Some(funcs.clone()),
                allowed_consts: Some(consts.clone()),
                recurrence: recur,
                expr_base,
                binet: std::env::var("CONJ").is_ok_and(|v| v == "1"),
                sum: std::env::var("SUM").is_ok_and(|v| v == "1"),
                selection: if std::env::var("SELECTION").is_ok_and(|v| v == "lexicase") {
                    engine::Selection::Lexicase
                } else {
                    engine::Selection::Tournament
                },
                epsilon: std::env::var("EPSILON").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0),
                round_consts: std::env::var("ROUND").is_ok_and(|v| v == "1"),
                map_elites: std::env::var("MAP").is_ok_and(|v| v == "1"),
                min_size: std::env::var("MINSIZE").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
                max_size: std::env::var("MAXSIZE").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
                adaptive_rates: std::env::var("ADAPTIVE").is_ok_and(|v| v == "1"),
                ..GPConfig::default()
            };
            let mut eng = GPEngine::new(t.clone(), cfg);
            while !eng.done() && !eng.solved {
                eng.step();
            }
            eng.solved
        })
        .count()
}

fn env_num<T: std::str::FromStr>(name: &str) -> Option<T> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
}

fn neuro_solved(p: &Value, expr_base: bool) -> usize {
    let (mut ops, funcs, consts, _) = features(p);
    if !ops.contains(&BinOpKind::Pow) {
        ops.push(BinOpKind::Pow);
    }
    let t = terms(p);
    (1..=SEEDS)
        .filter(|&seed| {
            let mut cfg = NeuroConfig {
                seed,
                max_generations: env_num("GENS").unwrap_or(NEURO_GENS),
                allowed_ops: ops.clone(),
                allowed_funcs: funcs.clone(),
                expr_base,
                ..NeuroConfig::default()
            };
            if let Some(v) = env_num("POP") {
                cfg.population = v;
            }
            if let Some(v) = env_num("LR") {
                cfg.lr = v;
            }
            if let Some(v) = env_num("BETA") {
                cfg.entropy_beta = v;
            }
            if let Some(v) = env_num("DEPTH") {
                cfg.max_depth = v;
            }
            if let Some(v) = env_num("MEMTOP") {
                cfg.memetic_top = v;
            }
            if let Some(v) = env_num("MEMTRIES") {
                cfg.memetic_tries = v;
            }
            if let Some(v) = env_num("WIDEN") {
                cfg.widen_window = v;
            }
            for c in &consts {
                if let Some(v) = engine::special_value(c) {
                    cfg.allowed_consts.push(v);
                }
            }
            let mut eng = NeuroEngine::new(&t, cfg);
            while !eng.done() && !eng.solved {
                eng.step();
            }
            eng.solved
        })
        .count()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let neuro = args.first().is_some_and(|a| a == "neuro");
    let expr_base = args.get(1).is_some_and(|a| a == "1");
    let ids: Vec<&String> = args.iter().skip(2).collect();
    let all: Vec<Value> = puzzles()
        .into_iter()
        .filter(|p| ids.is_empty() || ids.contains(&&p["id"].as_str().unwrap_or("").to_string()))
        .collect();
    let counts: Vec<usize> = all
        .par_iter()
        .map(|p| if neuro { neuro_solved(p, expr_base) } else { gp_solved(p, expr_base) })
        .collect();
    for (p, solved) in all.iter().zip(counts) {
        println!("{}: {solved}/{SEEDS}", p["id"].as_str().unwrap_or("?"));
    }
}
