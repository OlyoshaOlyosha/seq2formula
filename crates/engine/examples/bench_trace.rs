//! Trace benchmark: how fast the best error falls on a fixed set.
//!
//! The set is open-primes (an unsolvable indicator: the error can only fall
//! by approximation) plus one T3 and one T4 puzzle. 9 seeds, 500
//! generations; medians are printed per checkpoint.
//!
//! `cargo run --release --example bench_trace`
// A measurement script: panicking on missing input is fine.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use engine::{BinOpKind, GPConfig, Portfolio, Selection, UnaryFn};
use serde_json::Value;
use std::fmt::Write as _;
use std::time::Instant;

const SEEDS: u64 = 9;
const MAX_GEN: u64 = 500;
const CHECKPOINTS: [u64; 5] = [10, 50, 100, 200, 500];
const THRESHOLDS: [f64; 4] = [1.0, 0.1, 0.01, 0.001];
const PUZZLES: [&str; 3] = ["open-primes", "t3-triangular", "t4-factorials"];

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

fn env_f64(name: &str) -> Option<f64> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    if xs.is_empty() {
        return f64::NAN;
    }
    xs[xs.len() / 2]
}

/// One puzzle over all seeds: median error per checkpoint, median
/// generation to each threshold, solved count and generations per second.
struct Row {
    errs: Vec<f64>,
    gens: Vec<f64>,
    solved: usize,
    gens_per_s: f64,
    /// Accumulated milliseconds per phase over every step and seed.
    phases: Vec<(&'static str, f64)>,
}

fn run(p: &Value) -> Row {
    let (ops, funcs, consts, recur) = features(p);
    let t = terms(p);
    let mut errs = vec![Vec::new(); CHECKPOINTS.len()];
    let mut gens = vec![Vec::new(); THRESHOLDS.len()];
    let mut solved = 0;
    let mut phases: Vec<(&'static str, f64)> = Vec::new();
    let mut total_gen = 0.0;
    let mut total_s = 0.0;
    for seed in 1..=SEEDS {
        let cfg = GPConfig {
            seed: Some(seed),
            max_generations: MAX_GEN,
            allowed_ops: Some(ops.clone()),
            allowed_funcs: Some(funcs.clone()),
            allowed_consts: Some(consts.clone()),
            recurrence: recur,
            selection: if std::env::var("SELECTION").is_ok_and(|v| v == "lexicase") {
                Selection::Lexicase
            } else {
                Selection::Tournament
            },
            epsilon: env_f64("EPSILON").unwrap_or(0.0),
            migration_interval: env_f64("MIGRATION").unwrap_or(0.0) as u64,
            round_consts: std::env::var("ROUND").is_ok_and(|v| v == "1"),
            map_elites: std::env::var("MAP").is_ok_and(|v| v == "1"),
            min_size: env_f64("MINSIZE").unwrap_or(0.0) as usize,
            max_size: env_f64("MAXSIZE").unwrap_or(0.0) as usize,
            ..GPConfig::default()
        };
        let mut eng = Portfolio::new(
            &t,
            &cfg,
            std::env::var("K").ok().and_then(|v| v.parse().ok()).unwrap_or(1),
        );
        let mut reached = vec![None; THRESHOLDS.len()];
        let started = Instant::now();
        while !eng.done() {
            eng.step();
            for (name, ms) in &eng.timings {
                match phases.iter_mut().find(|(n, _)| n == name) {
                    Some((_, total)) => *total += ms,
                    None => phases.push((name, *ms)),
                }
            }
            let generation = eng.generation;
            let err = eng.best_ever.as_ref().map_or(f64::INFINITY, |b| b.score.error);
            for (i, cp) in CHECKPOINTS.iter().enumerate() {
                if generation == *cp {
                    errs[i].push(err);
                }
            }
            for (i, th) in THRESHOLDS.iter().enumerate() {
                if reached[i].is_none() && err < *th {
                    reached[i] = Some(generation as f64);
                }
            }
        }
        // A run that ends early (solved, or budget) keeps its last error at
        // every later checkpoint: the trace is the best-so-far curve.
        let final_err = eng.best_ever.as_ref().map_or(f64::INFINITY, |b| b.score.error);
        for (i, cp) in CHECKPOINTS.iter().enumerate() {
            if eng.generation < *cp {
                errs[i].push(final_err);
            }
        }
        let elapsed = started.elapsed().as_secs_f64();
        total_s += elapsed;
        total_gen += eng.generation as f64;
        if eng.solved {
            solved += 1;
        }
        for (i, g) in reached.into_iter().enumerate() {
            if let Some(g) = g {
                gens[i].push(g);
            }
        }
    }
    Row {
        errs: errs.into_iter().map(median).collect(),
        gens: gens.into_iter().map(|g| if g.is_empty() { f64::NAN } else { median(g) }).collect(),
        solved,
        gens_per_s: total_gen / total_s,
        phases,
    }
}

fn main() {
    let all = puzzles();
    let start = Instant::now();
    println!(
        "trace: {SEEDS} seeds, max {MAX_GEN} generations; medians over seeds; selection={} \
         epsilon={} k={} migration={}",
        std::env::var("SELECTION").unwrap_or_else(|_| "tournament".into()),
        env_f64("EPSILON").unwrap_or(0.0),
        std::env::var("K").unwrap_or_else(|_| "1".into()),
        std::env::var("MIGRATION").unwrap_or_else(|_| "0".into()),
    );
    let mut head = format!("{:<16}", "puzzle");
    for cp in CHECKPOINTS {
        let _ = write!(head, "  err@{cp:<6}");
    }
    for th in THRESHOLDS {
        let _ = write!(head, "  gen<{th:<5}");
    }
    head.push_str("  solved  gens/s");
    println!("{head}");
    for id in PUZZLES {
        let Some(p) = all.iter().find(|p| p["id"] == id) else { continue };
        let row = run(p);
        let mut line = format!("{id:<16}");
        for e in &row.errs {
            let _ = write!(line, "  {e:<10.3e}");
        }
        for g in &row.gens {
            let cell = if g.is_nan() { "-".to_string() } else { format!("{g:.0}") };
            let _ = write!(line, "  {cell:<9}");
        }
        let _ = write!(line, "  {}/{}     {:.0}", row.solved, SEEDS, row.gens_per_s);
        println!("{line}");
        // Where one generation goes, as a share of the measured phases.
        let total: f64 = row.phases.iter().map(|(_, ms)| ms).sum();
        let mut prof = String::from("  profile:");
        for (name, ms) in &row.phases {
            let _ = write!(prof, " {name} {:.0}%", ms / total * 100.0);
        }
        println!("{prof}");
    }
    println!("total: {:.1}s", start.elapsed().as_secs_f64());
}
