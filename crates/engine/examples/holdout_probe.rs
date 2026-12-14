//! Holdout probe for the "soft extrapolation check" question.
//!
//! Solves each T1-T3 puzzle on its first 8 terms, then checks whether the
//! best formula also reproduces terms 9 and 10. A high holdout match rate
//! means the engine does not overfit the given terms, so an extrapolation
//! penalty has nothing to fix.
//!
//! `cargo run --release --example holdout_probe`
// A measurement script: panicking on missing input is fine.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use engine::{GPConfig, GPEngine, evaluate_all};
use serde_json::Value;

const SEEDS: u64 = 3;

fn main() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../sequences.json");
    let text = std::fs::read_to_string(path).expect("sequences.json");
    let data: Value = serde_json::from_str(&text).expect("valid json");
    let mut solved = 0;
    let mut held = 0;
    let mut total = 0;
    for p in data["puzzles"].as_array().expect("puzzles") {
        if p["tier"].as_u64().unwrap_or(0) > 3 {
            continue;
        }
        let terms: Vec<f64> =
            p["terms"].as_array().unwrap().iter().filter_map(Value::as_f64).collect();
        if terms.len() < 10 {
            continue;
        }
        for seed in 1..=SEEDS {
            total += 1;
            let cfg = GPConfig { seed: Some(seed), max_generations: 300, ..GPConfig::default() };
            let mut eng = GPEngine::new(terms[..8].to_vec(), cfg);
            while !eng.done() && !eng.solved {
                eng.step();
            }
            let Some(best) = eng.best_ever.as_ref() else { continue };
            if !eng.solved {
                continue;
            }
            solved += 1;
            let Some(vals) = evaluate_all(&best.node, 10) else { continue };
            let ok = (8..10).all(|i| (vals[i] - terms[i]).abs() <= 1e-6 * terms[i].abs().max(1.0));
            if ok {
                held += 1;
            }
        }
    }
    println!("solved on 8 terms: {solved}/{total}; also matched terms 9-10: {held}/{solved}");
}
