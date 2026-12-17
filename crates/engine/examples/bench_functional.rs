//! Probe: can GP fit `sin(n)` on [-3, 3] without the `sin` function?
//!
//! `cargo run --release --example bench_functional -- [gens]`
// A measurement script: panicking on missing input is fine.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use engine::{FnTarget, GPConfig, GPEngine, UnaryFn};

fn main() {
    let gens: u64 = std::env::args().nth(1).and_then(|g| g.parse().ok()).unwrap_or(500);
    let xs: Vec<f64> = (-12..=12).map(|i| f64::from(i) * 0.25).collect();
    let ys: Vec<f64> = xs.iter().map(|x| x.sin()).collect();
    let mut solved = 0;
    for seed in 1..=9u64 {
        let cfg = GPConfig {
            seed: Some(seed),
            max_generations: gens,
            allowed_funcs: Some(vec![UnaryFn::Cos, UnaryFn::Sqrt, UnaryFn::Abs, UnaryFn::Floor]),
            allowed_consts: Some(vec!["pi".to_string()]),
            functional: Some(FnTarget { xs: xs.clone(), ys: ys.clone() }),
            ..GPConfig::default()
        };
        let mut eng = GPEngine::new(ys.clone(), cfg);
        while !eng.done() && !eng.solved {
            eng.step();
        }
        if eng.solved {
            solved += 1;
        }
        println!(
            "seed {seed}: solved={} gen={:?} best={:?} err={:?}",
            eng.solved,
            eng.solved_gen,
            eng.best_ever.as_ref().map(|b| b.node.to_text()),
            eng.best_ever.as_ref().map(|b| b.score.error)
        );
    }
    println!("solved {solved}/9");
}
