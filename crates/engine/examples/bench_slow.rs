//! Find where a run slows down: per-generation time, population size and
//! the best text on open-primes.
//!
//! `cargo run --release --example bench_slow`

use engine::{GPConfig, GPEngine};
use std::time::Instant;

fn main() {
    let terms = vec![2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0, 19.0, 23.0, 29.0];
    let cfg = GPConfig {
        seed: Some(7),
        max_generations: 3000,
        allowed_funcs: Some(engine::UnaryFn::ALL.to_vec()),
        recurrence: true,
        expr_base: true,
        binet: true,
        round_consts: true,
        ..GPConfig::default()
    };
    let mut eng = GPEngine::new(terms, cfg);
    let mut slow = Vec::new();
    while !eng.done() {
        let t = Instant::now();
        let res = eng.step();
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        let mean_size = res.stats["mean_size"].as_f64().unwrap_or(0.0);
        // Which individual is expensive to score on its own?
        let mut worst = (0.0, String::new());
        for node in &eng.population {
            let t1 = Instant::now();
            let _ = engine::score_candidate(node, &eng.seq, 0.003);
            let dt = t1.elapsed().as_secs_f64() * 1000.0;
            if dt > worst.0 {
                worst = (dt, node.to_text());
            }
        }
        if worst.0 > 5.0 || ms > 200.0 {
            slow.push((eng.generation, ms, mean_size, worst.0, worst.1));
            let total: f64 = eng.timings.iter().map(|(_, t)| t).sum();
            let prof: Vec<String> = eng
                .timings
                .iter()
                .map(|(name, t)| format!("{name} {:.0}%", t / total * 100.0))
                .collect();
            println!("gen {} slow: {ms:.0} ms | {}", eng.generation, prof.join(" "));
        }
        if eng.generation % 250 == 0 {
            println!("gen {:>5}  {:>8.1} ms  mean size {:>7.1}", eng.generation, ms, mean_size);
        }
    }
    println!("slow generations ({}):", slow.len());
    for (generation, ms, size, worst, text) in slow.iter().take(10) {
        println!("gen {generation} {ms:.0} ms size {size:.0} worst {worst:.1} ms: {text}");
    }
    println!("best: {}", eng.best_ever.map(|b| b.node.to_text()).unwrap_or_default());
}
