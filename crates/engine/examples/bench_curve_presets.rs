//! Per-preset curve solve rates, 9 seeds, for tuning the curve search.
//!
//! `cargo run --release --example bench_curve_presets -- [gens]`
//! The preset shapes mirror `CURVE_PRESETS` in `static/app.js` (unit square,
//! y down). A measurement script: panicking on missing input is fine.
#![allow(clippy::expect_used, clippy::unwrap_used)]

use engine::{CurveConfig, CurveGP};
use std::f64::consts::{PI, TAU};

const SEEDS: u64 = 9;

type Pt = (f64, f64);

/// Points evenly spaced by arc length along a polyline.
fn along_path(vertices: &[Pt], n: usize) -> Vec<Pt> {
    let mut lengths = Vec::new();
    let mut total = 0.0;
    for w in vertices.windows(2) {
        let d = (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1);
        lengths.push(d);
        total += d;
    }
    (0..n)
        .map(|i| {
            let target = i as f64 / (n - 1) as f64 * total;
            let mut acc = 0.0;
            for (k, w) in vertices.windows(2).enumerate() {
                let d = lengths[k];
                if acc + d >= target || k + 2 == vertices.len() + 1 {
                    let f = if d == 0.0 { 0.0 } else { (target - acc) / d };
                    return (w[0].0 + (w[1].0 - w[0].0) * f, w[0].1 + (w[1].1 - w[0].1) * f);
                }
                acc += d;
            }
            *vertices.last().unwrap()
        })
        .collect()
}

fn presets() -> Vec<(&'static str, Vec<Pt>)> {
    let line = along_path(&[(0.12, 0.5), (0.88, 0.5)], 30);
    let angle = along_path(&[(0.2, 0.15), (0.2, 0.85), (0.85, 0.85)], 48);
    let circle: Vec<Pt> = (0..48)
        .map(|i| {
            let a = -PI / 2.0 + f64::from(i) / 47.0 * TAU;
            (0.5 + 0.35 * a.cos(), 0.5 + 0.35 * a.sin())
        })
        .collect();
    let wave: Vec<Pt> = (0..60)
        .map(|i| {
            let t = f64::from(i) / 59.0;
            (0.1 + 0.8 * t, 0.5 + 0.25 * (4.0 * PI * t).sin())
        })
        .collect();
    let zigzag = along_path(&[(0.1, 0.25), (0.3, 0.75), (0.5, 0.25), (0.7, 0.75), (0.9, 0.25)], 60);
    let spiral: Vec<Pt> = (0..90)
        .map(|i| {
            let t = f64::from(i) / 89.0;
            let a = -PI / 2.0 + t * 2.5 * TAU;
            let r = 0.04 + 0.32 * t;
            (0.5 + r * a.cos(), 0.5 + r * a.sin())
        })
        .collect();
    let star = {
        let mut v: Vec<Pt> = (0..10)
            .map(|k| {
                let a = -PI / 2.0 + f64::from(k) * PI / 5.0;
                let r = if k % 2 == 0 { 0.38 } else { 0.16 };
                (0.5 + r * a.cos(), 0.5 + r * a.sin())
            })
            .collect();
        v.push(v[0]);
        along_path(&v, 70)
    };
    let heart: Vec<Pt> = (0..60)
        .map(|i| {
            let th = f64::from(i) / 59.0 * TAU;
            (
                0.5 + 0.02 * 16.0 * th.sin().powi(3),
                0.35 - 0.02
                    * (13.0 * th.cos()
                        - 5.0 * (2.0 * th).cos()
                        - 2.0 * (3.0 * th).cos()
                        - (4.0 * th).cos()),
            )
        })
        .collect();
    vec![
        ("Line", line),
        ("Angle", angle),
        ("Circle", circle),
        ("Wave", wave),
        ("Zigzag", zigzag),
        ("Spiral", spiral),
        ("Star", star),
        ("Heart", heart),
    ]
}

fn main() {
    let gens: u64 = std::env::args().nth(1).and_then(|a| a.parse().ok()).unwrap_or(150);
    let start = std::time::Instant::now();
    for (name, pts) in presets() {
        let mut solved = 0;
        for seed in 1..=SEEDS {
            let cfg = CurveConfig {
                seed: Some(seed),
                max_generations: gens,
                tri_seed: std::env::var("TRI").is_ok_and(|v| v == "1"),
                poly_seed: std::env::var("POLY").is_ok_and(|v| v == "1"),
                fit_seed: std::env::var("FIT").is_ok_and(|v| v == "1"),
                sin_seed: std::env::var("SIN").is_ok_and(|v| v == "1"),
                spiral_seed: std::env::var("SPIRAL").is_ok_and(|v| v == "1"),
                star_seed: std::env::var("STAR").is_ok_and(|v| v == "1"),
                allowed_funcs: if std::env::var("ABS").is_ok_and(|v| v == "1") {
                    Some(vec![engine::UnaryFn::Abs])
                } else {
                    None
                },
                ..CurveConfig::default()
            };
            let mut gp = CurveGP::new(std::slice::from_ref(&pts), cfg).expect("valid target");
            while !gp.done() && !gp.solved {
                gp.step();
            }
            if gp.solved {
                solved += 1;
            }
        }
        println!("{name}: {solved}/{SEEDS}");
    }
    println!("({:.1}s, gens {gens})", start.elapsed().as_secs_f64());
}
