//! Python parity for the curve GP engine: every generation's payload and
//! the whole population match `engine/curve.py` on preset shapes.
//!
//! Fixture: `scripts/curve_gp_dump.py` (generator removed in 2.0.0: the fixture is frozen).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use engine::curve::{CurveConfig, CurveGP};
use engine::grammar::PyRng;
use engine::nodes::Node;
use serde_json::Value;

/// Compare two JSON trees; numbers with a tiny relative tolerance (payload
/// values are rounded on both sides, so exact equality is expected).
fn same(a: &Value, b: &Value, path: &str) {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => {
            let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
            assert!((x - y).abs() <= 1e-12 * (1.0 + x.abs().max(y.abs())), "{path}: {x} vs {y}");
        }
        (Value::Array(x), Value::Array(y)) => {
            assert_eq!(x.len(), y.len(), "{path}: length {} vs {}", x.len(), y.len());
            for (i, (xi, yi)) in x.iter().zip(y.iter()).enumerate() {
                same(xi, yi, &format!("{path}[{i}]"));
            }
        }
        (Value::Object(x), Value::Object(y)) => {
            assert_eq!(
                x.keys().collect::<Vec<_>>(),
                y.keys().collect::<Vec<_>>(),
                "{path}: keys differ"
            );
            for (k, xi) in x {
                same(xi, &y[k], &format!("{path}.{k}"));
            }
        }
        _ => assert_eq!(a, b, "{path}"),
    }
}

fn target(points: &Value) -> Vec<(f64, f64)> {
    points
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let q = p.as_array().unwrap();
            (q[0].as_f64().unwrap(), q[1].as_f64().unwrap())
        })
        .collect()
}

fn genome(v: &Value) -> Vec<(Node, Node)> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|pair| {
            let p = pair.as_array().unwrap();
            (Node::from_json(&p[0]).unwrap(), Node::from_json(&p[1]).unwrap())
        })
        .collect()
}

#[test]
fn curve_generations_match_python() {
    let data: Value =
        serde_json::from_str(&std::fs::read_to_string("tests/fixtures/curve_gp.json").unwrap())
            .unwrap();
    for run in data["runs"].as_array().unwrap() {
        let strokes = [target(&run["target"])];
        let seed = run["seed"].as_u64().unwrap();
        let config = CurveConfig { seed: Some(seed), population: 40, ..CurveConfig::default() };
        let mut gp = CurveGP::with_rng(&strokes, config, PyRng::new(seed)).unwrap();
        let populations = run["populations"].as_array().unwrap();
        for (i, want) in run["gens"].as_array().unwrap().iter().enumerate() {
            let res = gp.step();
            let mut got = res.payload();
            got["elapsed_ms"] = Value::from(0.0);
            // diversity counts unique rounded curve keys. sin/cos differ in
            // the last bit between Rust and Python libm (a documented parity
            // limit), and a value sitting on a 4-decimal rounding boundary
            // can then flip between two candidates - at most one collision
            // per such value. Everything else must match exactly.
            if let (Some(g), Some(w)) =
                (got["stats"]["diversity"].as_f64(), want["stats"]["diversity"].as_f64())
            {
                let valid = want["stats"]["valid_frac"].as_f64().unwrap() * 40.0;
                assert!((g - w).abs() * valid <= 1.0 + 1e-9, "diversity {g} vs {w}");
                got["stats"]["diversity"] = want["stats"]["diversity"].clone();
            }
            same(&got, want, &format!("{}/gen{i}", run["shape"]));
            // Population, whole, after the step.
            let want_pop: Vec<Vec<(Node, Node)>> =
                populations[i].as_array().unwrap().iter().map(genome).collect();
            assert_eq!(gp.population.len(), want_pop.len());
            for (g, wg) in gp.population.iter().zip(want_pop.iter()) {
                let got: Vec<[Value; 2]> =
                    g.iter().map(|(x, y)| [x.to_json(), y.to_json()]).collect();
                let want: Vec<[Value; 2]> =
                    wg.iter().map(|(x, y)| [x.to_json(), y.to_json()]).collect();
                same(
                    &serde_json::json!(got),
                    &serde_json::json!(want),
                    &format!("{}/gen{i}/population", run["shape"]),
                );
            }
        }
    }
}

/// Manual bench: `cargo test -p engine --release --test curve_gp_parity
/// bench_curve_gp -- --ignored --nocapture` (Python twin:
/// `PYTHONPATH=. python -m scripts.sweep_curves --pop 400 --gens 30`).
#[test]
#[ignore = "manual bench"]
fn bench_curve_gp() {
    let tau = std::f64::consts::TAU;
    let circle: Vec<(f64, f64)> = (0..48)
        .map(|i| {
            let a = -std::f64::consts::FRAC_PI_2 + f64::from(i) / 47.0 * tau;
            (0.5 + 0.35 * a.cos(), 0.5 + 0.35 * a.sin())
        })
        .collect();
    let config = CurveConfig { seed: Some(0), population: 400, ..CurveConfig::default() };
    let mut gp = CurveGP::new(&[circle], config).unwrap();
    let gens = 30;
    let start = std::time::Instant::now();
    for _ in 0..gens {
        let res = gp.step();
        std::hint::black_box(res.best.score.error);
    }
    let elapsed = start.elapsed().as_secs_f64();
    println!("rust curve gp: {:.2} gens/s ({elapsed:.2}s for {gens})", f64::from(gens) / elapsed);
}
