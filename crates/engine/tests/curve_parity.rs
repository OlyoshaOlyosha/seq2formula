//! Python parity for curve fitness: the per-genome score and the batched
//! distance / roughness values match `engine/curve.py` on the preset shapes.
//!
//! Fixture: `scripts/curve_dump.py` (generator removed in 2.0.0: the fixture is frozen).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use engine::curve::{
    CURVE_SAMPLES, CurveTarget, batch_errors, push_rounded, roughness, score_genome, t_grid,
};
use engine::nodes::Node;
use serde_json::Value;

/// Same relative tolerance the other parity tests use for distances.
const TOL: f64 = 1e-9;

fn approx(a: f64, b: f64) -> bool {
    (a - b).abs() <= TOL * (1.0 + a.abs().max(b.abs()))
}

fn num(v: &Value) -> f64 {
    match v {
        Value::Number(n) => n.as_f64().unwrap(),
        Value::String(s) if s == "nan" => f64::NAN,
        Value::String(s) if s == "inf" => f64::INFINITY,
        Value::String(s) if s == "-inf" => f64::NEG_INFINITY,
        other => panic!("unexpected number tag: {other}"),
    }
}

fn same(a: f64, b: f64) -> bool {
    if a.is_nan() && b.is_nan() {
        return true;
    }
    if a.is_infinite() || b.is_infinite() {
        // Same infinity, same sign - not a measurement.
        #[allow(clippy::float_cmp)]
        {
            return a == b;
        }
    }
    approx(a, b)
}

fn target(points: &Value) -> CurveTarget {
    let pts: Vec<(f64, f64)> = points
        .as_array()
        .unwrap()
        .iter()
        .map(|p| {
            let q = p.as_array().unwrap();
            (num(&q[0]), num(&q[1]))
        })
        .collect();
    CurveTarget::new(&pts).unwrap()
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

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(num).collect()
}

#[test]
fn curve_fitness_matches_python() {
    let data: Value =
        serde_json::from_str(&std::fs::read_to_string("tests/fixtures/curve.json").unwrap())
            .unwrap();
    let parsimony = data["parsimony"].as_f64().unwrap();
    let ts = t_grid();
    let mut checked = 0;
    for case in data["cases"].as_array().unwrap() {
        if case.get("batched").is_some() {
            continue;
        }
        let tg = target(&case["target"]);
        let g = genome(&case["genome"]);
        let sc = score_genome(&g, &[tg], &ts, parsimony);
        assert!(
            same(sc.fitness, num(&case["fitness"])),
            "fitness {} vs {}",
            sc.fitness,
            case["fitness"]
        );
        assert!(same(sc.error, num(&case["error"])), "error {} vs {}", sc.error, case["error"]);
        assert_eq!(sc.exact, case["exact"].as_bool().unwrap());
        assert_eq!(sc.size, case["size"].as_u64().unwrap() as usize);
        // Value-dedup key: same rounded bytes (row is (samples, 2), so the
        // bytes interleave x and y per sample).
        let mut vkey = Vec::new();
        if let Some(xs) = &sc.xs {
            for (xs, ys) in xs.iter().zip(sc.ys.as_ref().unwrap().iter()) {
                for (&x, &y) in xs.iter().zip(ys.iter()) {
                    push_rounded(&mut vkey, &[x, y]);
                }
            }
        }
        assert_eq!(hex(&vkey), case["vkey"].as_str().unwrap());
        checked += 1;
    }
    assert!(checked >= 60, "only {checked} per-genome cases checked");
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::new(), |mut out, b| {
        write!(out, "{b:02x}").unwrap();
        out
    })
}

/// Manual bench: `cargo test -p engine --release --test curve_parity
/// bench_curve_fitness -- --ignored --nocapture` (Python twin:
/// `scripts/bench_curve.py`).
#[test]
#[ignore = "manual bench"]
fn bench_curve_fitness() {
    let data: Value =
        serde_json::from_str(&std::fs::read_to_string("tests/fixtures/curve.json").unwrap())
            .unwrap();
    let parsimony = data["parsimony"].as_f64().unwrap();
    let ts = t_grid();
    let cases: Vec<(CurveTarget, Vec<(Node, Node)>)> = data["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c.get("batched").is_none())
        .map(|c| (target(&c["target"]), genome(&c["genome"])))
        .collect();
    let reps = 20;
    let start = std::time::Instant::now();
    for _ in 0..reps {
        for (tg, g) in &cases {
            let sc = score_genome(g, std::slice::from_ref(tg), &ts, parsimony);
            std::hint::black_box(sc.fitness);
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let total = (reps * cases.len()) as f64;
    println!("rust curve: {:.2} genomes/s ({elapsed:.3}s for {total})", total / elapsed);
}

#[test]
fn batched_distances_match_python() {
    let data: Value =
        serde_json::from_str(&std::fs::read_to_string("tests/fixtures/curve.json").unwrap())
            .unwrap();
    let mut checked = 0;
    for case in data["cases"].as_array().unwrap() {
        if case.get("batched").is_none() {
            continue;
        }
        let tg = target(&case["target"]);
        let xs_all: Vec<Vec<f64>> = case["xs"].as_array().unwrap().iter().map(floats).collect();
        let ys_all: Vec<Vec<f64>> = case["ys"].as_array().unwrap().iter().map(floats).collect();
        let xs: Vec<&[f64]> = xs_all.iter().map(Vec::as_slice).collect();
        let ys: Vec<&[f64]> = ys_all.iter().map(Vec::as_slice).collect();
        let (d_ct, d_tc) = batch_errors(&xs, &ys, &tg);
        let want_ct = floats(&case["d_ct"]);
        let want_tc = floats(&case["d_tc"]);
        for i in 0..d_ct.len() {
            assert!(same(d_ct[i], want_ct[i]), "d_ct[{i}] {} vs {}", d_ct[i], want_ct[i]);
            assert!(same(d_tc[i], want_tc[i]), "d_tc[{i}] {} vs {}", d_tc[i], want_tc[i]);
        }
        let want_rough = floats(&case["rough"]);
        for i in 0..xs_all.len() {
            let r = roughness(&xs_all[i], &ys_all[i]);
            assert!(same(r, want_rough[i]), "rough[{i}] {r} vs {}", want_rough[i]);
        }
        assert_eq!(xs_all[0].len(), CURVE_SAMPLES);
        checked += 1;
    }
    assert!(checked >= 3, "only {checked} batched cases checked");
}
