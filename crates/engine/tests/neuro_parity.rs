//! Regression snapshot of the neuro engine, recorded in
//! `tests/fixtures/neuro.json`: the same weights must give the same masks,
//! context states and policy probabilities, and the same seed must replay
//! the same 30 generations (payload, root probabilities, final weights).
//!
//! The snapshot was first generated from the Python engine; since the
//! Python implementation is gone it is re-recorded from this engine with
//! `regen_neuro_fixture` (run it after an intentional behavior change).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unreadable_literal)]

use engine::grammar::PyRng;
use engine::neuro::{MASK_CMP, MASK_NORMAL, MASK_POW, NeuroConfig, NeuroEngine, NpRng, SLOT_COUNT};
use serde_json::{Value, json};

const TERMS: [[f64; 10]; 5] = [
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
    [1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0, 19.0],
    [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
    [3.0, 6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0, 27.0, 30.0],
    [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625, 0.001953125],
];

fn fixture() -> Value {
    let text =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/neuro.json"))
            .unwrap();
    serde_json::from_str(&text).unwrap()
}

fn fl(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn params(block: &Value) -> Vec<(String, Vec<f64>)> {
    let mut out = Vec::new();
    for name in ["w1", "b1", "w2", "b2", "w3", "b3"] {
        out.push((name.to_string(), fl(&block["weights"][name]["data"])));
    }
    out
}

fn engine_for(terms: &[f64], block: &Value) -> NeuroEngine<PyRng> {
    let cfg = NeuroConfig { seed: 1, ..NeuroConfig::default() };
    // Streams only matter until the weights are loaded from the fixture.
    let mut eng = NeuroEngine::with_rng(terms, cfg, PyRng::new(1), NpRng::new(2));
    let loaded: Vec<(&str, Vec<f64>)> = params(block)
        .into_iter()
        .map(|(n, d)| (Box::leak(n.into_boxed_str()) as &str, d))
        .collect();
    eng.set_policy_weights(&loaded);
    eng
}

fn weight_dist(eng: &NeuroEngine<PyRng>) -> f64 {
    let mut d = 0.0_f64;
    for (_, _, data) in eng.policy.params() {
        for v in data {
            d += v * v;
        }
    }
    d.sqrt()
}

#[test]
fn masks_states_and_forward_match_the_fixture() {
    let fx = fixture();
    for (run, seq) in fx["runs"].as_array().unwrap().iter().zip(TERMS.iter()) {
        let seq: Vec<f64> = seq.to_vec();
        let block = &run["engine"];
        let mut eng = engine_for(&seq, block);
        let vocab: Vec<String> = block["vocab"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(eng.vocab, vocab);
        assert_eq!(eng.in_dim, block["in_dim"].as_u64().unwrap() as usize);
        let feats = fl(&block["puzzle_feats"]);
        let got: Vec<f64> = {
            let mut v = Vec::new();
            let e = &mut eng;
            // state vector of the root context carries the puzzle features
            v.extend_from_slice(&e.state_vec(6, 0, 0)[..feats.len()]);
            v
        };
        for (a, b) in got.iter().zip(feats.iter()) {
            assert!((a - b).abs() < 1e-15, "puzzle feats differ");
        }
        // masks: every (budget, mode, stage) entry
        for (key, expected) in block["masks"].as_object().unwrap() {
            let fields: Vec<&str> = key.split(':').collect();
            let budget: usize = fields[0].parse().unwrap();
            let mode = match fields[1] {
                "pow" => MASK_POW,
                "cmp" => MASK_CMP,
                _ => MASK_NORMAL,
            };
            let stage: usize = fields[2].parse().unwrap();
            let got = eng.legal_mask(budget, mode, stage);
            let want = fl(expected);
            assert_eq!(got, want, "mask {key}");
        }
        // states and forward probabilities
        for (key, expected) in block["states"].as_object().unwrap() {
            let parts: Vec<usize> = key.split(':').map(|p| p.parse().unwrap()).collect();
            let got = eng.state_vec(parts[0], parts[1], parts[2]);
            let want = fl(expected);
            assert_eq!(got.len(), want.len());
            for (a, b) in got.iter().zip(want.iter()) {
                assert!((a - b).abs() < 1e-15, "state {key}");
            }
        }
        let mut rows: Vec<Vec<f64>> = Vec::new();
        let mut want_rows: Vec<Vec<f64>> = Vec::new();
        for (key, expected) in block["forward"].as_object().unwrap() {
            let parts: Vec<usize> = key.split(':').map(|p| p.parse().unwrap()).collect();
            rows.push(eng.state_vec(parts[0], parts[1], parts[2]));
            want_rows.push(fl(expected));
        }
        let (p, _) = eng.policy.forward(&rows);
        let mut worst = 0.0_f64;
        for (got, want) in p.iter().zip(want_rows.iter()) {
            for (a, b) in got.iter().zip(want.iter()) {
                worst = worst.max((a - b).abs());
            }
        }
        assert!(worst < 1e-6, "forward probability diff {worst}");
    }
}

#[test]
fn training_replays_the_recorded_generations() {
    let fx = fixture();
    for (run, seq) in fx["runs"].as_array().unwrap().iter().zip(TERMS.iter()) {
        let seq: Vec<f64> = seq.to_vec();
        let block = &run["engine"];
        let mut eng = engine_for(&seq, block);
        for (i, want) in run["gens"].as_array().unwrap().iter().enumerate() {
            let res = eng.step();
            assert_eq!(res.generation, want["gen"].as_u64().unwrap(), "run {i} gen {i}");
            assert_eq!(res.new_best, want["new_best"].as_bool().unwrap(), "new_best gen {i}");
            assert_eq!(res.solved_now, want["solved_now"].as_bool().unwrap(), "solved_now gen {i}");
            assert_eq!(res.shock, want["shock"].as_bool().unwrap(), "shock gen {i}");
            assert_eq!(res.best.payload()["text"], want["best"]["text"], "best text gen {i}");
            let stats = res.stats.as_object().unwrap();
            let want_stats = want["stats"].as_object().unwrap();
            for key in [
                "reward",
                "best_reward",
                "entropy",
                "baseline",
                "grad_norm",
                "memetic_hits",
                "valid_frac",
                "stage",
                "widened",
            ] {
                if let Some(want) = want_stats.get(key) {
                    let got = &stats[key];
                    match (got.as_f64(), want.as_f64()) {
                        (Some(a), Some(b)) => {
                            let tol = 1e-9 * (1.0 + b.abs());
                            assert!((a - b).abs() <= tol, "run {i} gen {i} stat {key}: {a} vs {b}");
                        }
                        _ => assert_eq!(got, want, "run gen {i} stat {key}"),
                    }
                }
            }
            let want_root = want["root_probs"].as_array().unwrap();
            let got_root = stats["root_probs"].as_array().unwrap();
            assert_eq!(got_root.len(), want_root.len());
            for (g, w) in got_root.iter().zip(want_root.iter()) {
                assert_eq!(g[0], w[0]);
                let (a, b) = (g[1].as_f64().unwrap(), w[1].as_f64().unwrap());
                assert!((a - b).abs() < 1e-6, "root prob {a} vs {b}");
            }
        }
        let want_final = &run["final_weights"];
        let mut worst = 0.0_f64;
        for (name, _, data) in eng.policy.params() {
            let want = fl(&want_final[name]);
            for (a, b) in data.iter().zip(want.iter()) {
                worst = worst.max((a - b).abs());
            }
        }
        assert!(worst < 1e-6, "final weights diff {worst} (norm {})", weight_dist(&eng));
        assert_eq!(eng.solved, run["solved"].as_bool().unwrap());
    }
}

/// Re-record the snapshot from the current engine. Run it after an
/// intentional behavior change, then review the fixture diff:
/// `cargo test -p engine --test neuro_parity regen_neuro_fixture -- --ignored`.
#[test]
#[ignore = "rewrites the fixture; run only after an intentional change"]
fn regen_neuro_fixture() {
    let cfg = NeuroConfig { seed: 1, ..NeuroConfig::default() };
    let config = json!({
        "population": cfg.population,
        "max_depth": cfg.max_depth,
        "lr": cfg.lr,
        "entropy_beta": cfg.entropy_beta,
        "baseline_decay": cfg.baseline_decay,
        "parsimony": cfg.parsimony,
    });
    let mut runs = Vec::new();
    for terms in TERMS {
        let seq: Vec<f64> = terms.to_vec();
        let mut eng = NeuroEngine::with_rng(&seq, cfg.clone(), PyRng::new(1), NpRng::new(2));
        let vocab_len = eng.vocab.len();
        let feats_len = eng.in_dim - (eng.cfg.max_depth + 1) - SLOT_COUNT - vocab_len;
        let mut masks = serde_json::Map::new();
        for budget in 1..=eng.cfg.max_depth {
            for (name, mode) in [("normal", MASK_NORMAL), ("pow", MASK_POW), ("cmp", MASK_CMP)] {
                // The default config has no staged tokens, so stage 0 is all.
                masks.insert(format!("{budget}:{name}:0"), json!(eng.legal_mask(budget, mode, 0)));
            }
        }
        let mut states = serde_json::Map::new();
        let mut forward = serde_json::Map::new();
        for budget in 0..=eng.cfg.max_depth {
            for slot in 0..SLOT_COUNT {
                for last in 0..vocab_len {
                    let key = format!("{budget}:{slot}:{last}");
                    let st = eng.state_vec(budget, slot, last);
                    states.insert(key.clone(), json!(st));
                    let (p, _) = eng.policy.forward(&[st]);
                    forward.insert(key, json!(p[0]));
                }
            }
        }
        let mut weights = serde_json::Map::new();
        for (name, _, data) in eng.policy.params() {
            weights.insert(name.to_string(), json!({"data": data}));
        }
        let mut gens = Vec::new();
        for _ in 0..30 {
            let res = eng.step();
            let gen_stats = res.stats.as_object().unwrap();
            gens.push(json!({
                "gen": res.generation,
                "best": {"text": res.best.payload()["text"]},
                "new_best": res.new_best,
                "solved_now": res.solved_now,
                "solved": res.solved,
                "shock": res.shock,
                "stats": gen_stats,
                "root_probs": gen_stats["root_probs"],
            }));
        }
        let mut final_weights = serde_json::Map::new();
        for (name, _, data) in eng.policy.params() {
            final_weights.insert(name.to_string(), json!(data));
        }
        runs.push(json!({
            "engine": {
                "vocab": eng.vocab,
                "in_dim": eng.in_dim,
                "puzzle_feats": eng.state_vec(eng.cfg.max_depth, 0, 0)[..feats_len],
                "weights": weights,
                "masks": masks,
                "states": states,
                "forward": forward,
            },
            "gens": gens,
            "final_weights": final_weights,
            "solved": eng.solved,
        }));
    }
    let out = json!({"seed": 1, "config": config, "runs": runs});
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/neuro.json");
    std::fs::write(path, serde_json::to_string(&out).unwrap()).unwrap();
}
