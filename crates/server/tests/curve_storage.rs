//! Curve-mode storage round-trip: a `curves.json` written by the Python server
//! is read, extended with an entry produced by the Rust engine, and written
//! back with the same shape and values.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::Path;

use engine::curve::{CurveConfig, CurveGP};
use serde_json::{Value, json};
use server::storage::{Store, limits, read_json, write_json};

fn fixture() -> Vec<Value> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/curves_python.json");
    let data = read_json(&path).expect("the Python-written fixture parses");
    let serde_json::Value::Array(items) = data else {
        panic!("curves.json is an array");
    };
    items
}

/// A real entry as `RunManager::finalize` builds it for curve mode.
fn rust_entry() -> Value {
    let circle: Vec<(f64, f64)> = (0..64)
        .map(|i| {
            let angle = std::f64::consts::TAU * f64::from(i) / 64.0;
            (0.5 + 0.4 * angle.cos(), 0.5 + 0.4 * angle.sin())
        })
        .collect();
    let cfg = CurveConfig { population: 40, seed: Some(7), ..CurveConfig::default() };
    let strokes = [circle.clone()];
    let mut gp = CurveGP::new(&strokes, cfg).expect("a valid stroke set");
    for _ in 0..3 {
        gp.step();
    }
    let best = gp.best_ever.as_ref().expect("a best after a step");
    let mut entry = best.entry(false);
    let obj = entry.as_object_mut().expect("an entry is an object");
    obj.insert("ts".into(), json!("2026-12-12T00:00:00+00:00"));
    obj.insert("points".into(), json!(circle));
    obj.insert("strokes".into(), Value::Null);
    obj.insert("preset".into(), json!("circle"));
    obj.insert("formula".into(), Value::Null);
    obj.insert("formula_ast".into(), Value::Null);
    obj.insert("generations".into(), json!(3));
    obj.insert("time_s".into(), json!(0.5));
    obj.insert("settings".into(), json!({"population": 40}));
    obj.insert("seed".into(), json!(7));
    entry
}

#[test]
fn a_python_curves_file_round_trips_through_the_rust_store() {
    let entries = fixture();
    let python_keys: Vec<&str> = {
        let mut keys: Vec<&str> =
            entries.last().unwrap().as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        keys
    };

    // The Rust entry has exactly the keys the Python server wrote.
    let entry = rust_entry();
    let mut rust_keys: Vec<&str> = entry.as_object().unwrap().keys().map(String::as_str).collect();
    rust_keys.sort_unstable();
    assert_eq!(rust_keys, python_keys);

    // Read -> write -> read keeps every value (floats included).
    let dir = std::env::temp_dir().join("seq2formula_curve_storage_test");
    let store = Store::new(&dir);
    let original = Value::Array(entries.clone());
    write_json(&store.path("curves.json"), &original).unwrap();
    assert_eq!(read_json(&store.path("curves.json")).unwrap(), original);

    // Appending a run keeps the old entries and the new one intact.
    store.append_capped("curves.json", entry.clone(), limits::CURVES_CAP).unwrap();
    let reloaded = store.load("curves.json", json!([]));
    let items = reloaded.as_array().unwrap();
    assert_eq!(items.len(), entries.len() + 1);
    assert_eq!(&items[..entries.len()], &entries[..]);
    assert_eq!(items.last().unwrap(), &entry);

    // The cap drops the oldest entries, newest last.
    for i in 0..limits::CURVES_CAP + 5 {
        store.append_capped("curves.json", json!({"i": i}), limits::CURVES_CAP).unwrap();
    }
    let capped = store.load("curves.json", json!([]));
    let items = capped.as_array().unwrap();
    assert_eq!(items.len(), limits::CURVES_CAP);
    assert_eq!(items.last().unwrap(), &json!({"i": limits::CURVES_CAP + 4}));
    assert_eq!(items[0], json!({"i": 5}));

    let _ = std::fs::remove_dir_all(&dir);
}
