//! Library storage round-trip: named saved sequences survive a save/load
//! cycle through the same `data/` store the server uses.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use serde_json::{Value, json};
use server::storage::Store;

#[test]
fn library_entries_round_trip_through_the_store() {
    let dir = std::env::temp_dir().join(format!("seq2formula-library-{}", std::process::id()));
    let store = Store::new(&dir);
    let entries = vec![
        json!({"id": 1, "name": "fib", "terms": [1.0, 1.0, 2.0], "ts": "2026-12-14T00:00:00+00:00"}),
        json!({"id": 2, "name": "squares", "terms": [1.0, 4.0, 9.0], "ts": "2026-12-14T00:00:01+00:00"}),
    ];
    store.save("library.json", &Value::Array(entries.clone())).expect("save");
    assert_eq!(store.load("library.json", json!([])), Value::Array(entries));
    // a missing file reads as the default, not an error
    assert_eq!(store.load("nope.json", json!([])), json!([]));
    std::fs::remove_dir_all(&dir).ok();
}
