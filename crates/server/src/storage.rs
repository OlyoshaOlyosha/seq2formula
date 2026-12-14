//! Small JSON-file storage: one writer at a time, plain saves.
//!
//! Every file lives under `data/` and is capped; a corrupt or missing file
//! reads as its default instead of failing the request, exactly like the
//! Python server.

use std::fs;
use std::path::{Path, PathBuf};

/// Caps and bounds shared with the Python server.
pub mod limits {
    /// Solved runs kept in `history.json`.
    pub const HISTORY_CAP: usize = 500;
    /// Gallery entries kept across all runs in `curiosities.json`.
    pub const CURIOSITY_CAP: usize = 60;
    /// Best entries saved from one run.
    pub const CURIOSITY_PER_RUN: usize = 4;
    /// Finished curve runs kept in `curves.json`.
    pub const CURVES_CAP: usize = 100;
    /// Near-miss curve drawings kept in `curve_curiosities.json`.
    pub const CURVE_CURIOSITY_CAP: usize = 40;
    /// User-saved drawings kept in `curve_drawings.json`.
    pub const DRAWINGS_CAP: usize = 50;
    /// User-saved sequences kept in `library.json`.
    pub const LIBRARY_CAP: usize = 200;
    /// Lower bound of the near-miss band (two-sided distance).
    pub const CURVE_CURIOSITY_MIN: f64 = 0.002;
    /// Upper bound of the near-miss band.
    pub const CURVE_CURIOSITY_MAX: f64 = 0.10;
    /// Shortest accepted sequence.
    pub const MIN_TERMS: usize = 2;
    /// Longest accepted sequence.
    pub const MAX_TERMS: usize = 32;
    /// Largest absolute term value.
    pub const TERM_ABS_LIMIT: f64 = 1e9;
    /// Fewest curve-mode target points.
    pub const MIN_POINTS: usize = 2;
    /// Most curve-mode target points (per stroke and in total).
    pub const MAX_POINTS: usize = 600;
    /// Default generations per second of a new run.
    pub const DEFAULT_GPS: f64 = 100.0;
}

/// The `data/` directory and the files inside it.
#[derive(Debug, Clone)]
pub struct Store {
    /// `data/` itself.
    pub dir: PathBuf,
}

impl Store {
    /// A store rooted at `dir` (created on first save).
    #[must_use]
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    /// Path of a file inside the store.
    #[must_use]
    pub fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    /// Read a JSON file, or `default` when it is missing or corrupt.
    #[must_use]
    pub fn load(&self, name: &str, default: serde_json::Value) -> serde_json::Value {
        read_json(&self.path(name)).unwrap_or(default)
    }

    /// Write a JSON file (pretty, non-ASCII kept readable).
    ///
    /// # Errors
    /// Propagates the filesystem error.
    pub fn save(&self, name: &str, data: &serde_json::Value) -> std::io::Result<()> {
        write_json(&self.path(name), data)
    }

    /// Append to a capped JSON array file.
    ///
    /// # Errors
    /// Propagates the filesystem error.
    pub fn append_capped(
        &self,
        name: &str,
        entry: serde_json::Value,
        cap: usize,
    ) -> std::io::Result<()> {
        let mut items = self.load(name, serde_json::Value::Array(Vec::new()));
        if let serde_json::Value::Array(list) = &mut items {
            list.push(entry);
            let keep = list.len().saturating_sub(cap);
            list.drain(..keep);
        }
        self.save(name, &items)
    }
}

/// Read and parse a JSON file.
///
/// # Errors
/// Missing file or invalid JSON.
#[must_use]
pub fn read_json(path: &Path) -> Option<serde_json::Value> {
    let text = fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

/// Write a JSON file, creating the parent directory.
///
/// # Errors
/// Propagates the filesystem error.
pub fn write_json(path: &Path, data: &serde_json::Value) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_string_pretty(data).map_err(std::io::Error::other)?;
    fs::write(path, text)
}

/// Python `f"{t:.6g}"` joined by commas - the history key of a sequence.
#[must_use]
pub fn seq_key(terms: &[f64]) -> String {
    terms.iter().map(|t| crate::format::num_text(*t)).collect::<Vec<_>>().join(",")
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn corrupt_files_read_as_the_default() {
        let dir = std::env::temp_dir().join("seq2formula_store_test");
        let store = Store::new(&dir);
        fs::create_dir_all(&dir).expect("dir");
        fs::write(store.path("x.json"), "{not json").expect("write");
        assert_eq!(store.load("x.json", serde_json::json!([])), serde_json::json!([]));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn appending_keeps_the_cap() {
        let dir = std::env::temp_dir().join("seq2formula_store_cap_test");
        let store = Store::new(&dir);
        for i in 0..5 {
            store.append_capped("a.json", serde_json::json!(i), 3).expect("append");
        }
        assert_eq!(store.load("a.json", serde_json::json!([])), serde_json::json!([2, 3, 4]));
        let _ = fs::remove_dir_all(&dir);
    }
}
