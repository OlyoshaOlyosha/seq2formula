//! Small JSON-file storage: one writer at a time, plain saves.
//!
//! Every file lives under `data/` and is capped; a corrupt or missing file
//! reads as its default instead of failing the request, exactly like the
//! Python server. Writes are atomic (temp file + rename) and every
//! read-modify-write of one store shares a lock, so a crash or a second
//! request can never leave a half-written or silently lost file.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

/// Caps and bounds shared with the Python server.
pub mod limits {
    /// Generations/s the pacing loop can be driven at (the speed slider's
    /// upper bound and the request validation bound).
    pub const SPEED_MAX: f64 = 1000.0;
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
    /// Serializes every read-modify-write of this store (clones share it).
    lock: Arc<Mutex<()>>,
}

impl Store {
    /// A store rooted at `dir` (created on first save).
    #[must_use]
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into(), lock: Arc::new(Mutex::new(())) }
    }

    /// Path of a file inside the store.
    #[must_use]
    pub fn path(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    /// Run `f` while holding the store lock (a poisoned lock still runs:
    /// the data files are the source of truth, not the in-memory state).
    fn exclusive<R>(&self, f: impl FnOnce() -> R) -> R {
        let _guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        f()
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
        self.exclusive(|| write_json(&self.path(name), data))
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
        self.update_array(name, |list| {
            list.push(entry);
            let keep = list.len().saturating_sub(cap);
            list.drain(..keep);
        })
    }

    /// Read the array in `name`, let `f` change it, write it back - all under
    /// the store lock, so two requests cannot lose each other's update.
    ///
    /// A file that exists but does not parse is kept aside as
    /// `<name>.corrupt-<millis>` before the fresh array is written, so real
    /// data is never silently replaced by an empty default.
    ///
    /// # Errors
    /// Propagates the filesystem error.
    pub fn update_array<T>(
        &self,
        name: &str,
        f: impl FnOnce(&mut Vec<serde_json::Value>) -> T,
    ) -> std::io::Result<T> {
        self.exclusive(|| {
            let mut items = self.array_for_update(name);
            let out = f(&mut items);
            write_json(&self.path(name), &serde_json::Value::Array(items))?;
            Ok(out)
        })
    }

    /// The array in `name` for a read-modify-write, with a corrupt file
    /// moved aside instead of being overwritten.
    fn array_for_update(&self, name: &str) -> Vec<serde_json::Value> {
        let path = self.path(name);
        if let Some(value) = read_json(&path) {
            return value.as_array().cloned().unwrap_or_default();
        }
        if path.exists() {
            let millis = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_millis());
            let mut aside = path.clone().into_os_string();
            aside.push(format!(".corrupt-{millis}"));
            let _ = fs::rename(&path, PathBuf::from(aside));
        }
        Vec::new()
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

/// Write a JSON file atomically, creating the parent directory: the text
/// goes to `<path>.tmp` first and is renamed over the target, so a reader
/// sees either the old file or the new one, never a truncated one.
///
/// # Errors
/// Propagates the filesystem error.
pub fn write_json(path: &Path, data: &serde_json::Value) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_string_pretty(data).map_err(std::io::Error::other)?;
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = PathBuf::from(tmp);
    fs::write(&tmp, text)?;
    fs::rename(&tmp, path)
}

/// Python `f"{t:.6g}"` joined by commas - the history key of a sequence.
#[must_use]
pub fn seq_key(terms: &[f64]) -> String {
    terms.iter().map(|t| crate::format::num_text(*t)).collect::<Vec<_>>().join(",")
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::*;

    fn temp_store(tag: &str) -> Store {
        let dir =
            std::env::temp_dir().join(format!("seq2formula_store_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        Store::new(&dir)
    }

    #[test]
    fn corrupt_files_read_as_the_default() {
        let store = temp_store("default");
        fs::create_dir_all(&store.dir).expect("dir");
        fs::write(store.path("x.json"), "{not json").expect("write");
        assert_eq!(store.load("x.json", serde_json::json!([])), serde_json::json!([]));
        let _ = fs::remove_dir_all(&store.dir);
    }

    #[test]
    fn appending_keeps_the_cap() {
        let store = temp_store("cap");
        for i in 0..5 {
            store.append_capped("a.json", serde_json::json!(i), 3).expect("append");
        }
        assert_eq!(store.load("a.json", serde_json::json!([])), serde_json::json!([2, 3, 4]));
        let _ = fs::remove_dir_all(&store.dir);
    }

    #[test]
    fn a_corrupt_file_is_kept_aside_before_a_write() {
        let store = temp_store("corrupt");
        fs::create_dir_all(&store.dir).expect("dir");
        fs::write(store.path("a.json"), "[1, 2").expect("write");
        store.append_capped("a.json", serde_json::json!(7), 10).expect("append");
        assert_eq!(store.load("a.json", serde_json::json!([])), serde_json::json!([7]));
        let aside = fs::read_dir(&store.dir)
            .expect("dir")
            .filter_map(Result::ok)
            .find(|e| e.file_name().to_string_lossy().starts_with("a.json.corrupt-"))
            .expect("the corrupt file was kept aside");
        assert_eq!(fs::read_to_string(aside.path()).expect("read"), "[1, 2");
        let _ = fs::remove_dir_all(&store.dir);
    }

    #[test]
    fn concurrent_appends_lose_nothing() {
        let store = temp_store("concurrent");
        std::thread::scope(|s| {
            for t in 0..8 {
                let store = store.clone();
                s.spawn(move || {
                    for i in 0..25 {
                        store
                            .append_capped("a.json", serde_json::json!(t * 100 + i), 1000)
                            .expect("append");
                    }
                });
            }
        });
        let items = store.load("a.json", serde_json::json!([]));
        let list = items.as_array().expect("array");
        assert_eq!(list.len(), 200);
        let sum: i64 = list.iter().filter_map(serde_json::Value::as_i64).sum();
        let expected: i64 = (0..8).map(|t| (0..25).map(|i| t * 100 + i).sum::<i64>()).sum();
        assert_eq!(sum, expected);
        let _ = fs::remove_dir_all(&store.dir);
    }
}
