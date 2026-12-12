//! seq2formula server: REST control + WebSocket events + static dashboard.
//!
//! Rust port of `app.py`. The dashboard in `static/` is served unchanged;
//! the JSON contract is the one the Python server spoke.

pub mod config;
pub mod format;
pub mod manager;
pub mod routes;
pub mod server;
pub mod storage;

pub use config::{CommonConfig, Settings};
pub use format::num_text;
pub use manager::{RunManager, SharedManager};
pub use server::run_server;
pub use storage::{Store, limits, seq_key};
