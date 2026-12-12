//! seq2formula server binary.
//!
//! Serves the dashboard and the search API on localhost; the browser opens
//! by default. Flags (same meaning as in the launchers):
//! `--no-browser` keeps it closed, `--port N` binds a fixed port.

use std::path::PathBuf;

use server::{RunManager, Store, run_server};

#[tokio::main]
async fn main() -> std::io::Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(std::path::Path::parent)
        .map_or_else(|| PathBuf::from("."), std::path::Path::to_path_buf);
    let mut open_browser = true;
    let mut port = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--no-browser" => open_browser = false,
            "--port" => port = args.next().and_then(|p| p.parse().ok()),
            _ => {}
        }
    }
    let store = Store::new(root.join("data"));
    let manager = RunManager::new(store, root.clone());
    run_server(manager, root, open_browser, port).await
}
