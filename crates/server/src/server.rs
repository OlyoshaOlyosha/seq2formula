//! Router, WebSocket, static dashboard and the listener.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::extract::State;
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, delete, get, post};
use axum::{Json, Router};
use serde_json::json;
use tower_http::set_header::SetResponseHeaderLayer;

use crate::manager::SharedManager;

/// Static assets served under `/static`.
#[derive(Clone)]
struct StaticDir(Arc<PathBuf>);

/// The Router of the server, with `manager` as state and `root` as the
/// project directory (static files and the puzzle library live under it).
pub fn router(manager: SharedManager, root: &Path) -> Router {
    let static_dir = StaticDir(Arc::new(root.join("static")));
    Router::new()
        .route("/api/puzzles", get(crate::routes::get_puzzles))
        .route("/api/stats", get(crate::routes::get_stats))
        .route("/api/history", get(crate::routes::get_history))
        .route("/api/hall", get(crate::routes::get_hall))
        .route("/api/curiosities", get(crate::routes::get_curiosities))
        .route("/api/curves", get(crate::routes::get_curves))
        .route("/api/curve_curiosities", get(crate::routes::get_curve_curiosities))
        .route("/api/drawings", get(crate::routes::get_drawings).post(crate::routes::save_drawing))
        .route("/api/drawings/{id}", delete(crate::routes::delete_drawing))
        .route(
            "/api/library",
            get(crate::routes::get_seq_library).post(crate::routes::save_seq_library),
        )
        .route("/api/library/{id}", delete(crate::routes::delete_seq_library))
        .route("/api/settings", get(crate::routes::get_settings).post(crate::routes::post_settings))
        .route("/api/status", get(crate::routes::get_status))
        .route("/api/autopilot", post(crate::routes::post_autopilot))
        .route("/api/run", post(crate::routes::post_run))
        .route("/api/control", post(crate::routes::post_control))
        .route("/api/speed", post(crate::routes::post_speed))
        .route("/api/server/restart", post(crate::routes::post_server_restart))
        .route("/ws", any(ws_handler))
        .with_state(manager)
        .route("/", get(index))
        .route("/neuro", get(neuro_page))
        .route("/static/{*path}", get(serve_static))
        .layer(no_cache_layer())
        .layer(axum::extract::DefaultBodyLimit::max(8 * 1024 * 1024))
        .with_state(static_dir)
}

/// Serve a file from `static/` (`/static/<path>`).
async fn serve_static(
    State(static_dir): State<StaticDir>,
    axum::extract::Path(path): axum::extract::Path<String>,
) -> Response {
    let base = static_dir.0.as_path();
    let full = base.join(&path);
    // confine to the static directory
    let Ok(canonical) = dunce_canonical(&full) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let Ok(base_canonical) = dunce_canonical(base) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    if !canonical.starts_with(&base_canonical) || !canonical.is_file() {
        return StatusCode::NOT_FOUND.into_response();
    }
    match tokio::fs::read(&canonical).await {
        Ok(bytes) => {
            let mime = mime_of(&canonical);
            let mut res = bytes.into_response();
            res.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
            res
        }
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

fn dunce_canonical(path: &Path) -> std::io::Result<PathBuf> {
    std::fs::canonicalize(path)
}

fn mime_of(path: &Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "ttf" => "font/ttf",
        _ => "application/octet-stream",
    }
}

/// `GET /` - the dashboard.
async fn index(State(static_dir): State<StaticDir>) -> Response {
    serve_page(&static_dir, "index.html").await
}

/// `GET /neuro` - the neuro training visualizer.
async fn neuro_page(State(static_dir): State<StaticDir>) -> Response {
    serve_page(&static_dir, "neuro.html").await
}

async fn serve_page(static_dir: &StaticDir, name: &str) -> Response {
    match tokio::fs::read(static_dir.0.join(name)).await {
        Ok(bytes) => {
            let mut res = bytes.into_response();
            res.headers_mut()
                .insert(header::CONTENT_TYPE, HeaderValue::from_static("text/html; charset=utf-8"));
            res
        }
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

/// Every response is `no-store`: the local app must never show stale files.
fn no_cache_layer() -> SetResponseHeaderLayer<HeaderValue> {
    SetResponseHeaderLayer::overriding(
        header::CACHE_CONTROL,
        HeaderValue::from_static("no-store, no-cache, must-revalidate, max-age=0"),
    )
}

/// `/ws` - send the snapshot, then stream run events; incoming text is
/// ignored (the socket is receive-only by design).
async fn ws_handler(ws: WebSocketUpgrade, State(manager): State<SharedManager>) -> Response {
    ws.on_upgrade(move |socket| handle_socket(socket, manager))
}

async fn handle_socket(mut socket: WebSocket, manager: SharedManager) {
    let snapshot = manager.snapshot();
    if socket.send(Message::Text(snapshot.to_string().into())).await.is_err() {
        return;
    }
    let mut events = manager.events.subscribe();
    loop {
        tokio::select! {
            event = events.recv() => match event {
                Ok(text) => {
                    if socket.send(Message::Text(text.into())).await.is_err() {
                        return;
                    }
                }
                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                Err(tokio::sync::broadcast::error::RecvError::Closed) => return,
            },
            incoming = socket.recv() => match incoming {
                Some(Ok(Message::Close(_)) | Err(_)) | None => return,
                Some(Ok(_)) => {}
            },
        }
    }
}

/// Start the server on `addr`, opening `root/index.html` via `open` when
/// `open_browser` is set.
///
/// # Errors
/// The listener cannot bind.
pub async fn serve(
    manager: SharedManager,
    root: PathBuf,
    addr: SocketAddr,
    open_browser: bool,
) -> std::io::Result<()> {
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let actual = listener.local_addr()?;
    if open_browser {
        let url = format!("http://{actual}");
        println!("Starting seq2formula on {url}");
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(1500));
            let _ = open_in_browser(&url);
        });
    } else {
        println!("seq2formula listening on http://{actual}");
    }
    axum::serve(listener, router(manager, &root)).await
}

fn open_in_browser(url: &str) -> std::io::Result<()> {
    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = std::process::Command::new("cmd");
        c.args(["/C", "start", "", url]);
        c
    };
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = std::process::Command::new("open");
        c.arg(url);
        c
    };
    #[cfg(all(unix, not(target_os = "macos")))]
    let mut cmd = {
        let mut c = std::process::Command::new("xdg-open");
        c.arg(url);
        c
    };
    cmd.spawn().map(|_| ())
}

/// First free port in `start..start+100`.
///
/// # Errors
/// No free port in the range.
pub fn find_free_port(start: u16) -> std::io::Result<u16> {
    for port in start..start.saturating_add(100) {
        if std::net::TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return Ok(port);
        }
    }
    Err(std::io::Error::other("no free port in range"))
}

/// Convenience entry point used by the binary: bind `port` (or a free one
/// from 8002), serve.
///
/// # Errors
/// The listener cannot bind.
pub async fn run_server(
    manager: SharedManager,
    root: PathBuf,
    open_browser: bool,
    port: Option<u16>,
) -> std::io::Result<()> {
    let port = match port {
        Some(p) => p,
        None => find_free_port(8002)?,
    };
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
    serve(manager, root, addr, open_browser).await
}

/// An unused placeholder so `Json`/`json` stay out of the import list.
const _: Option<fn() -> Json<serde_json::Value>> = None;
const _: serde_json::Value = json!(null);
