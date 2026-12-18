//! Route-level error paths: the status codes the dashboard relies on.
//! The Python server answered validation problems with 422, so these pin
//! 422 (not 400) and 404 for an unknown drawing.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use axum::body::Body;
use axum::http::{Request, StatusCode};
use server::manager::RunManager;
use server::server::router;
use server::storage::Store;
use tower::ServiceExt;

fn app(dir: &std::path::Path) -> axum::Router {
    let manager = RunManager::new(Store::new(dir.to_path_buf()), dir.to_path_buf());
    router(manager, dir)
}

async fn post(app: &axum::Router, path: &str, body: &str) -> (StatusCode, String) {
    let request = Request::post(path)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
    (status, String::from_utf8_lossy(&bytes).to_string())
}

async fn delete(app: &axum::Router, path: &str) -> StatusCode {
    let request = Request::delete(path).body(Body::empty()).unwrap();
    app.clone().oneshot(request).await.unwrap().status()
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("seq2formula-err-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[tokio::test]
async fn invalid_terms_are_rejected() {
    let dir = temp_dir("terms");
    let app = app(&dir);
    // One number is a valid run: it searches a constant formula.
    let (status, _) = post(&app, "/api/run", r#"{"terms":[1]}"#).await;
    assert_eq!(status, StatusCode::OK);
    let (status, body) = post(&app, "/api/run", r#"{"terms":[10000000000]}"#).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(body.contains("terms must be finite numbers within 1e9"), "{body}");
    let (status, _) = post(&app, "/api/run", r#"{"terms":[1,2,"x"]}"#).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    let (status, _) = post(&app, "/api/run", r"{}").await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn invalid_points_and_strokes_are_rejected() {
    let dir = temp_dir("curve");
    let app = app(&dir);
    let (status, body) = post(&app, "/api/run", r#"{"mode":"curve"}"#).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(body.contains("requires points"), "{body}");
    let (status, _) = post(&app, "/api/run", r#"{"mode":"curve","points":[[0,0],[2,2]]}"#).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    let (status, _) = post(&app, "/api/run", r#"{"mode":"curve","strokes":[]}"#).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    std::fs::remove_dir_all(&dir).ok();
}

#[tokio::test]
async fn unknown_puzzle_and_drawing_are_not_found() {
    let dir = temp_dir("missing");
    let app = app(&dir);
    let (status, body) = post(&app, "/api/run", r#"{"puzzle_id":"no-such-puzzle"}"#).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert!(body.contains("unknown puzzle"), "{body}");
    assert_eq!(delete(&app, "/api/drawings/999999").await, StatusCode::NOT_FOUND);
    assert_eq!(delete(&app, "/api/library/999999").await, StatusCode::NOT_FOUND);
    std::fs::remove_dir_all(&dir).ok();
}
