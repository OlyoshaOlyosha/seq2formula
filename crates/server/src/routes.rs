//! REST handlers: the JSON endpoints of the dashboard.
//!
//! Every success body has the same keys and value types as the Python
//! server; errors use `FastAPI`'s `{"detail": "..."}` shape.

use axum::Json;
use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};

use crate::manager::{
    Action, ApiError, AutopilotItem, Mode, RunRequest, SharedManager, Status, control,
    hall_of_fame, next_autopilot_run, start, validate_strokes,
};
use crate::storage::limits;

/// The shared error response: `FastAPI`'s `HTTPException` body.
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let status = StatusCode::from_u16(self.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
        (status, Json(json!({"detail": self.message}))).into_response()
    }
}

/// Body of `POST /api/run`.
#[derive(Debug, Default, serde::Deserialize)]
pub struct RunBody {
    /// `sequence` | `curve` | `neuro`.
    pub mode: Option<String>,
    /// Sequence terms.
    pub terms: Option<Vec<f64>>,
    /// Single-stroke point cloud.
    pub points: Option<Vec<Vec<f64>>>,
    /// Multi-stroke drawing.
    pub strokes: Option<Vec<Vec<Vec<f64>>>>,
    /// Shape preset name.
    pub preset: Option<String>,
    /// Library puzzle.
    pub puzzle_id: Option<String>,
    /// Population override.
    pub population: Option<usize>,
    /// Parsimony override.
    pub parsimony: Option<f64>,
    /// Generation budget override.
    pub max_generations: Option<u64>,
    /// Generations per second.
    pub speed: Option<f64>,
    /// Feature tokens.
    pub ops: Option<Vec<String>>,
    /// Reference formula.
    pub reference: Option<String>,
    /// Fixed seed.
    pub seed: Option<u64>,
    /// Number of populations in the portfolio.
    pub portfolio: Option<usize>,
    /// Functional mode: a target formula to fit instead of a sequence.
    pub target: Option<String>,
    /// Continue from the best saved result for the same sequence.
    #[serde(default)]
    pub resume: bool,
}

/// Body of `POST /api/control`.
#[derive(Debug, serde::Deserialize)]
pub struct ControlBody {
    /// `pause` | `resume` | `step` | `stop` | `continue` | `grammar`.
    pub action: String,
    /// Feature tokens the page currently has enabled; `continue` applies
    /// them to the running search, `grammar` applies them right away.
    pub ops: Option<Vec<String>>,
}

/// Body of `POST /api/speed`.
#[derive(Debug, serde::Deserialize)]
pub struct SpeedBody {
    /// Generations per second.
    pub gps: f64,
}

/// Body of `POST /api/autopilot`.
#[derive(Debug, Default, serde::Deserialize)]
pub struct AutopilotBody {
    /// Queued runs.
    pub items: Vec<AutopilotBodyItem>,
    /// Generations per item.
    pub gens: Option<u64>,
    /// Feature tokens.
    pub ops: Option<Vec<String>>,
}

/// One autopilot item on the wire.
#[derive(Debug, Default, serde::Deserialize)]
pub struct AutopilotBodyItem {
    /// Library puzzle.
    pub puzzle_id: Option<String>,
    /// Explicit terms.
    pub terms: Option<Vec<f64>>,
    /// Reference formula.
    pub reference: Option<String>,
}

/// Body of `POST /api/drawings`.
#[derive(Debug, serde::Deserialize)]
pub struct DrawingBody {
    /// Drawing name (the replace key).
    pub name: String,
    /// Unit-square strokes.
    pub strokes: Vec<Vec<Vec<f64>>>,
}

/// Body of `POST /api/library`.
#[derive(Debug, serde::Deserialize)]
pub struct LibraryBody {
    /// Entry name (the replace key).
    pub name: String,
    /// Sequence terms.
    pub terms: Vec<f64>,
}

fn pairs(points: &[Vec<f64>], what: &str) -> Result<Vec<(f64, f64)>, ApiError> {
    points
        .iter()
        .map(|p| match p.as_slice() {
            [x, y] => Ok((*x, *y)),
            _ => Err(ApiError::unprocessable(format!("each {what} must be [x, y]"))),
        })
        .collect()
}

/// `POST /api/run` - build an engine and start the paced loop.
pub async fn post_run(
    State(manager): State<SharedManager>,
    body: Option<Json<RunBody>>,
) -> Result<Json<Value>, ApiError> {
    let b = body.map(|Json(b)| b).unwrap_or_default();
    let mode = match b.mode.as_deref().unwrap_or("sequence") {
        "sequence" => Mode::Sequence,
        "curve" => Mode::Curve,
        "neuro" => Mode::Neuro,
        other => {
            return Err(ApiError::unprocessable(format!(
                "mode must be sequence|curve|neuro, got {other}"
            )));
        }
    };
    let speed = b.speed.unwrap_or_else(|| manager.settings().speed);
    if !(0.5..=limits::SPEED_MAX).contains(&speed) {
        return Err(ApiError::unprocessable(format!(
            "speed must be within 0.5..{}",
            limits::SPEED_MAX
        )));
    }
    // Same bounds as the Python request model (pydantic Field checks).
    if b.population.is_some_and(|p| !(20..=2000).contains(&p)) {
        return Err(ApiError::unprocessable("population must be within 20..2000"));
    }
    if b.max_generations.is_some_and(|g| !(10..=100_000).contains(&g)) {
        return Err(ApiError::unprocessable("max_generations must be within 10..100000"));
    }
    if b.parsimony.is_some_and(|p| !(0.0..=0.1).contains(&p)) {
        return Err(ApiError::unprocessable("parsimony must be within 0.0..0.1"));
    }
    if b.seed.is_some_and(|s| s > (1 << 31) - 1) {
        return Err(ApiError::unprocessable("seed must be within 0..2**31-1"));
    }
    if b.portfolio.is_some_and(|k| !(1..=16).contains(&k)) {
        return Err(ApiError::unprocessable("portfolio must be within 1..16"));
    }
    let request = RunRequest {
        mode,
        terms: b.terms,
        points: b.points.as_deref().map(|p| pairs(p, "point")).transpose()?,
        strokes: b
            .strokes
            .as_deref()
            .map(|s| s.iter().map(|stroke| pairs(stroke, "point")).collect::<Result<Vec<_>, _>>())
            .transpose()?,
        preset: b.preset,
        puzzle_id: b.puzzle_id,
        population: b.population,
        parsimony: b.parsimony,
        max_generations: b.max_generations,
        speed,
        ops: b.ops,
        reference: b.reference,
        seed: b.seed,
        portfolio: b.portfolio,
        target: b.target,
        resume: b.resume,
    };
    let snapshot = start(&manager, &request)?;
    manager.broadcast(&snapshot);
    Ok(Json(snapshot))
}

/// `GET /api/status` - current run snapshot.
pub async fn get_status(State(manager): State<SharedManager>) -> Json<Value> {
    Json(manager.snapshot())
}

/// `POST /api/control` - pause / resume / step / stop / continue.
pub async fn post_control(
    State(manager): State<SharedManager>,
    Json(body): Json<ControlBody>,
) -> Result<Json<Value>, ApiError> {
    let Some(action) = Action::parse(&body.action) else {
        return Err(ApiError::unprocessable("action must be pause|resume|step|stop|continue"));
    };
    let snapshot = control(&manager, action, body.ops.as_deref())?;
    manager.broadcast(&snapshot);
    Ok(Json(snapshot))
}

/// `POST /api/speed` - change the pace of the running loop.
pub async fn post_speed(
    State(manager): State<SharedManager>,
    Json(body): Json<SpeedBody>,
) -> Result<Json<Value>, ApiError> {
    if !(0.5..=limits::SPEED_MAX).contains(&body.gps) {
        return Err(ApiError::unprocessable(format!(
            "gps must be within 0.5..{}",
            limits::SPEED_MAX
        )));
    }
    {
        let mut s = manager.lock();
        s.delay = 1.0 / body.gps;
    }
    let snapshot = manager.snapshot();
    manager.broadcast(&snapshot);
    Ok(Json(snapshot))
}

/// `POST /api/autopilot` - queue library runs.
pub async fn post_autopilot(
    State(manager): State<SharedManager>,
    Json(body): Json<AutopilotBody>,
) -> Result<Json<Value>, ApiError> {
    {
        let mut s = manager.lock();
        s.is_autopilot = true;
        s.autopilot_queue = body
            .items
            .into_iter()
            .map(|i| AutopilotItem {
                puzzle_id: i.puzzle_id,
                terms: i.terms,
                reference: i.reference,
            })
            .collect();
        s.autopilot_gens = body.gens.unwrap_or(0);
        s.autopilot_ops = body.ops;
    }
    let snapshot = next_autopilot_run(&manager)?;
    manager.broadcast(&snapshot);
    Ok(Json(snapshot))
}

/// `GET /api/puzzles` - library with reference sizes and difficulty badges.
pub async fn get_puzzles(State(manager): State<SharedManager>) -> Json<Value> {
    let history = manager.store.load("history.json", json!([]));
    let engine_sets = engine_sets(history.as_array().map_or(&[], Vec::as_slice));
    let mut puzzles = manager.puzzles();
    let mut best_gens: Vec<(String, u64)> = Vec::new();
    for e in history.as_array().cloned().unwrap_or_default() {
        if e.get("solved") != Some(&json!(true)) {
            continue;
        }
        let Some(key) = e.get("seq_key").and_then(Value::as_str) else { continue };
        let gens = e.get("generations").and_then(Value::as_u64).unwrap_or(0);
        if let Some((_, cur)) = best_gens.iter_mut().find(|(k, _)| k == key) {
            *cur = (*cur).min(gens);
        } else {
            best_gens.push((key.to_string(), gens));
        }
    }
    let mut solved_counts: Vec<u64> = best_gens.iter().map(|(_, g)| *g).collect();
    solved_counts.sort_unstable();
    let (easy, medium) = if solved_counts.len() >= 3 {
        (
            Some(solved_counts[solved_counts.len() / 3]),
            Some(solved_counts[(solved_counts.len() * 2) / 3]),
        )
    } else {
        (None, None)
    };
    for p in &mut puzzles {
        let reference = p.get("reference").and_then(Value::as_str).unwrap_or("");
        let ref_size = calc_ref_size(reference);
        let key = p
            .get("terms")
            .and_then(Value::as_array)
            .map(|a| {
                crate::storage::seq_key(&a.iter().filter_map(Value::as_f64).collect::<Vec<_>>())
            })
            .unwrap_or_default();
        let difficulty = best_gens.iter().find(|(k, _)| *k == key).map_or("unseen", |(_, gens)| {
            match (easy, medium) {
                (Some(e), Some(_m)) if *gens <= e => "easy",
                (Some(_), Some(m)) if *gens <= m => "medium",
                (Some(_), Some(_)) => "hard",
                _ => "medium",
            }
        });
        // the open tier has no reference formula: never a difficulty badge
        let difficulty = if p.get("tier") == Some(&json!(6)) { "open" } else { difficulty };
        if let Some(o) = p.as_object_mut() {
            o.insert("ref_size".into(), json!(ref_size));
            o.insert("difficulty".into(), json!(difficulty));
            let engines = engine_sets
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, e)| e.clone())
                .unwrap_or_default();
            o.insert("engines".into(), json!(engines));
        }
    }
    let curiosities = manager.store.load("curiosities.json", json!([]));
    let hints = hint_rows(&puzzles, curiosities.as_array().map_or(&[], Vec::as_slice));
    Json(json!({"puzzles": puzzles, "hints": hints}))
}

/// Per-puzzle "why unsolved" hints: for every library puzzle the best
/// near-miss (fitness, error, formula) found for it, if any. Near misses
/// come from the curiosities file, matched by their sequence prefix.
// The prefix check is exact on purpose: both sides are terms read back
// from the same JSON, not computed floats.
#[allow(clippy::float_cmp)]
fn hint_rows(puzzles: &[Value], curiosities: &[Value]) -> Vec<Value> {
    let keys: Vec<(String, &Value)> = puzzles
        .iter()
        .filter_map(|p| {
            let terms: Vec<f64> =
                p.get("terms")?.as_array()?.iter().filter_map(Value::as_f64).collect();
            Some((crate::storage::seq_key(&terms), p))
        })
        .collect();
    let mut best: Vec<(String, f64, Value)> = Vec::new();
    for c in curiosities {
        let seq: Vec<f64> = c
            .get("sequence")
            .and_then(Value::as_array)
            .map_or_else(Vec::new, |a| a.iter().filter_map(Value::as_f64).collect());
        if seq.is_empty() {
            continue;
        }
        let Some((key, _)) = keys.iter().find(|(_, p)| {
            p.get("terms").and_then(Value::as_array).is_some_and(|t| {
                t.len() == seq.len()
                    && t.iter().filter_map(Value::as_f64).zip(&seq).all(|(a, b)| a == *b)
            })
        }) else {
            continue;
        };
        let error = c.get("error").and_then(Value::as_f64).unwrap_or(f64::MAX);
        match best.iter_mut().find(|(k, _, _)| k == key) {
            Some((_, e, v)) if *e <= error => {}
            Some((_, e, v)) => {
                *e = error;
                *v = c.clone();
            }
            None => best.push((key.clone(), error, c.clone())),
        }
    }
    best.into_iter()
        .map(|(key, error, c)| {
            json!({
                "key": key,
                "error": error,
                "fitness": c.get("fitness").and_then(Value::as_f64),
                "formula": c.get("formula_text").cloned().unwrap_or(Value::Null),
            })
        })
        .collect()
}

/// `POST /api/server/restart` - relaunch this binary on the same port and
/// exit. The dashboard reconnects over the WebSocket. Refused while a run
/// is active so no in-flight state is cut off.
pub async fn post_server_restart(
    State(manager): State<SharedManager>,
    headers: HeaderMap,
) -> Result<Json<Value>, ApiError> {
    {
        let state = manager.lock();
        if matches!(state.status, Status::Running | Status::Paused) {
            return Err(ApiError::conflict("stop the run before restarting the server"));
        }
    }
    // The port is not stored anywhere: take it from the request's Host.
    let port = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .and_then(|h| h.rsplit(':').next())
        .and_then(|p| p.parse::<u16>().ok());
    let exe = std::env::current_exe()
        .map_err(|e| ApiError::internal(format!("cannot locate the server binary: {e}")))?;
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("--no-browser").arg("--restart-wait").arg("1500");
    if let Some(port) = port {
        cmd.arg("--port").arg(port.to_string());
    }
    cmd.stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd.spawn().map_err(|e| ApiError::internal(format!("cannot start the new server: {e}")))?;
    // Let the response leave before this process dies; the child waits
    // `--restart-wait` ms so the port is free by the time it binds.
    tokio::spawn(async {
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        std::process::exit(0);
    });
    Ok(Json(json!({"ok": true, "port": port})))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod hint_tests {
    use super::*;

    #[test]
    fn hints_keep_the_best_near_miss_per_puzzle() {
        let puzzles = vec![
            json!({"id": "a", "terms": [1.0, 2.0, 4.0]}),
            json!({"id": "b", "terms": [1.0, 3.0, 5.0]}),
        ];
        let curiosities = vec![
            json!({"sequence": [1.0, 2.0, 4.0], "error": 0.2, "formula_text": "worst"}),
            json!({"sequence": [1.0, 2.0, 4.0], "error": 0.05, "formula_text": "better",
                   "fitness": -0.3}),
            json!({"sequence": [9.0, 9.0], "error": 0.01, "formula_text": "unrelated"}),
        ];
        let rows = hint_rows(&puzzles, &curiosities);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["formula"], "better");
        assert!((rows[0]["error"].as_f64().unwrap() - 0.05).abs() < 1e-12);
    }

    #[test]
    fn hints_ignore_puzzles_without_a_near_miss() {
        let puzzles = vec![json!({"id": "b", "terms": [1.0, 3.0, 5.0]})];
        let rows = hint_rows(&puzzles, &[json!({"sequence": [1.0], "error": 0.1})]);
        assert_eq!(rows, [] as [serde_json::Value; 0]);
    }
}

/// Reference-formula size, a port of the JS weight calculator.
#[must_use]
pub fn calc_ref_size(text: &str) -> f64 {
    if text.is_empty() {
        return 0.0;
    }
    let mut formatted = text.to_lowercase();
    for (from, to) in [("√", " sqrt "), ("∛", " cbrt "), ("π", " pi "), ("!", " ! ")] {
        formatted = formatted.replace(from, to);
    }
    // (\d)([a-z(]) -> \1 * \2 and (\))([a-z0-9(]) -> \1 * \2
    let bytes: Vec<char> = formatted.chars().collect();
    let mut spaced = String::new();
    for (i, &c) in bytes.iter().enumerate() {
        spaced.push(c);
        if let Some(&next) = bytes.get(i + 1) {
            let a = c;
            if (a.is_ascii_digit() && (next.is_ascii_lowercase() || next == '('))
                || (a == ')' && (next.is_ascii_alphanumeric() || next == '('))
            {
                spaced.push_str(" * ");
            }
        }
    }
    let mut size = 0.0;
    let mut token = String::new();
    let mut tokens: Vec<String> = Vec::new();
    let flush = |token: &mut String, tokens: &mut Vec<String>| {
        if !token.is_empty() {
            tokens.push(std::mem::take(token));
        }
    };
    let chars: Vec<char> = spaced.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_digit() {
            let mut j = i;
            while j < chars.len() && chars[j].is_ascii_digit() {
                j += 1;
            }
            if j < chars.len() && chars[j] == '.' {
                j += 1;
                while j < chars.len() && chars[j].is_ascii_digit() {
                    j += 1;
                }
            }
            tokens.push(chars[i..j].iter().collect());
            i = j;
            continue;
        }
        if c.is_ascii_lowercase() {
            let mut j = i;
            while j < chars.len() && chars[j].is_ascii_lowercase() {
                j += 1;
            }
            token.push_str(&chars[i..j].iter().collect::<String>());
            flush(&mut token, &mut tokens);
            i = j;
            continue;
        }
        if c.is_whitespace() {
            flush(&mut token, &mut tokens);
            i += 1;
            continue;
        }
        flush(&mut token, &mut tokens);
        tokens.push(c.to_string());
        i += 1;
    }
    flush(&mut token, &mut tokens);
    for t in tokens {
        match t.as_str() {
            "(" | ")" => {}
            "sqrt" | "cbrt" | "fact" | "abs" | "sin" | "cos" | "tan" | "ln" | "!" | "%" | "mod" => {
                size += 2.0;
            }
            "+" | "-" | "*" | "/" | "^" | "n" | "pi" | "e" | "prev" => size += 1.0,
            _ => {
                if let Ok(num) = t.parse::<f64>() {
                    size +=
                        if num < 1.0 { 1.0 } else { num.abs().trunc().to_string().len() as f64 };
                }
            }
        }
    }
    size
}

/// Operator occurrences in the best solved formula of each sequence.
fn operator_counts(best: &[(String, Value)]) -> Vec<(String, u64)> {
    fn walk(ast: &Value, counts: &mut std::collections::HashMap<String, u64>) {
        let Some(obj) = ast.as_object() else { return };
        let Some(kind) = obj.get("t").and_then(Value::as_str) else { return };
        let (label, children): (&str, &[&str]) = match kind {
            "c" | "n" => return,
            "p" => ("prev", &[]),
            "~" => ("neg", &["x"]),
            "f" => (obj.get("n").and_then(Value::as_str).unwrap_or("?"), &["x"]),
            "if" => ("if", &["c", "a", "b"]),
            op => (op, &["l", "r"]),
        };
        *counts.entry(label.to_string()).or_default() += 1;
        for key in children {
            if let Some(child) = obj.get(*key) {
                walk(child, counts);
            }
        }
    }
    let mut counts = std::collections::HashMap::new();
    for (_, entry) in best {
        if let Some(ast) = entry.get("formula_ast") {
            walk(ast, &mut counts);
        }
    }
    let mut out: Vec<(String, u64)> = counts.into_iter().collect();
    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

/// Solved best entries per engine: `(gp, neuro)`. Entries written before the
/// engine field existed count for neither.
fn engine_counts(best: &[(String, Value)]) -> (u64, u64) {
    best.iter().fold((0, 0), |(gp, neuro), (_, e)| match e.get("engine").and_then(Value::as_str) {
        Some("gp") => (gp + 1, neuro),
        Some("neuro") => (gp, neuro + 1),
        _ => (gp, neuro),
    })
}

/// Per-sequence engines that solved it at least once, `seq_key -> ["gp",
/// "neuro"]` in a fixed order. Unsolved entries and ones without an engine
/// (older runs, curve runs) are ignored.
fn engine_sets(history: &[Value]) -> Vec<(String, Vec<String>)> {
    let mut sets: Vec<(String, Vec<String>)> = Vec::new();
    for e in history {
        if e.get("solved") != Some(&json!(true)) {
            continue;
        }
        let (Some(key), Some(engine)) =
            (e.get("seq_key").and_then(Value::as_str), e.get("engine").and_then(Value::as_str))
        else {
            continue;
        };
        if engine != "gp" && engine != "neuro" {
            continue;
        }
        match sets.iter_mut().find(|(k, _)| k == key) {
            Some((_, engines)) => {
                if !engines.iter().any(|x| x == engine) {
                    engines.push(engine.to_string());
                    engines.sort();
                }
            }
            None => sets.push((key.to_string(), vec![engine.to_string()])),
        }
    }
    sets
}

/// The newest runs for the summary: `(puzzle or sequence, gens, time,
/// solved, engine)`, newest first, `n` at most. Entries without a saved
/// run outcome are kept - the user wants to see failures too.
fn recent_runs(history: &[Value], n: usize) -> Vec<Value> {
    history
        .iter()
        .rev()
        .take(n)
        .map(|e| {
            json!({
                "label": e
                    .get("puzzle")
                    .and_then(|p| p.get("name"))
                    .cloned()
                    .or_else(|| e.get("sequence").cloned())
                    .unwrap_or(Value::Null),
                "generations": e.get("generations").cloned().unwrap_or(Value::Null),
                "time_s": e.get("time_s").cloned().unwrap_or(Value::Null),
                "solved": e.get("solved").cloned().unwrap_or(json!(false)),
                "engine": e.get("engine").cloned().unwrap_or(Value::Null),
            })
        })
        .collect()
}

/// Solved fraction per tier as a funnel row: `(tier, solved, total)`.
/// `solved` counts library puzzles of the tier solved at least once.
fn funnel_rows(puzzles: &[Value], solved_keys: &[String]) -> Vec<Value> {
    (1..=5)
        .map(|tier| {
            let total = puzzles.iter().filter(|p| p.get("tier") == Some(&json!(tier))).count();
            let solved = puzzles
                .iter()
                .filter(|p| p.get("tier") == Some(&json!(tier)))
                .filter(|p| {
                    p.get("terms").and_then(Value::as_array).is_some_and(|a| {
                        let key = crate::storage::seq_key(
                            &a.iter().filter_map(Value::as_f64).collect::<Vec<_>>(),
                        );
                        solved_keys.contains(&key)
                    })
                })
                .count();
            json!({"tier": tier, "solved": solved, "total": total, "never": total - solved})
        })
        .collect()
}

/// `GET /api/stats` - library-wide summary from history.
pub async fn get_stats(State(manager): State<SharedManager>) -> Json<Value> {
    let history = manager.store.load("history.json", json!([]));
    let puzzles = manager.puzzles();
    let mut best: Vec<(String, Value)> = Vec::new();
    for entry in history.as_array().cloned().unwrap_or_default() {
        if entry.get("solved") != Some(&json!(true)) {
            continue;
        }
        let Some(key) = entry.get("seq_key").and_then(Value::as_str) else { continue };
        let gens = entry.get("generations").and_then(Value::as_u64).unwrap_or(u64::MAX);
        if let Some((_, cur)) = best.iter_mut().find(|(k, _)| k == key) {
            if gens < cur.get("generations").and_then(Value::as_u64).unwrap_or(u64::MAX) {
                *cur = entry;
            }
        } else {
            best.push((key.to_string(), entry));
        }
    }
    let mut by_tier = Vec::new();
    for tier in 1..=5 {
        let tier_puzzles: Vec<&Value> =
            puzzles.iter().filter(|p| p.get("tier") == Some(&json!(tier))).collect();
        let mut tier_best: Vec<Value> = Vec::new();
        for p in &tier_puzzles {
            let key = p
                .get("terms")
                .and_then(Value::as_array)
                .map(|a| {
                    crate::storage::seq_key(&a.iter().filter_map(Value::as_f64).collect::<Vec<_>>())
                })
                .unwrap_or_default();
            if let Some((_, e)) = best.iter().find(|(k, _)| *k == key) {
                tier_best.push(e.clone());
            }
        }
        let gens: Vec<u64> =
            tier_best.iter().filter_map(|e| e.get("generations").and_then(Value::as_u64)).collect();
        let avg = if gens.is_empty() {
            Value::Null
        } else {
            json!(engine::gp::py_round(gens.iter().sum::<u64>() as f64 / gens.len() as f64, 1))
        };
        let record = tier_best
            .iter()
            .min_by_key(|e| e.get("generations").and_then(Value::as_u64).unwrap_or(u64::MAX))
            .cloned()
            .unwrap_or(Value::Null);
        by_tier.push(json!({
            "tier": tier,
            "total": tier_puzzles.len(),
            "solved": tier_best.len(),
            "avg_gens": avg,
            "record": record,
        }));
    }
    let mut records: Vec<Value> = best
        .iter()
        .map(|(_, e)| e.clone())
        .filter(|e| e.get("puzzle").is_some_and(|p| !p.is_null()))
        .collect();
    records.sort_by_key(|e| e.get("generations").and_then(Value::as_u64).unwrap_or(u64::MAX));
    records.truncate(5);
    let clean: Vec<Value> = records
        .iter()
        .map(|e| {
            let mut o = json!({});
            for k in ["puzzle", "sequence", "formula", "generations", "time_s", "size"] {
                o[k] = e.get(k).cloned().unwrap_or(Value::Null);
            }
            let key = e.get("seq_key").cloned().unwrap_or(Value::Null);
            let attempts = history.as_array().map_or(0, |h| {
                h.iter()
                    .filter(|x| {
                        x.get("solved") == Some(&json!(true)) && x.get("seq_key") == Some(&key)
                    })
                    .count()
            });
            o["attempts"] = json!(attempts);
            o
        })
        .collect();
    Json(json!({
        // the open tier has no known formula, so it is not part of the rated total
        "total": puzzles.iter().filter(|p| p.get("tier") != Some(&json!(6))).count(),
        "solved": best.len(),
        "by_tier": by_tier,
        "records": clean,
        "funnel": funnel_rows(&puzzles, &best.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>()),
        "engines": {
            "gp": engine_counts(&best).0,
            "neuro": engine_counts(&best).1,
        },
        "operators": operator_counts(&best)
            .into_iter()
            .map(|(op, count)| json!({"op": op, "count": count}))
            .collect::<Vec<_>>(),
        "recent": recent_runs(history.as_array().map_or(&[], Vec::as_slice), 5),
    }))
}

/// `GET /api/history` - newest 100 history entries.
pub async fn get_history(State(manager): State<SharedManager>) -> Json<Value> {
    let history = manager.store.load("history.json", json!([]));
    let mut items = history.as_array().cloned().unwrap_or_default();
    items.reverse();
    items.truncate(100);
    Json(json!({"history": items}))
}

/// `GET /api/hall` - shortest formula per sequence.
pub async fn get_hall(State(manager): State<SharedManager>) -> Json<Value> {
    Json(json!({"hall": hall_of_fame(&manager)}))
}

/// `GET /api/curiosities` - near-correct monsters gallery.
pub async fn get_curiosities(State(manager): State<SharedManager>) -> Json<Value> {
    Json(json!({"curiosities": manager.store.load("curiosities.json", json!([]))}))
}

/// `GET /api/curves` - finished curve runs.
pub async fn get_curves(State(manager): State<SharedManager>) -> Json<Value> {
    let curves = manager.store.load("curves.json", json!([]));
    let mut items = curves.as_array().cloned().unwrap_or_default();
    items.reverse();
    items.truncate(limits::CURVES_CAP);
    Json(json!({"curves": items}))
}

/// `GET /api/curve_curiosities` - near-miss curve gallery.
pub async fn get_curve_curiosities(State(manager): State<SharedManager>) -> Json<Value> {
    let curios = manager.store.load("curve_curiosities.json", json!([]));
    let mut items = curios.as_array().cloned().unwrap_or_default();
    items.reverse();
    items.truncate(limits::CURVE_CURIOSITY_CAP);
    Json(json!({
        "curiosities": items,
        "threshold": {"min": limits::CURVE_CURIOSITY_MIN, "max": limits::CURVE_CURIOSITY_MAX},
    }))
}

/// `GET /api/drawings` - saved drawings, newest first.
pub async fn get_drawings(State(manager): State<SharedManager>) -> Json<Value> {
    let drawings = manager.store.load("curve_drawings.json", json!([]));
    let mut items = drawings.as_array().cloned().unwrap_or_default();
    items.reverse();
    items.truncate(limits::DRAWINGS_CAP);
    Json(json!({"drawings": items}))
}

/// `POST /api/drawings` - save (or replace by name) a drawing.
pub async fn save_drawing(
    State(manager): State<SharedManager>,
    Json(body): Json<DrawingBody>,
) -> Result<Json<Value>, ApiError> {
    if body.name.is_empty() || body.name.chars().count() > 60 {
        return Err(ApiError::unprocessable("name must be 1..60 characters"));
    }
    let parsed =
        body.strokes.iter().map(|stroke| pairs(stroke, "point")).collect::<Result<Vec<_>, _>>()?;
    let strokes = validate_strokes(Some(&parsed))?;
    let id = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    let ts = crate::manager::now_iso();
    manager
        .store
        .update_array("curve_drawings.json", |items| {
            items.retain(|d| d.get("name").and_then(Value::as_str) != Some(body.name.as_str()));
            items.push(json!({
                "id": id,
                "name": body.name,
                "ts": ts,
                "strokes": strokes.iter().map(|s| s.iter().map(|&(x, y)| {
                    json!([engine::gp::py_round(x, 6), engine::gp::py_round(y, 6)])
                }).collect::<Vec<_>>()).collect::<Vec<_>>(),
            }));
            let keep = items.len().saturating_sub(limits::DRAWINGS_CAP);
            items.drain(..keep);
        })
        .map_err(|e| ApiError { status: 500, message: e.to_string() })?;
    Ok(Json(json!({"ok": true})))
}

/// `DELETE /api/drawings/{id}` - remove one drawing.
pub async fn delete_drawing(
    State(manager): State<SharedManager>,
    Path(drawing_id): Path<i64>,
) -> Result<Json<Value>, ApiError> {
    let removed = manager
        .store
        .update_array("curve_drawings.json", |items| {
            let before = items.len();
            items.retain(|d| d.get("id").and_then(Value::as_i64) != Some(drawing_id));
            items.len() != before
        })
        .map_err(|e| ApiError { status: 500, message: e.to_string() })?;
    if !removed {
        return Err(ApiError::not_found("no such drawing"));
    }
    Ok(Json(json!({"ok": true})))
}

/// Insert or replace a library entry by name, keeping the newest `cap`.
fn library_upsert(
    mut items: Vec<Value>,
    name: &str,
    terms: &[f64],
    id: i64,
    ts: &str,
) -> Vec<Value> {
    items.retain(|e| e.get("name").and_then(Value::as_str) != Some(name));
    items.push(json!({"id": id, "name": name, "terms": terms, "ts": ts}));
    let keep = items.len().saturating_sub(limits::LIBRARY_CAP);
    items.drain(..keep);
    items
}

/// Remove one library entry; `None` when the id is unknown.
fn library_remove(items: &[Value], id: i64) -> Option<Vec<Value>> {
    let rest: Vec<Value> =
        items.iter().filter(|e| e.get("id").and_then(Value::as_i64) != Some(id)).cloned().collect();
    (rest.len() != items.len()).then_some(rest)
}

/// `GET /api/library` - saved sequences, newest first.
pub async fn get_seq_library(State(manager): State<SharedManager>) -> Json<Value> {
    let library = manager.store.load("library.json", json!([]));
    let mut items = library.as_array().cloned().unwrap_or_default();
    items.reverse();
    items.truncate(limits::LIBRARY_CAP);
    Json(json!({"entries": items}))
}

/// `POST /api/library` - save (or replace by name) a sequence.
pub async fn save_seq_library(
    State(manager): State<SharedManager>,
    Json(body): Json<LibraryBody>,
) -> Result<Json<Value>, ApiError> {
    let name = body.name.trim();
    if name.is_empty() || name.chars().count() > 60 {
        return Err(ApiError::unprocessable("name must be 1..60 characters"));
    }
    crate::manager::validate_terms(&body.terms)?;
    let id = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX));
    let ts = crate::manager::now_iso();
    manager
        .store
        .update_array("library.json", |items| {
            *items = library_upsert(std::mem::take(items), name, &body.terms, id, &ts);
        })
        .map_err(|e| ApiError { status: 500, message: e.to_string() })?;
    Ok(Json(json!({"ok": true})))
}

/// `DELETE /api/library/{id}` - remove one saved sequence.
pub async fn delete_seq_library(
    State(manager): State<SharedManager>,
    Path(entry_id): Path<i64>,
) -> Result<Json<Value>, ApiError> {
    let removed = manager
        .store
        .update_array("library.json", |items| match library_remove(items, entry_id) {
            Some(rest) => {
                *items = rest;
                true
            }
            None => false,
        })
        .map_err(|e| ApiError { status: 500, message: e.to_string() })?;
    if !removed {
        return Err(ApiError::not_found("no such saved sequence"));
    }
    Ok(Json(json!({"ok": true})))
}

/// `speed_max` is an int in the Python defaults, so keep whole numbers as
/// JSON integers there (everything else stays a float).
fn settings_json(settings: &crate::config::Settings) -> Value {
    let mut v = serde_json::to_value(settings).unwrap_or(json!({}));
    if let Some(o) = v.as_object_mut() {
        for (key, value) in [("speed_max", settings.speed_max), ("speed", settings.speed)] {
            o.insert(
                key.into(),
                if value.fract() == 0.0 { json!(value as i64) } else { json!(value) },
            );
        }
    }
    v
}

/// `GET /api/settings` - stored settings and the defaults.
pub async fn get_settings(State(manager): State<SharedManager>) -> Json<Value> {
    Json(json!({
        "settings": settings_json(&manager.settings()),
        "defaults": settings_json(&crate::config::Settings::default()),
    }))
}

/// `POST /api/settings` - persist the full settings form.
pub async fn post_settings(
    State(manager): State<SharedManager>,
    Json(body): Json<crate::config::Settings>,
) -> Result<Json<Value>, ApiError> {
    let value = serde_json::to_value(&body)
        .map_err(|e| ApiError { status: 500, message: e.to_string() })?;
    manager
        .store
        .save("settings.json", &value)
        .map_err(|e| ApiError { status: 500, message: e.to_string() })?;
    // A live run re-reads the bounds after its next step, so the slider
    // applies without a pause.
    {
        let mut s = manager.lock();
        if matches!(s.status, Status::Running | Status::Paused) {
            s.pending_bounds = Some((body.min_size, body.max_size));
        }
    }
    Ok(Json(json!({
        "settings": settings_json(&manager.settings()),
        "defaults": settings_json(&crate::config::Settings::default()),
    })))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn operator_counts_walk_the_best_formulas() {
        // (n + 3) * sin(n)  and  2 ^ n
        let best = vec![
            (
                "a".to_string(),
                json!({"formula_ast": {"t": "*", "l": {"t": "+", "l": {"t": "n"}, "r": {"t": "c", "v": 3.0}},
                        "r": {"t": "f", "n": "sin", "x": {"t": "n"}}}}),
            ),
            (
                "b".to_string(),
                json!({"formula_ast": {"t": "^", "l": {"t": "c", "v": 2.0}, "r": {"t": "n"}}}),
            ),
            (
                "c".to_string(),
                json!({"formula_ast": {"t": "~", "x": {"t": "if", "c": {"t": ">", "l": {"t": "n"}, "r": {"t": "c", "v": 1.0}},
                                  "a": {"t": "n"}, "b": {"t": "n"}}}}),
            ),
        ];
        assert_eq!(
            operator_counts(&best),
            vec![
                ("*".to_string(), 1),
                ("+".to_string(), 1),
                (">".to_string(), 1),
                ("^".to_string(), 1),
                ("if".to_string(), 1),
                ("neg".to_string(), 1),
                ("sin".to_string(), 1),
            ]
        );
    }

    #[test]
    fn engine_sets_group_the_solved_entries_by_sequence() {
        let history = vec![
            json!({"solved": true, "seq_key": "a", "engine": "gp"}),
            json!({"solved": false, "seq_key": "a", "engine": "neuro"}),
            json!({"solved": true, "seq_key": "a", "engine": "neuro"}),
            json!({"solved": true, "seq_key": "a", "engine": "gp"}),
            json!({"solved": true, "seq_key": "b", "engine": "neuro"}),
            json!({"solved": true, "seq_key": "c"}),
            json!({"solved": true, "seq_key": "d", "engine": "gp"}),
        ];
        assert_eq!(
            engine_sets(&history),
            vec![
                ("a".to_string(), vec!["gp".to_string(), "neuro".to_string()]),
                ("b".to_string(), vec!["neuro".to_string()]),
                ("d".to_string(), vec!["gp".to_string()]),
            ]
        );
    }

    #[test]
    fn funnel_counts_never_solved_puzzles_per_tier() {
        let puzzles = vec![
            json!({"tier": 1, "terms": [1, 2, 4]}),
            json!({"tier": 1, "terms": [1, 3, 5]}),
            json!({"tier": 2, "terms": [2, 4, 8]}),
        ];
        let solved = vec![crate::storage::seq_key(&[1.0, 2.0, 4.0])];
        let rows = funnel_rows(&puzzles, &solved);
        assert_eq!(rows[0], json!({"tier": 1, "solved": 1, "total": 2, "never": 1}));
        assert_eq!(rows[1], json!({"tier": 2, "solved": 0, "total": 1, "never": 1}));
        assert_eq!(rows[4], json!({"tier": 5, "solved": 0, "total": 0, "never": 0}));
    }

    #[test]
    fn engine_counts_only_known_engines() {
        let best = vec![
            ("a".to_string(), json!({"engine": "gp"})),
            ("b".to_string(), json!({"engine": "neuro"})),
            ("c".to_string(), json!({"engine": "gp"})),
            ("d".to_string(), json!({})), // an entry from before the field
        ];
        assert_eq!(engine_counts(&best), (2, 1));
    }

    #[test]
    fn recent_runs_are_newest_first_and_labeled() {
        let history = vec![
            json!({"sequence": [1, 2, 3], "generations": 10, "solved": true, "engine": "gp"}),
            json!({"puzzle": {"name": "Halving"}, "generations": 5, "time_s": 0.1, "solved": false}),
        ];
        let rows = recent_runs(&history, 5);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["label"], json!("Halving"));
        assert_eq!(rows[0]["solved"], json!(false));
        assert_eq!(rows[0]["engine"], Value::Null);
        assert_eq!(rows[1]["label"], json!([1, 2, 3]));
        assert_eq!(rows[1]["engine"], json!("gp"));
        assert_eq!(recent_runs(&history, 1).len(), 1);
    }

    #[test]
    fn library_entries_replace_by_name_and_keep_the_cap() {
        let mut items = Vec::new();
        items = library_upsert(items, "fib", &[1.0, 1.0, 2.0], 1, "t1");
        items = library_upsert(items, "squares", &[1.0, 4.0, 9.0], 2, "t2");
        assert_eq!(items.len(), 2);
        // the same name replaces the old entry instead of duplicating it
        items = library_upsert(items, "fib", &[2.0, 3.0, 5.0], 3, "t3");
        assert_eq!(items.len(), 2);
        let fib = items.iter().find(|e| e["name"] == "fib").expect("fib is saved");
        assert_eq!(fib["id"], 3);
        assert_eq!(fib["terms"], json!([2.0, 3.0, 5.0]));
        // over the cap the oldest entries go
        for i in 0..limits::LIBRARY_CAP {
            let id = i64::try_from(i).expect("the cap fits in i64");
            items = library_upsert(items, &format!("s{i}"), &[i as f64], 10 + id, "t");
        }
        assert_eq!(items.len(), limits::LIBRARY_CAP);
        assert!(items.iter().all(|e| e["name"] != "squares"));
    }

    #[test]
    fn library_remove_reports_unknown_ids() {
        let items = vec![json!({"id": 1, "name": "a"}), json!({"id": 2, "name": "b"})];
        let rest = library_remove(&items, 1).expect("id 1 exists");
        assert_eq!(rest.len(), 1);
        assert_eq!(rest[0]["name"], "b");
        assert!(library_remove(&items, 99).is_none());
    }
}
