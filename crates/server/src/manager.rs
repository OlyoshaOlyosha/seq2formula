//! Run manager: one active search, paced by the runtime, events to all
//! sockets. Rust port of `RunManager` from `app.py`.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use engine::gp::py_round;
use engine::grammar::{BINARY_OPS, CMP_OPS};
use engine::neuro::DEFAULT_CONSTS as DEFAULT_NEURO_CONSTS;
use engine::{
    BinOpKind, CurveConfig, CurveGP, FnTarget, GPConfig, NeuroConfig, NeuroEngine, Node, Portfolio,
    StdRng, UnaryFn, evaluate_at, parse_formula, special_value,
};
use serde_json::{Value, json};
use tokio::sync::broadcast;

use crate::config::Settings;
use crate::storage::{Store, limits};

/// Mode of the active run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Number-sequence search.
    Sequence,
    /// Curve drawing search.
    Curve,
    /// Reinforcement-learning search.
    Neuro,
}

impl Mode {
    /// Wire name used in JSON (`sequence` / `curve` / `neuro`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sequence => "sequence",
            Self::Curve => "curve",
            Self::Neuro => "neuro",
        }
    }
}

/// Run lifecycle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// Nothing runs.
    Idle,
    /// Generations flow.
    Running,
    /// Waiting for resume/step.
    Paused,
    /// The run is over (stopped, solved or out of budget).
    Finished,
}

impl Status {
    /// Wire name used in JSON.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Running => "running",
            Self::Paused => "paused",
            Self::Finished => "finished",
        }
    }
}

/// One of the three engines, unified behind the manager.
// A single run lives at a time, so the size spread between variants is
// irrelevant; boxing would only add noise.
#[allow(clippy::large_enum_variant)]
pub enum AnyEngine {
    /// Sequence engine (a portfolio of one or more populations).
    Gp(Portfolio<StdRng>),
    /// Curve engine.
    Curve(CurveGP<StdRng>),
    /// Neuro engine.
    Neuro(NeuroEngine<StdRng>),
}

impl AnyEngine {
    /// Apply changed chips to the running search. Only the sequence engine
    /// can re-target: the curve and neuro grammars are baked into their
    /// vocabularies and seeds at construction.
    pub fn set_grammar(&mut self, grammar: &GrammarSet) {
        if let Self::Gp(portfolio) = self {
            portfolio.set_grammar(
                grammar.ops.as_deref(),
                grammar.funcs.as_deref(),
                grammar.consts.as_deref(),
                grammar.recurrence,
                grammar.expr_base,
                grammar.binet,
                grammar.sum,
            );
        }
    }
    /// Advance one generation: the WebSocket payload and whether it solved.
    pub fn step(&mut self) -> (Value, bool) {
        match self {
            Self::Gp(e) => {
                let r = e.step();
                let mut payload = r.payload();
                // Genealogy rides along with the generation, outside the
                // engine payload so the parity fixtures stay untouched.
                if let Some(obj) = payload.as_object_mut() {
                    obj.insert("lineage".to_string(), r.lineage.clone());
                    // Portfolio stats ride outside the engine payload too:
                    // k=1 emits nothing, so the parity fixtures stay identical.
                    if let Some(portfolio) = e.portfolio_payload() {
                        obj.insert("portfolio".to_string(), portfolio);
                    }
                }
                (payload, r.solved_now)
            }
            Self::Curve(e) => {
                let r = e.step();
                (r.payload(), r.solved_now)
            }
            Self::Neuro(e) => {
                let r = e.step();
                (r.payload(), r.solved_now)
            }
        }
    }

    /// Whether the engine stopped on its own (solved or budget spent).
    #[must_use]
    pub fn done(&self) -> bool {
        match self {
            Self::Gp(e) => e.done(),
            Self::Curve(e) => e.done(),
            Self::Neuro(e) => e.done(),
        }
    }

    /// Generations done so far.
    #[must_use]
    pub fn generation(&self) -> u64 {
        match self {
            Self::Gp(e) => e.generation,
            Self::Curve(e) => e.generation,
            Self::Neuro(e) => e.generation,
        }
    }

    /// Whether a solution was found.
    #[must_use]
    pub fn solved(&self) -> bool {
        match self {
            Self::Gp(e) => e.solved,
            Self::Curve(e) => e.solved,
            Self::Neuro(e) => e.solved,
        }
    }

    /// Genealogy of the best formula as a JSON tree (GP only, for now).
    #[must_use]
    pub fn best_lineage(&self) -> Value {
        match self {
            Self::Gp(e) => e.best_lineage.as_ref().map_or(Value::Null, |l| l.to_json()),
            Self::Curve(_) | Self::Neuro(_) => Value::Null,
        }
    }

    #[must_use]
    pub fn solved_gen(&self) -> Option<u64> {
        match self {
            Self::Gp(e) => e.solved_gen,
            Self::Curve(e) => e.solved_gen,
            Self::Neuro(e) => e.solved_gen,
        }
    }

    /// Seed of the run.
    #[must_use]
    pub fn seed(&self) -> u64 {
        match self {
            Self::Gp(e) => e.cfg.seed.unwrap_or(0),
            Self::Curve(e) => e.cfg.seed.unwrap_or(0),
            Self::Neuro(e) => e.cfg.seed,
        }
    }

    /// Population size.
    #[must_use]
    pub fn population(&self) -> usize {
        match self {
            Self::Gp(e) => e.cfg.population,
            Self::Curve(e) => e.cfg.population,
            Self::Neuro(e) => e.cfg.population,
        }
    }
}

/// Control actions the dashboard sends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Stop generating until resumed.
    Pause,
    /// Continue after a pause.
    Resume,
    /// Run exactly one generation.
    Step,
    /// End the run.
    Stop,
    /// Keep exploring after a solved run finished.
    Continue,
    /// Apply a changed operator set to the running search right away.
    Grammar,
}

impl Action {
    /// Parse the wire value.
    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "pause" => Some(Self::Pause),
            "resume" => Some(Self::Resume),
            "step" => Some(Self::Step),
            "stop" => Some(Self::Stop),
            "continue" => Some(Self::Continue),
            "grammar" => Some(Self::Grammar),
            _ => None,
        }
    }
}

/// One autopilot queue item.
#[derive(Debug, Clone, Default)]
pub struct AutopilotItem {
    /// Library puzzle to run.
    pub puzzle_id: Option<String>,
    /// Or an explicit sequence.
    pub terms: Option<Vec<f64>>,
    /// Optional reference formula.
    pub reference: Option<String>,
}

/// A run request, already validated by the route layer.
#[derive(Debug, Clone)]
pub struct RunRequest {
    /// Which engine.
    pub mode: Mode,
    /// Sequence terms (sequence/neuro).
    pub terms: Option<Vec<f64>>,
    /// Single-stroke point cloud (curve).
    pub points: Option<Vec<(f64, f64)>>,
    /// Multi-stroke drawing (curve).
    pub strokes: Option<Vec<Vec<(f64, f64)>>>,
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
    pub speed: f64,
    /// Flat feature-token list; empty = all.
    pub ops: Option<Vec<String>>,
    /// User-provided reference formula.
    pub reference: Option<String>,
    /// Continue from the best saved result for the same sequence.
    pub resume: bool,
    /// Fixed seed; `None` = fresh random.
    pub seed: Option<u64>,
    /// Number of populations in the portfolio (sequence mode); `None` = the
    /// stored setting.
    pub portfolio: Option<usize>,
    /// Functional mode: a target formula to fit instead of a sequence.
    pub target: Option<String>,
}

impl Default for RunRequest {
    fn default() -> Self {
        Self {
            mode: Mode::Sequence,
            terms: None,
            points: None,
            strokes: None,
            preset: None,
            puzzle_id: None,
            population: None,
            parsimony: None,
            max_generations: None,
            speed: limits::DEFAULT_GPS,
            ops: None,
            reference: None,
            seed: None,
            portfolio: None,
            target: None,
            resume: false,
        }
    }
}

/// Error answered by the routes.
#[derive(Debug, Clone)]
pub struct ApiError {
    /// HTTP status code.
    pub status: u16,
    /// Human-readable message.
    pub message: String,
}

impl ApiError {
    /// A bad request (422).
    #[must_use]
    pub fn unprocessable(message: impl Into<String>) -> Self {
        Self { status: 422, message: message.into() }
    }

    /// A conflict with the current run state (409).
    #[must_use]
    pub fn conflict(message: impl Into<String>) -> Self {
        Self { status: 409, message: message.into() }
    }

    /// A missing resource (404).
    #[must_use]
    pub fn not_found(message: impl Into<String>) -> Self {
        Self { status: 404, message: message.into() }
    }

    /// A failure on the server side (500).
    #[must_use]
    pub fn internal(message: impl Into<String>) -> Self {
        Self { status: 500, message: message.into() }
    }
}

/// Mutable state of the single active run.
// A state record, not a builder: its bools are independent flags.
#[allow(clippy::struct_excessive_bools)]
pub struct RunState {
    /// The engine, when a run exists.
    pub engine: Option<AnyEngine>,
    /// Lifecycle state.
    pub status: Status,
    /// Period between generations.
    pub delay: f64,
    /// Run one generation while paused.
    pub step_once: bool,
    /// Start time of the run.
    pub started_at: Instant,
    /// Wall time until the solution was found.
    pub solved_wall_time: Option<f64>,
    /// Library puzzle of the run.
    pub puzzle: Option<Value>,
    /// Mode of the run.
    pub mode: Mode,
    /// Sequence terms.
    pub terms: Vec<f64>,
    /// Curve point cloud.
    pub points: Option<Vec<Vec<f64>>>,
    /// Curve strokes.
    pub strokes: Option<Vec<Vec<Vec<f64>>>>,
    /// Shape preset.
    pub curve_preset: Option<String>,
    /// Last generation payload.
    pub last_gen: Option<Value>,
    /// Why the run ended.
    pub finish_reason: Option<String>,
    /// Tuning summary stored with the run.
    pub config_summary: Value,
    /// Do not stop at the first solution.
    pub continue_mode: bool,
    /// Reference formula given by the user.
    pub custom_reference: Option<String>,
    /// Autopilot active.
    pub is_autopilot: bool,
    /// Autopilot queue.
    pub autopilot_queue: Vec<AutopilotItem>,
    /// Generations per autopilot item.
    pub autopilot_gens: u64,
    /// Operator set of the autopilot runs.
    pub autopilot_ops: Option<Vec<String>>,
    /// Best fitness per generation, decimated to at most `PROGRESS_CAP` points.
    pub progress: Vec<(u64, f64)>,
    /// Functional mode target (text and the operators it disabled).
    pub target: Option<Value>,
    /// The run's outcome was already written by `finalize`.
    pub finalized: bool,
    /// Size bounds saved while a run is in flight, applied after the next
    /// step returns the engine.
    pub pending_bounds: Option<(usize, usize)>,
    /// Grammar saved while a run is in flight (chips toggled mid-step),
    /// applied after the next step returns the engine.
    pub pending_grammar: Option<GrammarSet>,
}

impl RunState {
    fn new() -> Self {
        Self {
            engine: None,
            status: Status::Idle,
            delay: 1.0 / limits::DEFAULT_GPS,
            step_once: false,
            started_at: Instant::now(),
            solved_wall_time: None,
            puzzle: None,
            mode: Mode::Sequence,
            terms: Vec::new(),
            points: None,
            strokes: None,
            curve_preset: None,
            last_gen: None,
            finish_reason: None,
            config_summary: json!({}),
            continue_mode: false,
            custom_reference: None,
            is_autopilot: false,
            autopilot_queue: Vec::new(),
            autopilot_gens: 0,
            autopilot_ops: None,
            progress: Vec::new(),
            target: None,
            finalized: false,
            pending_bounds: None,
            pending_grammar: None,
        }
    }
}

/// Points kept per run for the progress timeline.
const PROGRESS_CAP: usize = 100;

/// Append `(generation, best-so-far)`; past the cap, halve the series first
/// so early generations stay visible with exact x values.
fn push_progress(points: &mut Vec<(u64, f64)>, generation: u64, fitness: f64) {
    let best = points.last().map_or(fitness, |&(_, b)| b.max(fitness));
    if points.len() >= PROGRESS_CAP {
        let kept: Vec<(u64, f64)> = points.iter().step_by(2).copied().collect();
        *points = kept;
    }
    points.push((generation, best));
}

/// One active search plus everything around it.
pub struct RunManager {
    /// Run state, shared with the paced task.
    pub state: Arc<Mutex<RunState>>,
    /// Events to every connected dashboard.
    pub events: broadcast::Sender<String>,
    /// The paced loop is alive.
    pub loop_alive: AtomicBool,
    /// Generation counter used to cancel stale loop iterations.
    pub run_id: AtomicU64,
    /// Where settings and history live.
    pub store: Store,
    /// Root of the project (static files, puzzle library).
    pub root: std::path::PathBuf,
}

/// Handle shared by every route and task.
pub type SharedManager = Arc<RunManager>;

impl RunManager {
    /// A manager with no active run.
    #[must_use]
    pub fn new(store: Store, root: std::path::PathBuf) -> SharedManager {
        let (events, _) = broadcast::channel(1024);
        Arc::new(Self {
            state: Arc::new(Mutex::new(RunState::new())),
            events,
            loop_alive: AtomicBool::new(false),
            run_id: AtomicU64::new(0),
            store,
            root,
        })
    }

    /// Lock the run state.
    ///
    /// # Panics
    /// Only when another thread panicked while holding the lock.
    pub fn lock(&self) -> std::sync::MutexGuard<'_, RunState> {
        self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Broadcast one JSON payload to every connected page.
    pub fn broadcast(&self, payload: &Value) {
        let text = serde_json::to_string(payload).unwrap_or_default();
        let _ = self.events.send(text);
    }

    /// Persisted settings, merged over the defaults.
    #[must_use]
    pub fn settings(&self) -> Settings {
        let stored = self.store.load("settings.json", json!({}));
        let mut base = serde_json::to_value(Settings::default()).unwrap_or(json!({}));
        if let (Value::Object(base), Value::Object(stored)) = (&mut base, stored) {
            for (k, v) in stored {
                if base.contains_key(&k) {
                    base.insert(k, v);
                }
            }
        }
        serde_json::from_value(base).unwrap_or_default()
    }

    /// The library puzzle list.
    #[must_use]
    pub fn puzzles(&self) -> Vec<Value> {
        let data = crate::storage::read_json(&self.root.join("sequences.json"))
            .unwrap_or(json!({"puzzles": []}));
        data.get("puzzles").and_then(Value::as_array).cloned().unwrap_or_default()
    }

    /// Snapshot broadcast on status changes (`type: "status"`).
    #[must_use]
    pub fn snapshot(&self) -> Value {
        let s = self.lock();
        // Idle: report the configured startup speed, not a hardcoded one.
        let delay =
            if matches!(s.status, Status::Idle) { 1.0 / self.settings().speed } else { s.delay };
        let engine = s.engine.as_ref();
        json!({
            "type": "status",
            "status": s.status.as_str(),
            "mode": s.mode.as_str(),
            "seed": engine.map(AnyEngine::seed),
            "sequence": s.terms,
            "points": s.points,
            "strokes": s.strokes,
            "puzzle": s.puzzle.as_ref().map(|p| json!({
                "id": p.get("id"), "tier": p.get("tier"), "name": p.get("name"),
            })),
            "generation": engine.map_or(0, AnyEngine::generation),
            "population": engine.map_or(0, AnyEngine::population),
            "delay": delay,
            "best": s.last_gen.as_ref().and_then(|g| g.get("best").cloned()),
            "solved": engine.is_some_and(AnyEngine::solved),
            "finish_reason": s.finish_reason,
            "last_gen": s.last_gen,
            "is_autopilot": s.is_autopilot,
            // Additive: the portfolio stats of the last generation (null for k=1).
            "portfolio": s.last_gen.as_ref().and_then(|g| g.get("portfolio").cloned()),
            // Additive: the functional-mode target (null for sequence runs).
            "target": s.target,
        })
    }
}

/// Enabled grammar features split out of the flat token list.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)] // one bool per opt-in grammar chip
pub struct GrammarSet {
    /// `None` = the full set.
    pub ops: Option<Vec<BinOpKind>>,
    pub funcs: Option<Vec<UnaryFn>>,
    pub consts: Option<Vec<String>>,
    /// The `prev` terminal (grammar v3 recurrence), off unless requested.
    pub recurrence: bool,
    /// A compound constant side on `^` (`(expr)^k`), off unless requested.
    pub expr_base: bool,
    /// Binet-style conjugate pairs of powers, off unless requested.
    pub binet: bool,
    /// Extra parsimony for long decimal constants, off unless requested.
    pub round_consts: bool,
    /// Sums over k = 1..n, off unless requested.
    pub sum: bool,
}

/// Split the flat feature-token list into (ops, funcs, consts); `None`
/// members mean "the full set".
///
/// # Errors
/// Unknown tokens, or nothing enabled.
pub fn validate_grammar(ops: Option<&[String]>) -> Result<GrammarSet, ApiError> {
    let Some(tokens) = ops else {
        return Ok(GrammarSet {
            ops: None,
            funcs: None,
            consts: None,
            recurrence: false,
            expr_base: false,
            binet: false,
            round_consts: false,
            sum: false,
        });
    };
    if tokens.is_empty() {
        return Err(ApiError::unprocessable("at least one feature must be enabled"));
    }
    let op_names: Vec<&'static str> = BINARY_OPS.iter().map(|o| o.as_str()).collect();
    let cmp_names: Vec<&'static str> = CMP_OPS.iter().map(|o| o.as_str()).collect();
    let func_names: Vec<&'static str> = UnaryFn::ALL.iter().map(|f| f.as_str()).collect();
    let bad: Vec<&String> = tokens
        .iter()
        .filter(|t| {
            !op_names.contains(&t.as_str())
                && !cmp_names.contains(&t.as_str())
                && !func_names.contains(&t.as_str())
                && !["pi", "e", "if", "prev", "^ek", "^cp", "round", "sum"].contains(&t.as_str())
        })
        .collect();
    if !bad.is_empty() {
        return Err(ApiError::unprocessable(format!("unknown grammar tokens: {bad:?}")));
    }
    // dedupe, keep order
    let mut ordered: Vec<String> = Vec::new();
    for t in tokens {
        if !ordered.contains(t) {
            ordered.push(t.clone());
        }
    }
    let mut bin_ops: Vec<BinOpKind> = ordered
        .iter()
        .filter_map(|t| BINARY_OPS.iter().copied().find(|o| o.as_str() == t))
        .collect();
    if ordered.iter().any(|t| t == "if") {
        bin_ops.extend(CMP_OPS);
    }
    if bin_ops.is_empty() {
        return Err(ApiError::unprocessable("at least one operator must be enabled"));
    }
    let funcs: Vec<UnaryFn> = ordered
        .iter()
        .filter_map(|t| UnaryFn::ALL.iter().copied().find(|f| f.as_str() == t))
        .collect();
    let consts: Vec<String> =
        ordered.iter().filter(|t| ["pi", "e"].contains(&t.as_str())).cloned().collect();
    let recurrence = ordered.iter().any(|t| t == "prev");
    let expr_base = ordered.iter().any(|t| t == "^ek");
    let binet = ordered.iter().any(|t| t == "^cp");
    let round_consts = ordered.iter().any(|t| t == "round");
    let sum = ordered.iter().any(|t| t == "sum");
    Ok(GrammarSet {
        ops: Some(bin_ops),
        funcs: Some(funcs),
        consts: Some(consts),
        recurrence,
        expr_base,
        binet,
        round_consts,
        sum,
    })
}

/// Resolve the target sequence of a request.
///
/// # Errors
/// Unknown puzzle, missing/invalid terms.
pub fn resolve_terms(
    puzzles: &[Value],
    puzzle_id: Option<&str>,
    terms: Option<&[f64]>,
) -> Result<(Vec<f64>, Option<Value>), ApiError> {
    if let Some(id) = puzzle_id {
        for puzzle in puzzles {
            if puzzle.get("id").and_then(Value::as_str) == Some(id) {
                let terms = puzzle
                    .get("terms")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_f64).collect())
                    .unwrap_or_default();
                return Ok((terms, Some(puzzle.clone())));
            }
        }
        return Err(ApiError::not_found(format!("unknown puzzle: {id}")));
    }
    let Some(terms) = terms else {
        return Err(ApiError::unprocessable("provide terms or puzzle_id"));
    };
    validate_terms(terms)?;
    Ok((terms.to_vec(), None))
}

/// Validate an explicit sequence: length and value bounds.
///
/// # Errors
/// Too short/long, non-finite or huge terms.
pub fn validate_terms(terms: &[f64]) -> Result<(), ApiError> {
    if !(limits::MIN_TERMS..=limits::MAX_TERMS).contains(&terms.len()) {
        return Err(ApiError::unprocessable(format!(
            "sequence length must be {}..{}",
            limits::MIN_TERMS,
            limits::MAX_TERMS
        )));
    }
    for t in terms {
        if !t.is_finite() || t.abs() > limits::TERM_ABS_LIMIT {
            return Err(ApiError::unprocessable("terms must be finite numbers within 1e9"));
        }
    }
    Ok(())
}

/// Validate a single-stroke cloud: unit square, bounded count.
///
/// # Errors
/// Empty, too many, or a point outside the unit square.
pub fn validate_points(points: Option<&[(f64, f64)]>) -> Result<Vec<(f64, f64)>, ApiError> {
    let Some(points) = points else {
        return Err(ApiError::unprocessable("curve mode requires points"));
    };
    if !(limits::MIN_POINTS..=limits::MAX_POINTS).contains(&points.len()) {
        return Err(ApiError::unprocessable(format!(
            "curve needs {}..{} points",
            limits::MIN_POINTS,
            limits::MAX_POINTS
        )));
    }
    for &(x, y) in points {
        if !(x.is_finite() && y.is_finite() && (0.0..=1.0).contains(&x) && (0.0..=1.0).contains(&y))
        {
            return Err(ApiError::unprocessable(
                "points must be finite and lie in the unit square",
            ));
        }
    }
    Ok(points.to_vec())
}

/// Validate a multi-stroke drawing.
///
/// # Errors
/// Empty, too many strokes/points, or a point outside the unit square.
pub fn validate_strokes(
    strokes: Option<&[Vec<(f64, f64)>]>,
) -> Result<Vec<Vec<(f64, f64)>>, ApiError> {
    let Some(strokes) = strokes else {
        return Err(ApiError::unprocessable("curve mode requires strokes"));
    };
    if strokes.is_empty() || strokes.len() > engine::curve::MAX_STROKES {
        return Err(ApiError::unprocessable(format!(
            "a drawing supports 1..{} strokes",
            engine::curve::MAX_STROKES
        )));
    }
    let mut total = 0;
    for stroke in strokes {
        if stroke.is_empty() || stroke.len() > limits::MAX_POINTS {
            return Err(ApiError::unprocessable(format!(
                "each stroke needs 1..{} points",
                limits::MAX_POINTS
            )));
        }
        for &(x, y) in stroke {
            if !(x.is_finite()
                && y.is_finite()
                && (0.0..=1.0).contains(&x)
                && (0.0..=1.0).contains(&y))
            {
                return Err(ApiError::unprocessable(
                    "points must be finite and lie in the unit square",
                ));
            }
        }
        total += stroke.len();
    }
    if total > limits::MAX_POINTS {
        return Err(ApiError::unprocessable(format!(
            "total target points are capped at {}",
            limits::MAX_POINTS
        )));
    }
    Ok(strokes.to_vec())
}

/// Special constant values of the enabled tokens.
fn special_consts(tokens: &[String]) -> Vec<f64> {
    tokens.iter().filter_map(|t| special_value(t)).collect()
}

/// Build the engine of a request and store the run state.
///
/// Functional mode: parse the target, sample it on n in [-3, 3], and cut
/// the target's own operators and functions out of the search grammar.
/// Returns the sampled target and the JSON the dashboard shows.
fn resolve_target(
    text: &str,
    ops: &mut Option<Vec<BinOpKind>>,
    funcs: &mut Option<Vec<UnaryFn>>,
) -> Result<(FnTarget, Value), ApiError> {
    let node = parse_formula(text)
        .map_err(|e| ApiError::unprocessable(format!("the target formula did not parse: {e}")))?;
    let xs: Vec<f64> = (0..=24).map(|i| -3.0 + f64::from(i) * 0.25).collect();
    let mut ys = Vec::with_capacity(xs.len());
    for x in &xs {
        let y = evaluate_at(&node, *x).ok_or_else(|| {
            ApiError::unprocessable(format!("the target is undefined at n = {x}"))
        })?;
        ys.push(y);
    }
    let mut used_ops = Vec::new();
    let mut used_funcs = Vec::new();
    collect_features(&node, &mut used_ops, &mut used_funcs);
    let kept_ops: Vec<BinOpKind> = ops
        .clone()
        .unwrap_or_else(|| BINARY_OPS.to_vec())
        .into_iter()
        .filter(|o| !used_ops.contains(o))
        .collect();
    if kept_ops.is_empty() {
        return Err(ApiError::unprocessable(
            "the target uses every enabled operator; enable another one",
        ));
    }
    *ops = Some(kept_ops);
    let kept_funcs: Vec<UnaryFn> = funcs
        .clone()
        .unwrap_or_else(|| UnaryFn::ALL.to_vec())
        .into_iter()
        .filter(|f| !used_funcs.contains(f))
        .collect();
    *funcs = Some(kept_funcs);
    let disabled: Vec<String> = used_ops
        .iter()
        .map(|o| o.as_str().to_string())
        .chain(used_funcs.iter().map(|f| f.as_str().to_string()))
        .collect();
    Ok((FnTarget { xs, ys }, json!({ "text": text, "disabled": disabled })))
}

/// Operators and functions a target formula uses.
fn collect_features(node: &Node, ops: &mut Vec<BinOpKind>, funcs: &mut Vec<UnaryFn>) {
    match node {
        Node::BinOp(op, left, right) => {
            if !ops.contains(op) {
                ops.push(*op);
            }
            collect_features(left, ops, funcs);
            collect_features(right, ops, funcs);
        }
        Node::UnOp(f, child) => {
            if !funcs.contains(f) {
                funcs.push(*f);
            }
            collect_features(child, ops, funcs);
        }
        Node::If(cond, then, otherwise) => {
            collect_features(cond, ops, funcs);
            collect_features(then, ops, funcs);
            collect_features(otherwise, ops, funcs);
        }
        Node::Neg(child) | Node::Sum(child) => collect_features(child, ops, funcs),
        Node::Const(_) | Node::Var | Node::Prev => {}
    }
}

/// # Errors
/// Validation failures of the request.
/// The best saved history formula for `terms`, parsed from its AST:
/// solved first, then the smallest formula, then the newest.
fn saved_best_node(history: &Value, terms: &[f64]) -> Option<Node> {
    history
        .as_array()?
        .iter()
        .filter(|h| {
            h["sequence"].as_array().is_some_and(|s| {
                s.len() == terms.len() && s.iter().zip(terms).all(|(v, t)| v.as_f64() == Some(*t))
            })
        })
        .filter_map(|h| {
            let node = Node::from_json(h.get("formula_ast")?).ok()?;
            let rank = (
                h["solved"].as_bool().unwrap_or(false),
                std::cmp::Reverse(h["size"].as_u64().unwrap_or(u64::MAX)),
                h["ts"].as_str().unwrap_or("").to_string(),
            );
            Some((rank, node))
        })
        .max_by(|a, b| a.0.cmp(&b.0))
        .map(|(_, node)| node)
}

pub fn start(manager: &SharedManager, request: &RunRequest) -> Result<Value, ApiError> {
    stop(manager, "replaced", false);
    let mut grammar = validate_grammar(request.ops.as_deref())?;
    // Functional mode: the target's own operators leave the grammar, or the
    // search would simply copy the target back.
    let mut functional = None;
    let mut target = None;
    if let Some(text) = request.target.as_deref().map(str::trim).filter(|t| !t.is_empty()) {
        let (sampled, info) = resolve_target(text, &mut grammar.ops, &mut grammar.funcs)?;
        functional = Some(sampled);
        target = Some(info);
    }
    // One plain number searches for a constant formula: the functional path
    // with a constant target over a few n, while the display keeps the
    // single value.
    let mut number = None;
    if functional.is_none() && request.puzzle_id.is_none() {
        if let Some([value]) = request.terms.as_deref() {
            if !value.is_finite() || value.abs() > limits::TERM_ABS_LIMIT {
                return Err(ApiError::unprocessable("terms must be finite numbers within 1e9"));
            }
            let xs: Vec<f64> = (1..=5).map(f64::from).collect();
            functional = Some(FnTarget { ys: vec![*value; xs.len()], xs });
            target = Some(json!({"text": value.to_string(), "disabled": []}));
            number = Some(vec![*value]);
        }
    }
    let (ops, funcs, consts) = (&grammar.ops, &grammar.funcs, &grammar.consts);
    let settings = manager.settings();
    let seed = request.seed.unwrap_or_else(|| {
        use std::hash::{BuildHasher, Hasher, RandomState};
        let mut h = RandomState::new().build_hasher();
        h.write_u128(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos()),
        );
        h.finish() % (1 << 31)
    });
    let population = request.population.unwrap_or(settings.population);
    let max_generations = request.max_generations.unwrap_or(settings.max_generations);
    let portfolio = request.portfolio.unwrap_or(settings.portfolio).clamp(1, 16);

    let mut puzzle = None;
    let mut terms = Vec::new();
    let mut points = None;
    let mut strokes = None;
    let parsimony;
    let mut summary = json!({
        "seed": seed, "population": population, "mode": request.mode.as_str(),
        "portfolio": portfolio,
    });

    let engine = match request.mode {
        Mode::Curve => {
            parsimony = request.parsimony.unwrap_or(0.001);
            let parsed = if let Some(st) = request.strokes.as_deref() {
                validate_strokes(Some(st))?
            } else {
                vec![validate_points(request.points.as_deref())?]
            };
            let flat: Vec<Vec<f64>> = parsed.iter().flatten().map(|&(x, y)| vec![x, y]).collect();
            let cfg = CurveConfig {
                seed: Some(seed),
                population,
                max_generations,
                parsimony,
                max_depth: 5,
                tournament: settings.tournament,
                p_crossover: settings.p_crossover,
                p_mutate: settings.p_mutate,
                elitism: settings.elitism,
                allowed_ops: ops.clone(),
                allowed_funcs: funcs.clone(),
                allowed_consts: consts.clone(),
                tri_seed: true,
                fit_seed: true,
                sin_seed: true,
                spiral_seed: true,
                star_seed: true,
                ..CurveConfig::default()
            };
            let curves: Vec<Vec<(f64, f64)>> = parsed.clone();
            let eng = CurveGP::new(&curves, cfg).map_err(ApiError::unprocessable)?;
            points = Some(flat);
            strokes =
                Some(parsed.iter().map(|s| s.iter().map(|&(x, y)| vec![x, y]).collect()).collect());
            AnyEngine::Curve(eng)
        }
        Mode::Sequence => {
            parsimony = request.parsimony.unwrap_or(settings.parsimony);
            let (t, p) = if let Some(n) = &number {
                (n.clone(), None)
            } else if let Some(sampled) = &functional {
                (sampled.ys.clone(), None)
            } else {
                resolve_terms(
                    &manager.puzzles(),
                    request.puzzle_id.as_deref(),
                    request.terms.as_deref(),
                )?
            };
            terms = t;
            puzzle = p;
            let cfg = GPConfig {
                seed: Some(seed),
                population,
                max_generations,
                parsimony,
                max_depth: settings.max_depth,
                tournament: settings.tournament,
                p_crossover: settings.p_crossover,
                p_mutate: settings.p_mutate,
                elitism: settings.elitism,
                allowed_ops: ops.clone(),
                allowed_funcs: funcs.clone(),
                allowed_consts: consts.clone(),
                recurrence: grammar.recurrence,
                expr_base: grammar.expr_base,
                binet: grammar.binet,
                round_consts: grammar.round_consts,
                sum: grammar.sum,
                functional: functional.clone(),
                adaptive_rates: true,
                min_size: settings.min_size,
                max_size: settings.max_size,
                shrink_generations: settings.shrink_generations,
                shrink_parsimony: settings.shrink_parsimony,
                ..GPConfig::default()
            };
            let mut port = Portfolio::new(&terms, &cfg, portfolio);
            if request.resume {
                let history = manager.store.load("history.json", Value::Array(Vec::new()));
                if let Some(node) = saved_best_node(&history, &terms) {
                    for eng in &mut port.engines {
                        eng.inject(node.clone());
                    }
                    summary["resumed"] = json!(true);
                }
            }
            AnyEngine::Gp(port)
        }
        Mode::Neuro => {
            parsimony = request.parsimony.unwrap_or(0.001);
            let (t, p) = resolve_terms(
                &manager.puzzles(),
                request.puzzle_id.as_deref(),
                request.terms.as_deref(),
            )?;
            terms = t;
            puzzle = p;
            let mut all_ops: Vec<BinOpKind> =
                BINARY_OPS.iter().filter(|o| **o != BinOpKind::Pow).copied().collect();
            all_ops.push(BinOpKind::Pow);
            let cfg = NeuroConfig {
                seed,
                population,
                max_generations,
                parsimony,
                allowed_ops: ops.clone().unwrap_or(all_ops),
                allowed_funcs: funcs.clone().unwrap_or_else(|| UnaryFn::ALL.to_vec()),
                allowed_consts: {
                    let mut c = DEFAULT_NEURO_CONSTS.to_vec();
                    c.extend(special_consts(
                        &consts.clone().unwrap_or_else(|| vec!["pi".into(), "e".into()]),
                    ));
                    c
                },
                expr_base: grammar.expr_base,
                ..NeuroConfig::default()
            };
            AnyEngine::Neuro(NeuroEngine::new(&terms, cfg))
        }
    };
    summary["parsimony"] = json!(parsimony);
    if request.mode != Mode::Neuro {
        summary["p_mutate"] = json!(settings.p_mutate);
        summary["p_crossover"] = json!(settings.p_crossover);
        summary["tournament"] = json!(settings.tournament);
        summary["elitism"] = json!(settings.elitism);
    }
    summary["speed"] = json!(request.speed);

    let mut s = manager.lock();
    s.engine = Some(engine);
    // Cancels the restore of a generation still running on a blocking
    // thread for the previous run (see `loop_step`).
    manager.run_id.fetch_add(1, Ordering::SeqCst);
    s.mode = request.mode;
    s.status = Status::Running;
    s.delay = 1.0 / request.speed;
    s.step_once = false;
    s.continue_mode = s.is_autopilot;
    s.started_at = Instant::now();
    s.solved_wall_time = None;
    s.puzzle = puzzle;
    s.terms = terms;
    s.points = points;
    s.strokes = strokes;
    s.curve_preset.clone_from(&request.preset);
    s.last_gen = None;
    s.finish_reason = None;
    s.progress.clear();
    s.finalized = false;
    s.custom_reference.clone_from(&request.reference);
    s.target = target;
    s.config_summary = summary;
    drop(s);
    ensure_loop(manager);
    Ok(manager.snapshot())
}

/// Start the paced loop when none is alive.
pub fn ensure_loop(manager: &SharedManager) {
    if manager.loop_alive.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst).is_ok()
    {
        tokio::spawn(paced_loop(manager.clone()));
    }
}

/// Record a finished generation and put its engine back.
///
/// Returns `None` when a newer run was started while the generation ran:
/// the old engine is then dropped instead of overwriting the new one.
fn record_step(
    manager: &SharedManager,
    run_id: u64,
    eng: AnyEngine,
    mut payload: Value,
    solved_now: bool,
) -> Option<(Value, (bool, bool, bool, u64))> {
    let mut s = manager.lock();
    if manager.run_id.load(Ordering::SeqCst) != run_id {
        return None;
    }
    if matches!(eng, AnyEngine::Neuro(_)) {
        if let Value::Object(ref mut m) = payload {
            m.insert("mode".into(), json!("neuro"));
        }
    }
    s.last_gen = Some(payload.clone());
    if let (Some(g), Some(f)) = (
        payload.get("gen").and_then(Value::as_u64),
        payload.get("best").and_then(|b| b.get("fitness")).and_then(Value::as_f64),
    ) {
        push_progress(&mut s.progress, g, f);
    }
    if solved_now {
        s.solved_wall_time = Some(s.started_at.elapsed().as_secs_f64());
    }
    let done = eng.done();
    let out = (done, s.continue_mode, s.is_autopilot, s.autopilot_gens);
    s.engine = Some(eng);
    Some((payload, out))
}

/// Apply size bounds saved while a run was in flight: the step just put
/// the engine back, so this is the safe point.
fn apply_pending_bounds(manager: &SharedManager) {
    let mut s = manager.lock();
    let Some((min, max)) = s.pending_bounds.take() else {
        return;
    };
    if let Some(AnyEngine::Gp(port)) = s.engine.as_mut() {
        port.set_size_bounds(min, max);
    }
}

/// Apply a grammar saved while a run was in flight (chips toggled while a
/// step ran on the blocking thread).
fn apply_pending_grammar(manager: &SharedManager) {
    let mut s = manager.lock();
    let Some(grammar) = s.pending_grammar.take() else {
        return;
    };
    if let Some(eng) = s.engine.as_mut() {
        eng.set_grammar(&grammar);
    }
}

/// One paced step of the loop, split out so the loop stays readable.
async fn loop_step(manager: &SharedManager, next_gen: &mut Option<Instant>) -> bool {
    let (wants_step, delay, mut engine, run_id) = {
        let mut s = manager.lock();
        let wants = s.status == Status::Running || (s.step_once && s.status == Status::Paused);
        s.step_once = false;
        (wants, s.delay, s.engine.take(), manager.run_id.load(Ordering::SeqCst))
    };
    if !wants_step || engine.is_none() {
        *next_gen = None;
        if let Some(eng) = engine {
            manager.lock().engine = Some(eng);
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
        return true;
    }
    if let Some(target) = *next_gen {
        let now = Instant::now();
        if target > now {
            tokio::time::sleep(target - now).await;
        } else if now.duration_since(target).as_secs_f64() > delay * 3.0 {
            *next_gen = None; // resync after pause/continue
        }
    }
    *next_gen = Some(next_gen.map_or_else(
        || Instant::now() + Duration::from_secs_f64(delay),
        |t| t + Duration::from_secs_f64(delay),
    ));
    let Some(eng) = engine.take() else {
        return true;
    };
    // heavy work off the async threads
    let handle = tokio::task::spawn_blocking(move || {
        let mut eng = eng;
        let (payload, solved_now) = eng.step();
        (eng, payload, solved_now)
    });
    let Ok((eng, payload, solved_now)) = handle.await else {
        // The step panicked and the engine is gone with it. Report the
        // failure instead of leaving the dashboard "running" forever.
        {
            let mut s = manager.lock();
            s.status = Status::Finished;
            s.finish_reason = Some("crashed".to_string());
            s.finalized = true;
            s.engine = None;
        }
        manager.broadcast(&json!({
            "type": "finished",
            "reason": "crashed",
            "formula": null,
            "formula_text": null,
            "size": null,
            "generations": 0,
            "time_s": null,
            "hall_entry": null,
            "shortest_text": null,
            "is_autopilot": false,
        }));
        return false;
    };
    let Some((payload, (done, continue_mode, is_autopilot, autopilot_gens))) =
        record_step(manager, run_id, eng, payload, solved_now)
    else {
        // A new run was started while this generation ran on the blocking
        // thread: the old engine must not overwrite the new one. The new
        // run's loop is this loop, so keep it going.
        *next_gen = None;
        return true;
    };
    manager.broadcast(&payload);
    apply_pending_bounds(manager);
    apply_pending_grammar(manager);
    if manager.lock().status == Status::Finished {
        // stop() arrived while this generation ran on the blocking thread:
        // the engine is back now, so finalize the run properly.
        finalize(manager);
        return false;
    }
    if done && !continue_mode {
        finalize(manager);
        return false;
    }
    if continue_mode && is_autopilot {
        let generation = manager.lock().engine.as_ref().map_or(0, AnyEngine::generation);
        if generation >= autopilot_gens {
            finalize(manager);
            return false;
        }
    }
    true
}

/// The paced generation loop (absolute deadlines, like the Python server).
async fn paced_loop(manager: SharedManager) {
    let mut next_gen: Option<Instant> = None;
    loop {
        {
            let s = manager.lock();
            if s.engine.is_none() && s.status == Status::Idle {
                drop(s);
                manager.loop_alive.store(false, Ordering::SeqCst);
                return;
            }
        }
        if !loop_step(&manager, &mut next_gen).await {
            // finished or failed: decide from the state
            let idle = {
                let s = manager.lock();
                s.engine.is_none() || s.status == Status::Idle
            };
            if idle {
                manager.loop_alive.store(false, Ordering::SeqCst);
                return;
            }
            // finished runs stay in the manager but the loop returns;
            // a new start() restarts it via ensure_loop
            manager.loop_alive.store(false, Ordering::SeqCst);
            return;
        }
    }
}

/// Stop the run; `notify` finalizes it.
pub fn stop(manager: &SharedManager, reason: &str, notify: bool) {
    let mut finalize_now = false;
    {
        let mut s = manager.lock();
        if !matches!(s.status, Status::Idle | Status::Finished) {
            // Running or paused. The engine may be absent for a moment while
            // a generation runs on a blocking thread; the paced loop then
            // finalizes once the engine is back.
            s.status = Status::Finished;
            s.finish_reason = Some(reason.to_string());
            finalize_now = notify && s.engine.is_some();
        } else if s.status == Status::Finished {
            // Stopping a finished run discards it: the UI gets a fresh
            // state for the next task.
            s.status = Status::Idle;
            s.engine = None;
            s.finalized = false;
            s.finish_reason = None;
        } else {
            s.status = Status::Idle;
        }
    }
    if finalize_now {
        finalize(manager);
    }
}

/// Control action on the active run. `ops` (the page's enabled feature
/// tokens) re-targets the grammar when the action is `continue`.
///
/// # Errors
/// No active run, or an action the state does not allow.
pub fn control(
    manager: &SharedManager,
    action: Action,
    ops: Option<&[String]>,
) -> Result<Value, ApiError> {
    let mut needs_loop = false;
    // Size bounds are re-read from the settings on every resume/continue,
    // so a slider moved mid-run takes effect without starting a new run.
    let settings = manager.settings();
    {
        let mut s = manager.lock();
        // A step runs on a blocking thread with the engine temporarily taken
        // out; that window is still an active run, so stop/pause must not be
        // refused just because `engine` is None.
        let in_flight = matches!(s.status, Status::Running | Status::Paused);
        if s.status == Status::Idle
            || (s.engine.is_none() && !in_flight && s.status != Status::Finished)
        {
            return Err(ApiError::conflict("no active run"));
        }
        match action {
            Action::Pause if s.status == Status::Running => {
                s.status = Status::Paused;
            }
            Action::Resume if matches!(s.status, Status::Paused | Status::Running) => {
                s.status = Status::Running;
                if let Some(AnyEngine::Gp(port)) = s.engine.as_mut() {
                    port.set_size_bounds(settings.min_size, settings.max_size);
                }
            }
            Action::Continue => {
                if s.status != Status::Finished || s.engine.is_none() {
                    return Err(ApiError::conflict("continue needs a finished run"));
                }
                // Stop is final: a run the user ended is not resumed.
                if s.finish_reason.as_deref() == Some("stopped_by_user") {
                    return Err(ApiError::conflict("the run was stopped; start a new one"));
                }
                if let Some(tokens) = ops {
                    let grammar = validate_grammar(Some(tokens))?;
                    if let Some(eng) = s.engine.as_mut() {
                        eng.set_grammar(&grammar);
                    }
                }
                if let Some(AnyEngine::Gp(port)) = s.engine.as_mut() {
                    port.set_size_bounds(settings.min_size, settings.max_size);
                }
                s.continue_mode = true;
                s.status = Status::Running;
                needs_loop = true;
            }
            Action::Grammar => {
                let Some(tokens) = ops else {
                    return Err(ApiError::unprocessable("grammar needs the ops list"));
                };
                let grammar = validate_grammar(Some(tokens))?;
                if let Some(eng) = s.engine.as_mut() {
                    eng.set_grammar(&grammar);
                } else {
                    // A step is in flight: apply it when the engine returns.
                    s.pending_grammar = Some(grammar);
                }
            }
            Action::Step => {
                if s.status == Status::Finished {
                    return Err(ApiError::conflict("run already finished"));
                }
                s.status = Status::Paused;
                s.step_once = true;
            }
            Action::Stop => {
                s.is_autopilot = false;
                s.autopilot_queue.clear();
            }
            _ => {}
        }
    }
    if action == Action::Pause {
        save_custom_best(manager);
    }
    if action == Action::Stop {
        stop(manager, "stopped_by_user", true);
        return Ok(manager.snapshot());
    }
    if needs_loop {
        ensure_loop(manager);
    }
    Ok(manager.snapshot())
}

/// Keep the best formula of an unsolved run in history.
pub fn save_custom_best(manager: &SharedManager) {
    let entry = {
        let s = manager.lock();
        if s.mode == Mode::Curve || s.terms.is_empty() {
            return;
        }
        let Some(AnyEngine::Gp(eng)) = &s.engine else {
            return;
        };
        let Some(best) = &eng.best_ever else {
            return;
        };
        if best.score.error > 0.99 {
            return;
        }
        json!({
            "ts": now_iso(),
            "seq_key": crate::storage::seq_key(&s.terms),
            "sequence": s.terms,
            "puzzle": s.puzzle.as_ref().and_then(|p| p.get("name").cloned()),
            "formula": best.node.to_text(),
            "formula_ast": best.node.to_json(),
            "size": best.score.size,
            "values": best.score.values.as_ref().map(|v| v.iter().map(|&x| py_round(x, 6)).collect::<Vec<_>>()),
            "error": py_round(best.score.error, 6),
            "generations": eng.generation,
            "time_s": py_round(s.started_at.elapsed().as_secs_f64(), 3),
            "settings": s.config_summary,
            "reference": s.custom_reference,
            "seed": eng.cfg.seed,
            "solved": false,
        })
    };
    let history = manager.store.load("history.json", json!([]));
    let entries = history.as_array().cloned().unwrap_or_default();
    let key = entry.get("seq_key").cloned().unwrap_or(Value::Null);
    let same_seq = entries.iter().filter(|h| h.get("seq_key") == Some(&key));
    // A near miss is only interesting while the sequence is unsolved: once any
    // run solved it, keep the solved entry and skip the custom one.
    if same_seq.clone().any(|h| h.get("solved") == Some(&json!(true))) {
        return;
    }
    let min_error = same_seq
        .filter(|h| h.get("solved") == Some(&json!(false)))
        .filter_map(|h| h.get("error").and_then(Value::as_f64))
        .fold(f64::INFINITY, f64::min);
    if entry.get("error").and_then(Value::as_f64).unwrap_or(1.0) >= min_error {
        return;
    }
    let _ = manager.store.append_capped("history.json", entry, limits::HISTORY_CAP);
}

/// Current UTC time as an ISO string with second precision.
#[must_use]
pub fn now_iso() -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    format_epoch_iso(now)
}

/// Format seconds since the epoch as `YYYY-MM-DDTHH:MM:SS+00:00`.
#[must_use]
pub fn format_epoch_iso(secs: u64) -> String {
    let days = i64::try_from(secs / 86_400).unwrap_or(i64::MAX);
    let rem = secs % 86_400;
    // civil-from-days (Howard Hinnant)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}+00:00", rem / 3600, (rem % 3600) / 60, rem % 60)
}

/// Persist the finished run and announce the outcome.
pub fn finalize(manager: &SharedManager) {
    let (entry, solved, mode, is_autopilot, has_queue, generation, shortest) = {
        let mut s = manager.lock();
        if s.finalized {
            // stop() and the paced loop can both reach here for one run.
            return;
        }
        let Some(ref eng) = s.engine else { return };
        let solved = eng.solved();
        let mode = s.mode;
        let is_autopilot = s.is_autopilot;
        let has_queue = !s.autopilot_queue.is_empty();
        let generation = eng.generation();
        let shortest = if let AnyEngine::Gp(gp) = eng {
            gp.shortest_exact.as_ref().map(|b| b.node.to_text())
        } else {
            None
        };
        let mut entry = None;
        let wall = s.solved_wall_time.unwrap_or_else(|| s.started_at.elapsed().as_secs_f64());
        let solved_gen_plus = eng.solved_gen().map(|g| g + 1);
        match eng {
            AnyEngine::Curve(curve) => {
                if let Some(best) = &curve.best_ever {
                    let mut e = best.entry(false);
                    let obj = e.as_object_mut();
                    if let Some(o) = obj {
                        o.insert("ts".into(), json!(now_iso()));
                        o.insert(
                            "points".into(),
                            s.points.clone().map_or(Value::Null, |p| json!(p)),
                        );
                        o.insert(
                            "strokes".into(),
                            s.strokes.clone().map_or(Value::Null, |p| json!(p)),
                        );
                        o.insert(
                            "preset".into(),
                            s.curve_preset.clone().map_or(Value::Null, Value::String),
                        );
                        o.insert("formula".into(), Value::Null);
                        o.insert("formula_ast".into(), Value::Null);
                        o.insert(
                            "generations".into(),
                            json!(solved_gen_plus.unwrap_or(generation)),
                        );
                        o.insert("time_s".into(), json!(py_round(wall, 3)));
                        o.insert("settings".into(), s.config_summary.clone());
                        o.insert("seed".into(), json!(curve.cfg.seed));
                    }
                    entry = Some(e);
                }
            }
            _ if solved => {
                let best = match eng {
                    AnyEngine::Gp(gp) => gp.shortest_exact.as_ref().or(gp.best_ever.as_ref()),
                    AnyEngine::Neuro(ne) => ne.best_ever.as_ref(),
                    AnyEngine::Curve(_) => None,
                };
                if let Some(best) = best {
                    entry = Some(json!({
                        "ts": now_iso(),
                        "seq_key": crate::storage::seq_key(&s.terms),
                        "sequence": s.terms,
                        "puzzle": s.puzzle.as_ref().and_then(|p| p.get("name").cloned()),
                        "formula": best.node.to_text(),
                        "formula_ast": best.node.to_json(),
                        "size": best.score.size,
                        "values": best.score.values.as_ref().map(|v| v.iter().map(|&x| py_round(x, 6)).collect::<Vec<_>>()),
                        "generations": solved_gen_plus.unwrap_or(generation),
                        "time_s": py_round(wall, 3),
                        "settings": s.config_summary,
                        "reference": s.custom_reference,
                        "seed": eng.seed(),
                        "progress": s.progress.iter().map(|&(g, f)| json!([g, f])).collect::<Vec<_>>(),
                        "lineage": eng.best_lineage(),
                        "engine": if matches!(eng, AnyEngine::Neuro(_)) { "neuro" } else { "gp" },
                        "solved": true,
                    }));
                }
            }
            _ => {}
        }
        s.status = Status::Finished;
        s.finalized = true;
        s.finish_reason = Some(if solved {
            "solved".to_string()
        } else {
            s.finish_reason.clone().unwrap_or_else(|| "max_generations".to_string())
        });
        (entry, solved, mode, is_autopilot, has_queue, generation, shortest)
    };
    match (mode, &entry) {
        (Mode::Curve, Some(e)) => {
            let _ = manager.store.append_capped("curves.json", e.clone(), limits::CURVES_CAP);
            let err = e.get("error").and_then(Value::as_f64).unwrap_or(f64::INFINITY);
            if (limits::CURVE_CURIOSITY_MIN..=limits::CURVE_CURIOSITY_MAX).contains(&err) {
                let gallery = manager.store.load("curve_curiosities.json", json!([]));
                let key = (
                    e.get("x_text").cloned().unwrap_or(Value::Null),
                    e.get("y_text").cloned().unwrap_or(Value::Null),
                );
                let known = gallery.as_array().is_some_and(|items| {
                    items.iter().any(|c| {
                        (
                            c.get("x_text").cloned().unwrap_or(Value::Null),
                            c.get("y_text").cloned().unwrap_or(Value::Null),
                        ) == key
                    })
                });
                if !known {
                    let _ = manager.store.append_capped(
                        "curve_curiosities.json",
                        e.clone(),
                        limits::CURVE_CURIOSITY_CAP,
                    );
                }
            }
        }
        (_, Some(e)) if solved => {
            let _ = manager.store.append_capped("history.json", e.clone(), limits::HISTORY_CAP);
            save_curiosities(manager);
        }
        (_, None) if !solved => save_custom_best(manager),
        _ => {}
    }
    let reason = manager.lock().finish_reason.clone().unwrap_or_default();
    let payload = json!({
        "type": if solved { "solved" } else { "finished" },
        "reason": if is_autopilot && !has_queue { "autopilot_done" } else { reason.as_str() },
        "formula": entry.as_ref().and_then(|e| e.get("formula_ast").cloned()),
        "formula_text": entry.as_ref().and_then(|e| e.get("formula").cloned()),
        "size": entry.as_ref().and_then(|e| e.get("size").cloned()),
        "generations": entry.as_ref().and_then(|e| e.get("generations").cloned()).unwrap_or(json!(generation)),
        "time_s": entry.as_ref().and_then(|e| e.get("time_s").cloned()),
        "hall_entry": entry,
        "shortest_text": shortest,
        "is_autopilot": is_autopilot,
    });
    manager.broadcast(&payload);
    if is_autopilot && has_queue {
        let m = manager.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(500)).await;
            let snap = next_autopilot_run(&m);
            if let Ok(snap) = snap {
                m.broadcast(&snap);
            }
        });
    } else {
        let mut s = manager.lock();
        if s.autopilot_queue.is_empty() {
            s.is_autopilot = false;
        }
    }
}

/// Merge this run's best near-correct monsters into the gallery.
pub fn save_curiosities(manager: &SharedManager) {
    let (fresh, terms) = {
        let s = manager.lock();
        let Some(AnyEngine::Gp(gp)) = &s.engine else { return };
        (gp.curiosity_payloads(limits::CURIOSITY_PER_RUN), s.terms.clone())
    };
    if fresh.is_empty() {
        return;
    }
    let gallery = manager.store.load("curiosities.json", json!([]));
    let mut items = gallery.as_array().cloned().unwrap_or_default();
    let mut known: HashSet<String> = items
        .iter()
        .filter_map(|i| i.get("formula_text").and_then(Value::as_str).map(str::to_string))
        .collect();
    for item in fresh {
        let Some(text) = item.get("formula").and_then(|f| f.get("text")).and_then(Value::as_str)
        else {
            continue;
        };
        if !known.insert(text.to_string()) {
            continue;
        }
        let f = &item["formula"];
        items.push(json!({
            "formula_text": text,
            "formula_ast": f.get("ast"),
            "size": f.get("size"),
            "error": f.get("error"),
            "values": f.get("values"),
            "sequence": terms,
            "gen": item.get("gen"),
        }));
    }
    items.sort_by_key(|i| std::cmp::Reverse(i.get("size").and_then(Value::as_u64).unwrap_or(0)));
    items.truncate(limits::CURIOSITY_CAP);
    let _ = manager.store.save("curiosities.json", &Value::Array(items));
}

/// Start the next autopilot item.
///
/// # Errors
/// Validation failure of the queued item.
pub fn next_autopilot_run(manager: &SharedManager) -> Result<Value, ApiError> {
    let (item, gens, ops) = {
        let mut s = manager.lock();
        if s.autopilot_queue.is_empty() {
            s.is_autopilot = false;
            s.status = Status::Finished;
            s.finish_reason = Some("autopilot_done".into());
            return Ok(manager.snapshot());
        }
        let item = s.autopilot_queue.remove(0);
        (item, s.autopilot_gens, s.autopilot_ops.clone())
    };
    start(
        manager,
        &RunRequest {
            puzzle_id: item.puzzle_id,
            terms: item.terms,
            reference: item.reference,
            ops,
            speed: limits::SPEED_MAX,
            max_generations: Some(gens),
            ..RunRequest::default()
        },
    )
}

/// Shortest formula ever found per sequence, derived from history.
#[must_use]
pub fn hall_of_fame(manager: &SharedManager) -> Vec<Value> {
    let history = manager.store.load("history.json", json!([]));
    let mut best: Vec<(String, Value)> = Vec::new();
    for entry in history.as_array().cloned().unwrap_or_default() {
        if entry.get("solved") != Some(&json!(true)) {
            continue;
        }
        let Some(key) = entry.get("seq_key").and_then(Value::as_str) else { continue };
        let size = entry.get("size").and_then(Value::as_u64).unwrap_or(0);
        if let Some((_, cur)) = best.iter_mut().find(|(k, _)| k == key) {
            if size < cur.get("size").and_then(Value::as_u64).unwrap_or(0) {
                *cur = entry;
            }
        } else {
            best.push((key.to_string(), entry));
        }
    }
    let mut out: Vec<Value> = best.into_iter().map(|(_, e)| e).collect();
    out.sort_by(|a, b| {
        let ta = a.get("ts").and_then(Value::as_str).unwrap_or("");
        let tb = b.get("ts").and_then(Value::as_str).unwrap_or("");
        tb.cmp(ta)
    });
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn progress_keeps_the_cap_the_latest_point_and_exact_generations() {
        let mut points = Vec::new();
        for g in 1..=250 {
            // a noisy fitness: the stored series must stay best-so-far
            push_progress(&mut points, g, if g % 7 == 0 { 1.0 } else { g as f64 });
        }
        assert!(points.len() <= PROGRESS_CAP);
        assert_eq!(points.first().unwrap().0, 1);
        assert_eq!(points.last().unwrap(), &(250, 250.0));
        assert!(points.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 <= w[1].1));
    }

    #[tokio::test]
    async fn one_number_searches_a_constant_target() {
        let root = std::env::temp_dir();
        let m = std::sync::Arc::new(RunManager::new(Store::new(root.clone()), root));
        let request = RunRequest {
            terms: Some(vec![std::f64::consts::PI]),
            seed: Some(1),
            ..RunRequest::default()
        };
        let snap = start(&m, &request).unwrap();
        assert_eq!(snap["sequence"], json!([std::f64::consts::PI]));
        // The target note is only set on the functional path, and it keeps
        // every digit of the number (not the 6 of {:g}).
        assert_eq!(snap["target"]["text"], json!("3.141592653589793"));
        assert_eq!(snap["mode"], json!("sequence"));
        stop(&m, "replaced", false);
    }

    #[tokio::test]
    async fn resume_applies_changed_size_bounds() {
        let root = std::env::temp_dir();
        let m = std::sync::Arc::new(RunManager::new(Store::new(root.clone()), root));
        // Install a paused run directly: no loop is spawned, so the engine
        // stays in the state while the test resumes it.
        let seq = vec![1.0, 2.0, 4.0, 8.0];
        let port = Portfolio::new(&seq, &GPConfig::default(), 2);
        {
            let mut s = m.lock();
            s.engine = Some(AnyEngine::Gp(port));
            s.mode = Mode::Sequence;
            s.status = Status::Paused;
        }
        let mut settings = m.settings();
        settings.min_size = 4;
        settings.max_size = 9;
        m.store.save("settings.json", &serde_json::to_value(&settings).unwrap()).unwrap();
        control(&m, Action::Resume, None).unwrap();
        let s = m.lock();
        let Some(AnyEngine::Gp(port)) = s.engine.as_ref() else { panic!("engine kept") };
        assert!(port.engines.iter().all(|e| e.cfg.min_size == 4 && e.cfg.max_size == 9));
    }

    #[test]
    fn pending_bounds_apply_to_a_running_engine() {
        // The slider saves settings while a run is live: the next step
        // must push the new bounds into every population.
        let root = std::env::temp_dir();
        let m = std::sync::Arc::new(RunManager::new(Store::new(root.clone()), root));
        let seq = vec![1.0, 2.0, 4.0, 8.0];
        {
            let mut s = m.lock();
            s.engine = Some(AnyEngine::Gp(Portfolio::new(&seq, &GPConfig::default(), 2)));
            s.status = Status::Running;
            s.pending_bounds = Some((3, 7));
        }
        apply_pending_bounds(&m);
        let s = m.lock();
        let Some(AnyEngine::Gp(port)) = s.engine.as_ref() else { panic!("engine kept") };
        assert!(port.engines.iter().all(|e| e.cfg.min_size == 3 && e.cfg.max_size == 7));
        assert!(s.pending_bounds.is_none());
    }

    #[test]
    fn pending_grammar_applies_to_a_running_engine() {
        // Chips toggled while a step runs: the next step must push the new
        // operator set into the engine.
        let root = std::env::temp_dir();
        let m = std::sync::Arc::new(RunManager::new(Store::new(root.clone()), root));
        let seq = vec![1.0, 2.0, 4.0, 8.0];
        let grammar = validate_grammar(Some(&["+".to_string(), "fact".to_string()])).unwrap();
        {
            let mut s = m.lock();
            s.engine = Some(AnyEngine::Gp(Portfolio::new(&seq, &GPConfig::default(), 2)));
            s.status = Status::Running;
            s.pending_grammar = Some(grammar);
        }
        apply_pending_grammar(&m);
        let s = m.lock();
        let Some(AnyEngine::Gp(port)) = s.engine.as_ref() else { panic!("engine kept") };
        assert!(port.engines.iter().all(|e| e.funcs == vec![UnaryFn::Fact]));
        assert!(s.pending_grammar.is_none());
    }

    #[test]
    fn saved_best_node_prefers_solved_then_small_for_the_same_sequence() {
        let history = json!([
            {"sequence": [1, 2, 4, 8], "solved": false, "size": 1, "ts": "2026-12-03", "formula_ast": {"t": "v"}},
            {"sequence": [1, 2, 4, 8], "solved": true, "size": 9, "ts": "2026-12-02", "formula_ast": {"t": "c", "v": 2.0}},
            {"sequence": [1, 2, 4, 8], "solved": true, "size": 3, "ts": "2026-12-01", "formula_ast": {"t": "n"}},
            {"sequence": [1, 2, 4], "solved": true, "size": 1, "ts": "2026-12-04", "formula_ast": {"t": "c", "v": 0.0}},
        ]);
        let node = saved_best_node(&history, &[1.0, 2.0, 4.0, 8.0]).unwrap();
        assert_eq!(node.to_text(), "n");
        assert!(saved_best_node(&history, &[3.0, 3.0]).is_none());
    }

    #[test]
    fn a_finished_step_does_not_overwrite_a_newer_run() {
        // A generation of run 1 is still on the blocking thread when run 2
        // is started; when it returns it must not replace run 2's engine.
        let root = std::env::temp_dir();
        let m = RunManager::new(Store::new(root.clone()), root);
        let seq = vec![1.0, 2.0, 4.0, 8.0];
        let cfg =
            GPConfig { population: 20, max_generations: 5, seed: Some(1), ..GPConfig::default() };
        let mut old = Portfolio::new(&seq, &cfg, 1);
        let result = old.step();
        let payload = result.payload();
        let old_id = m.run_id.load(Ordering::SeqCst);
        // run 2 starts: its engine is installed and the id moves on
        let newer = Portfolio::new(&seq, &GPConfig { seed: Some(2), ..cfg }, 1);
        m.lock().engine = Some(AnyEngine::Gp(newer));
        m.run_id.fetch_add(1, Ordering::SeqCst);
        assert!(record_step(&m, old_id, AnyEngine::Gp(old), payload, false).is_none());
        assert_eq!(m.lock().engine.as_ref().map(AnyEngine::seed), Some(2));
    }

    #[test]
    fn a_run_is_recorded_once_even_if_finalize_runs_twice() {
        // stop() and the paced loop can both finalize one run (a stop that
        // lands right after a step): history must get one entry, not two.
        let dir = std::env::temp_dir().join(format!("seq2formula-finalize-{}", std::process::id()));
        let m = RunManager::new(Store::new(dir.clone()), dir);
        let target = vec![vec![(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)]];
        let cfg = engine::curve::CurveConfig {
            population: 20,
            max_generations: 2,
            seed: Some(1),
            ..engine::curve::CurveConfig::default()
        };
        let mut gp = engine::curve::CurveGP::new(&target, cfg).unwrap();
        gp.step();
        {
            let mut s = m.lock();
            s.mode = Mode::Curve;
            s.status = Status::Running;
            s.engine = Some(AnyEngine::Curve(gp));
        }
        finalize(&m);
        finalize(&m);
        let curves = m.store.load("curves.json", json!([]));
        assert_eq!(curves.as_array().unwrap().len(), 1);
    }

    #[test]
    fn a_near_miss_is_not_saved_for_a_solved_sequence() {
        let dir =
            std::env::temp_dir().join(format!("seq2formula-custom-best-{}", std::process::id()));
        let m = RunManager::new(Store::new(dir.clone()), dir);
        let terms = vec![1.0, 2.0, 4.0, 8.0, 16.0];
        let solved = json!({
            "seq_key": crate::storage::seq_key(&terms),
            "sequence": terms,
            "solved": true,
            "error": 0.0,
        });
        m.store.save("history.json", &json!([solved])).unwrap();
        {
            let mut s = m.lock();
            s.terms = terms.clone();
            let cfg = engine::GPConfig {
                seed: Some(3),
                max_generations: 5,
                ..engine::GPConfig::default()
            };
            let mut gp = Portfolio::new(&terms, &cfg, 1);
            gp.step();
            s.engine = Some(AnyEngine::Gp(gp));
        }
        save_custom_best(&m);
        let history = m.store.load("history.json", json!([]));
        assert_eq!(history.as_array().unwrap().len(), 1, "solved sequence: no near-miss entry");

        // An unsolved sequence still gets its near miss saved.
        {
            let mut s = m.lock();
            s.terms = vec![3.0, 1.0, 4.0, 1.0, 5.0];
            let cfg = engine::GPConfig {
                seed: Some(3),
                max_generations: 5,
                ..engine::GPConfig::default()
            };
            let mut gp = Portfolio::new(&s.terms.clone(), &cfg, 1);
            gp.step();
            s.engine = Some(AnyEngine::Gp(gp));
        }
        save_custom_best(&m);
        let history = m.store.load("history.json", json!([]));
        assert_eq!(history.as_array().unwrap().len(), 2);
    }

    #[test]
    fn stop_is_accepted_while_a_generation_is_in_flight() {
        // A step takes the engine out of the state; stop must still work.
        let root = std::env::temp_dir();
        let m = RunManager::new(Store::new(root.clone()), root);
        {
            let mut s = m.lock();
            s.status = Status::Running;
            s.engine = None;
        }
        let snap = control(&m, Action::Stop, None).unwrap();
        assert_eq!(snap["status"], "finished");
        assert_eq!(snap["finish_reason"], "stopped_by_user");
        // A second stop clears the finished run.
        control(&m, Action::Stop, None).unwrap();
        assert_eq!(m.lock().status, Status::Idle);
    }

    #[test]
    fn resolve_target_samples_the_formula_and_disables_its_operators() {
        let funcs = vec![UnaryFn::Sqrt, UnaryFn::Sin];
        let ops = BINARY_OPS.to_vec();
        let (mut ops, mut funcs) = (Some(ops), Some(funcs));
        let (target, info) = resolve_target("sin(n)", &mut ops, &mut funcs).unwrap();
        assert_eq!(info["text"], "sin(n)");
        assert_eq!(info["disabled"], json!(["sin"]));
        assert!(!funcs.unwrap().contains(&UnaryFn::Sin), "sin left the grammar");
        assert_eq!(target.xs.len(), 25);
        assert!((target.ys[0] - (-3.0_f64).sin()).abs() < 1e-12, "sampled from n = -3");
        assert!((target.ys[24] - 3.0_f64.sin()).abs() < 1e-12, "sampled to n = 3");
        assert!(target.ys[12].abs() < 1e-12, "n = 0 is in the middle");
        // An unparsable target is a 422, not a panic.
        let mut none = (None, None);
        let err = resolve_target("n +", &mut none.0, &mut none.1).unwrap_err();
        assert_eq!(err.status, 422);
        // A target that uses every operator leaves nothing to search with.
        let mut only_add = (Some(vec![BinOpKind::Add]), Some(vec![]));
        assert!(resolve_target("n + 1", &mut only_add.0, &mut only_add.1).is_err());
    }

    #[test]
    fn validate_grammar_reads_the_expr_base_token() {
        let tokens: Vec<String> = ["+", "^", "^ek"].iter().map(ToString::to_string).collect();
        let g = validate_grammar(Some(&tokens)).unwrap();
        assert!(g.expr_base);
        assert!(!g.recurrence);
        let plain: Vec<String> = ["+", "^"].iter().map(ToString::to_string).collect();
        assert!(!validate_grammar(Some(&plain)).unwrap().expr_base);
        let pair: Vec<String> = ["+", "^", "sqrt", "^cp"].iter().map(ToString::to_string).collect();
        let g = validate_grammar(Some(&pair)).unwrap();
        assert!(g.binet);
        assert!(!g.expr_base);
        assert!(!validate_grammar(Some(&plain)).unwrap().binet);
        let round: Vec<String> = ["+", "round"].iter().map(ToString::to_string).collect();
        assert!(validate_grammar(Some(&round)).unwrap().round_consts);
        assert!(!validate_grammar(Some(&plain)).unwrap().round_consts);
    }
}
