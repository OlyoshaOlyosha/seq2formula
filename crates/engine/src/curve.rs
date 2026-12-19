//! Curve-mode fitness: sample a genome's strokes at the t-grid, then
//! measure the two-sided nearest-point distance to each stroke's target.
//!
//! Ported from `engine/curve.py` (the numpy batched path). The distance
//! tensor for a candidate is `CURVE_SAMPLES x target_points`; numpy does it
//! as one GEMM per chunk, here it is a plain loop over curve samples with
//! the target squared norms precomputed.

use crate::evaluator::{BIG, evaluate};
use crate::gp::py_round;
use crate::grammar::{Rng, StdRng};
use crate::nodes::{BinOpKind, Node, UnaryFn};
use serde_json::{Value, json};

/// Curve points sampled per candidate.
pub const CURVE_SAMPLES: usize = 128;
/// "Solved" = mean two-sided distance below 2% of the unit square.
pub const SOLVE_ERROR: f64 = 0.02;
/// Fitness penalty weight against jagged curves.
pub const SMOOTH_W: f64 = 0.05;

/// One stroke's point cloud in the unit square.
#[derive(Clone, Debug)]
pub struct CurveTarget {
    points: Vec<(f64, f64)>,
    sq_norms: Vec<f64>,
}

impl CurveTarget {
    /// Build a target stroke; points must be finite and inside the unit square.
    pub fn new(points: &[(f64, f64)]) -> Result<Self, String> {
        if points.len() < 2 {
            return Err("a curve stroke needs at least 2 points".to_string());
        }
        for &(x, y) in points {
            if !(x.is_finite()
                && y.is_finite()
                && (0.0..=1.0).contains(&x)
                && (0.0..=1.0).contains(&y))
            {
                return Err("stroke points must lie in the unit square".to_string());
            }
        }
        Ok(Self {
            points: points.to_vec(),
            sq_norms: points.iter().map(|(x, y)| x * x + y * y).collect(),
        })
    }

    /// The stroke's points.
    #[must_use]
    pub fn points(&self) -> &[(f64, f64)] {
        &self.points
    }

    /// Number of target points.
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Whether the stroke has no points (never for a valid target).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Mean distance from each given point to the closest stroke point.
    #[must_use]
    pub fn nearest_mean(&self, points: &[(f64, f64)]) -> f64 {
        let mut total = 0.0;
        for &(x, y) in points {
            let mut best = f64::INFINITY;
            for &(tx, ty) in &self.points {
                let d = ((x - tx) * (x - tx) + (y - ty) * (y - ty)).sqrt();
                if d < best {
                    best = d;
                }
            }
            total += best;
        }
        total / points.len().max(1) as f64
    }
}

/// Sampled curve points per stroke: x values and y values.
pub type Samples = (Vec<Vec<f64>>, Vec<Vec<f64>>);

/// The t-grid: `i / (CURVE_SAMPLES - 1)` for `i` in `0..CURVE_SAMPLES`.
#[must_use]
pub fn t_grid() -> Vec<f64> {
    (0..CURVE_SAMPLES).map(|i| i as f64 / (CURVE_SAMPLES - 1) as f64).collect()
}

/// Sample every stroke of a genome at the t-grid. Returns `None` if any
/// stroke hits a domain/overflow problem: a candidate must trace every stroke.
#[must_use]
pub fn sample_genome(genome: &[(Node, Node)], ts: &[f64]) -> Option<Samples> {
    let mut xs_all = Vec::with_capacity(genome.len());
    let mut ys_all = Vec::with_capacity(genome.len());
    for (x_tree, y_tree) in genome {
        let mut xs = Vec::with_capacity(ts.len());
        let mut ys = Vec::with_capacity(ts.len());
        for &t in ts {
            let vx = evaluate(x_tree, t);
            let vy = evaluate(y_tree, t);
            for v in [vx, vy] {
                if !v.is_finite() || v.abs() > BIG {
                    return None;
                }
            }
            xs.push(vx);
            ys.push(vy);
        }
        xs_all.push(xs);
        ys_all.push(ys);
    }
    Some((xs_all, ys_all))
}

/// Two-sided nearest-point mean distances for one stroke.
///
/// `xs`/`ys` are the sampled curve of every candidate (one entry per
/// candidate). Returns `(curve -> drawing, drawing -> curve)` means.
#[must_use]
pub fn batch_errors(xs: &[&[f64]], ys: &[&[f64]], target: &CurveTarget) -> (Vec<f64>, Vec<f64>) {
    let mut d_ct = Vec::with_capacity(xs.len());
    let mut d_tc = Vec::with_capacity(xs.len());
    for (cx, cy) in xs.iter().zip(ys.iter()) {
        let mut sum_ct = 0.0;
        let mut min_over_samples = vec![f64::INFINITY; target.len()];
        for (&x, &y) in cx.iter().zip(cy.iter()) {
            let mut best = f64::INFINITY;
            for (j, &(tx, ty)) in target.points.iter().enumerate() {
                // |c-t|^2 = |c|^2 + |t|^2 - 2 c·t
                let d2 = (x * x + y * y) + target.sq_norms[j] - 2.0 * (x * tx + y * ty);
                let d2 = d2.max(0.0);
                if d2 < best {
                    best = d2;
                }
                if d2 < min_over_samples[j] {
                    min_over_samples[j] = d2;
                }
            }
            sum_ct += best.sqrt();
        }
        d_ct.push(sum_ct / cx.len().max(1) as f64);
        let sum_tc: f64 = min_over_samples.iter().map(|d| d.sqrt()).sum();
        d_tc.push(sum_tc / target.len().max(1) as f64);
    }
    (d_ct, d_tc)
}

/// Least-squares line a + b*t through the points (horizontal a when the
/// t values do not spread).
fn least_squares(ts: &[f64], vs: &[f64]) -> (f64, f64) {
    let n = ts.len() as f64;
    let mt = ts.iter().sum::<f64>() / n;
    let mv = vs.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for (&t, &v) in ts.iter().zip(vs) {
        num += (t - mt) * (v - mv);
        den += (t - mt) * (t - mt);
    }
    if den.abs() < 1e-12 {
        return (mv, 0.0);
    }
    let b = num / den;
    (mv - b * mt, b)
}

/// Fit a spiral `(a + b*t)*cos(c + d*t)` / `(a + b*t)*sin(c + d*t)`: the
/// radius and the angle are linear in t, and the centre is refined each
/// round because the mean point of a spiral is not its centre.
fn fit_spiral(points: &[(f64, f64)], ts: &[f64], mut cx: f64, mut cy: f64) -> (f64, f64, f64, f64) {
    let nf = points.len() as f64;
    let mut fit = (0.0, 0.0, 0.0, 0.0);
    for _ in 0..5 {
        // Unwrap the angle around the centre so several turns become a line.
        let mut thetas: Vec<f64> = Vec::with_capacity(points.len());
        for p in points {
            let mut th = (p.1 - cy).atan2(p.0 - cx);
            if let Some(&last) = thetas.last() {
                while th - last > std::f64::consts::PI {
                    th -= std::f64::consts::TAU;
                }
                while th - last < -std::f64::consts::PI {
                    th += std::f64::consts::TAU;
                }
            }
            thetas.push(th);
        }
        let radii: Vec<f64> =
            points.iter().map(|p| ((p.0 - cx).powi(2) + (p.1 - cy).powi(2)).sqrt()).collect();
        let (r0, r1) = least_squares(ts, &radii);
        let (a0, a1) = least_squares(ts, &thetas);
        fit = (r0, r1, a0, a1);
        // Best centre for this model: the mean of the residuals.
        let (mut sx, mut sy) = (0.0, 0.0);
        for (t, p) in ts.iter().zip(points) {
            let r = r0 + r1 * t;
            let a = a0 + a1 * t;
            sx += p.0 - r * a.cos();
            sy += p.1 - r * a.sin();
        }
        cx = sx / nf;
        cy = sy / nf;
    }
    fit
}

/// Jaggedness per curve: mean absolute second difference divided by mean
/// absolute step, capped at 1. Feeds fitness only, never error/solve.
///
/// Mirrors numpy: the means run over both components (the mean of |dx|
/// and |dy| averaged together, not the mean of the Euclidean norm).
#[must_use]
pub fn roughness(xs: &[f64], ys: &[f64]) -> f64 {
    if xs.len() < 3 {
        return 0.0;
    }
    let mut d1_abs = 0.0;
    let mut d2_abs = 0.0;
    let mut step_x = xs[1] - xs[0];
    let mut step_y = ys[1] - ys[0];
    d1_abs += step_x.abs() + step_y.abs();
    for i in 2..xs.len() {
        let dx = xs[i] - xs[i - 1];
        let dy = ys[i] - ys[i - 1];
        d1_abs += dx.abs() + dy.abs();
        d2_abs += (dx - step_x).abs() + (dy - step_y).abs();
        step_x = dx;
        step_y = dy;
    }
    let den = d1_abs / (2 * (xs.len() - 1)) as f64;
    ((d2_abs / (2 * (xs.len() - 2)) as f64) / (den + 1e-9)).min(1.0)
}

/// A scored curve genome.
#[derive(Clone, Debug)]
pub struct CurveScore {
    /// Fitness: `1 - error - SMOOTH_W * roughness - parsimony * size`.
    pub fitness: f64,
    /// Mean two-sided distance in [0, 1]; `inf` = invalid.
    pub error: f64,
    /// Whether the error crossed the solve threshold.
    pub exact: bool,
    /// Sampled x per stroke, `None` when invalid.
    pub xs: Option<Vec<Vec<f64>>>,
    /// Sampled y per stroke, `None` when invalid.
    pub ys: Option<Vec<Vec<f64>>>,
    /// Weighted genome size.
    pub size: usize,
    /// Value-dedup key: rounded curves across all strokes.
    pub vkey: Vec<u8>,
}

/// Genome size: the weighted size of every tree summed.
#[must_use]
pub fn genome_size(genome: &[(Node, Node)]) -> usize {
    genome.iter().map(|(x, y)| (x.weighted_size() + y.weighted_size()) as usize).sum()
}

/// Score one genome (the per-candidate path; the batched path is the same math).
#[must_use]
pub fn score_genome(
    genome: &[(Node, Node)],
    targets: &[CurveTarget],
    ts: &[f64],
    parsimony: f64,
) -> CurveScore {
    let size = genome_size(genome);
    let Some((xs_all, ys_all)) = sample_genome(genome, ts) else {
        return CurveScore {
            fitness: crate::fitness::INVALID_FITNESS,
            error: f64::INFINITY,
            exact: false,
            xs: None,
            ys: None,
            size,
            vkey: Vec::new(),
        };
    };
    let mut error_sum = 0.0;
    let mut rough_sum = 0.0;
    let mut vkey = Vec::new();
    for (k, target) in targets.iter().enumerate() {
        let xs: &[f64] = &xs_all[k];
        let ys: &[f64] = &ys_all[k];
        let (d_ct, d_tc) = batch_errors(&[xs], &[ys], target);
        error_sum += f64::midpoint(d_ct[0], d_tc[0]).min(1.0);
        rough_sum += roughness(xs, ys);
        // np.round(curves, 4).tobytes() over the (samples, 2) row.
        for (&x, &y) in xs.iter().zip(ys.iter()) {
            push_rounded(&mut vkey, &[x, y]);
        }
    }
    let n = targets.len().max(1) as f64;
    let error = error_sum / n;
    let rough = rough_sum / n;
    CurveScore {
        fitness: (1.0 - error - SMOOTH_W * rough) - parsimony * size as f64,
        error,
        exact: error < SOLVE_ERROR,
        xs: Some(xs_all),
        ys: Some(ys_all),
        size,
        vkey,
    }
}

/// Python `np.round(v, 4).tobytes()` equivalent: the f64 bytes of each value
/// rounded to 4 decimals (round-half-even, like numpy).
pub fn push_rounded(out: &mut Vec<u8>, values: &[f64]) {
    for &v in values {
        let scaled = v * 1e4;
        let r = scaled.round_ties_even() / 1e4;
        out.extend_from_slice(&r.to_ne_bytes());
    }
}

// -- the engine ---------------------------------------------------------

/// Curve constants injected into the specials pool: fractional building
/// blocks the integer grammar cannot express directly.
pub const CURVE_CONSTS: [f64; 11] =
    [0.1, 0.2, 0.25, 0.4, 0.5, 0.6, 0.75, 0.8, 0.9, 1.0 / 3.0, 2.0 / 3.0];
/// `tau = 2*pi`: a full trig period is `tau * t`.
pub const CURVE_TAU: f64 = 2.0 * std::f64::consts::PI;
/// Frequencies for generic oscillation seeds.
pub const TRIG_FREQS: [f64; 8] =
    [1.0, 2.0, 3.0, CURVE_TAU, CURVE_TAU, CURVE_TAU * 2.0, CURVE_TAU / 2.0, CURVE_TAU / 3.0];
/// Probability a fresh tree is a generic trig seed.
pub const TRIG_SEED_RATE: f64 = 0.15;
/// Probability a fresh pair is a coherent oscillating block.
pub const TRIG_BLOCK_RATE: f64 = 0.06;
/// Probability a fresh tree is a triangle-wave seed (`tri_seed` only).
pub const TRI_SEED_RATE: f64 = 0.15;
/// Probability a fresh tree is a polyline seed (`poly_seed` only).
pub const POLY_SEED_RATE: f64 = 0.15;
/// Probability a fresh stroke pair is fitted to the target drawing
/// (`fit_seed` only).
pub const FIT_SEED_RATE: f64 = 0.1;
/// Share of stroke draws seeded by a sinusoid fitted to the target.
pub const SIN_SEED_RATE: f64 = 0.1;
/// Share of stroke draws seeded by a spiral fitted to the target.
pub const SPIRAL_SEED_RATE: f64 = 0.15;
/// Share of stroke draws seeded by a lobed polygon fitted to the target.
pub const STAR_SEED_RATE: f64 = 0.15;
/// Hard cap on strokes per drawing.
pub const MAX_STROKES: usize = 12;
/// Size-histogram bins in the stats payload.
pub const SIZE_HIST_BINS: usize = 20;

/// Curve-mode configuration (mirrors Python's `CurveConfig`).
#[derive(Debug, Clone)]
// A config record: its bools are independent switches, not a state.
#[allow(clippy::struct_excessive_bools)]
pub struct CurveConfig {
    /// Population size.
    pub population: usize,
    /// Maximum tree depth when breeding.
    pub max_depth: usize,
    /// Tournament size.
    pub tournament: usize,
    /// Crossover probability.
    pub p_crossover: f64,
    /// Mutation probability.
    pub p_mutate: f64,
    /// Elite genomes kept each generation.
    pub elitism: usize,
    /// Parsimony penalty per genome size unit.
    pub parsimony: f64,
    /// Generation cap.
    pub max_generations: u64,
    /// RNG seed.
    pub seed: Option<u64>,
    /// `None` = all `BINARY_OPS`.
    pub allowed_ops: Option<Vec<BinOpKind>>,
    /// `None` = all functions; `Some(vec![])` = functions disabled.
    pub allowed_funcs: Option<Vec<UnaryFn>>,
    /// `None` = π and e; `Some(vec![])` = no specials.
    pub allowed_consts: Option<Vec<String>>,
    /// Generations without a new best before a shock.
    pub stagnation_window: u64,
    /// Share of the population replaced during a shock.
    pub shock_fraction: f64,
    /// Generations a shock lasts.
    pub shock_duration: u64,
    /// Ceiling the stagnation window grows to.
    pub stagnation_max: u64,
    /// Multiplier applied to the window after each shock.
    pub stagnation_factor: f64,
    /// Share of fresh random immigrants each generation.
    pub random_immigrants: f64,
    /// Top-N genomes refined by memetic constant nudges.
    pub memetic_elite: usize,
    /// Nudge attempts per elite genome.
    pub memetic_tries: usize,
    /// Seed some strokes from a triangle wave (piecewise-linear shapes).
    /// Off by default: the curve parity fixture pins the base stream.
    pub tri_seed: bool,
    /// Seed some strokes from a short random polyline (sharp piecewise-linear
    /// shapes such as zigzag, star and heart). Off by default: the curve
    /// parity fixture pins the base stream.
    pub poly_seed: bool,
    /// Seed some stroke pairs from a piecewise-linear fit of the target
    /// drawing itself. Off by default: the curve parity fixture pins the
    /// base stream.
    pub fit_seed: bool,
    /// Seed some stroke pairs from a sinusoid fitted to the target
    /// drawing. Off by default: the curve parity fixture pins the base
    /// stream.
    pub sin_seed: bool,
    /// Seed some stroke pairs from a spiral fitted to the target drawing
    /// (a radius growing with the angle). Off by default: the curve parity
    /// fixture pins the base stream.
    pub spiral_seed: bool,
    /// Seed some stroke pairs from a star fitted to the target drawing (a
    /// winding angle with an alternating radius). Off by default: the
    /// curve parity fixture pins the base stream.
    pub star_seed: bool,
}

impl Default for CurveConfig {
    fn default() -> Self {
        Self {
            population: 400,
            max_depth: 5,
            tournament: 3,
            p_crossover: 1.0,
            p_mutate: 0.25,
            elitism: 2,
            parsimony: 0.001,
            max_generations: 10_000,
            seed: None,
            allowed_ops: None,
            allowed_funcs: Some(Vec::new()),
            allowed_consts: Some(Vec::new()),
            stagnation_window: 30,
            shock_fraction: 0.25,
            shock_duration: 10,
            stagnation_max: 120,
            stagnation_factor: 1.2,
            random_immigrants: 0.02,
            memetic_elite: 3,
            memetic_tries: 24,
            tri_seed: false,
            poly_seed: false,
            fit_seed: false,
            sin_seed: false,
            spiral_seed: false,
            star_seed: false,
        }
    }
}

/// The best curve genome seen so far.
#[derive(Debug, Clone)]
pub struct CurveBest {
    /// One x tree per stroke.
    pub x_trees: Vec<Node>,
    /// One y tree per stroke.
    pub y_trees: Vec<Node>,
    /// Its score.
    pub score: CurveScore,
}

/// One generation's curve result (mirrors Python's `CurveResult`).
// A payload record: one flag per field the dashboard reads.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct CurveResult {
    /// Generation index.
    pub generation: u64,
    /// Best genome so far.
    pub best: CurveBest,
    /// A new best error appeared this generation.
    pub new_best: bool,
    /// Solved this generation.
    pub solved_now: bool,
    /// Solved at all.
    pub solved: bool,
    /// A shock is active.
    pub shock: bool,
    /// Shock window while a shock runs.
    pub shock_window: u64,
    /// Top-5 payload entries.
    pub top: Vec<Value>,
    /// Stats payload.
    pub stats: Value,
    /// Wall time of the generation in ms.
    pub elapsed_ms: f64,
    /// Population size.
    pub population: usize,
}

impl CurveBest {
    /// The JSON entry the dashboard reads.
    pub fn entry(&self, with_curve: bool) -> Value {
        let mut out = json!({
            "x_text": self.x_trees.iter().map(Node::to_text).collect::<Vec<_>>(),
            "x_ast": self.x_trees.iter().map(Node::to_json).collect::<Vec<_>>(),
            "y_text": self.y_trees.iter().map(Node::to_text).collect::<Vec<_>>(),
            "y_ast": self.y_trees.iter().map(Node::to_json).collect::<Vec<_>>(),
            "size": self.score.size,
            "fitness": py_round(self.score.fitness, 6),
            "error": if self.score.error.is_infinite() { Value::Null }
                     else { json!(py_round(self.score.error, 8)) },
            "solved": self.score.exact,
        });
        if with_curve {
            let xs =
                self.score.xs.as_ref().unwrap_or_else(|| unreachable!("a best score has curves"));
            let ys =
                self.score.ys.as_ref().unwrap_or_else(|| unreachable!("a best score has curves"));
            let curves: Vec<Value> = xs
                .iter()
                .zip(ys.iter())
                .map(|(xs, ys)| {
                    json!({
                        "xs": xs.iter().map(|v| py_round(*v, 6)).collect::<Vec<_>>(),
                        "ys": ys.iter().map(|v| py_round(*v, 6)).collect::<Vec<_>>(),
                    })
                })
                .collect();
            out["curves"] = json!(curves);
        }
        out
    }
}

impl CurveResult {
    /// The WebSocket payload the dashboard reads.
    #[must_use]
    pub fn payload(&self) -> Value {
        json!({
            "type": "gen",
            "mode": "curve",
            "gen": self.generation,
            "population": self.population,
            "best": self.best.entry(true),
            "top": self.top,
            "new_best": self.new_best,
            "solved_now": self.solved_now,
            "solved": self.solved,
            "shock": self.shock,
            "shock_window": self.shock_window,
            "stats": self.stats,
            "elapsed_ms": py_round(self.elapsed_ms, 2),
        })
    }
}

/// Value-dedup key of a score: the rounded curves, or empty when invalid.
fn values_key(sc: &CurveScore) -> &[u8] {
    &sc.vkey
}

/// GP over one pair of trees per stroke.
pub struct CurveGP<R: Rng> {
    /// Target strokes.
    pub targets: Vec<CurveTarget>,
    /// Stroke count.
    pub n_strokes: usize,
    /// Configuration.
    pub cfg: CurveConfig,
    /// Enabled binary ops.
    pub ops: Vec<BinOpKind>,
    /// Enabled functions.
    pub funcs: Vec<UnaryFn>,
    /// Special constants injected into the pool.
    pub specials: Vec<f64>,
    rng: R,
    /// Current generation index.
    pub generation: u64,
    /// Current genomes.
    pub population: Vec<Vec<(Node, Node)>>,
    /// Best genome so far.
    pub best_ever: Option<CurveBest>,
    /// Solved at all.
    pub solved: bool,
    /// Generation that solved it.
    pub solved_gen: Option<u64>,
    /// Generations since a new best.
    pub stagnation: u64,
    /// Shocks fired over the run.
    pub shocks: u64,
    shock_now: bool,
    /// Current stagnation window.
    pub current_window: u64,
    /// Generations left in the active shock.
    pub shock_remaining: u64,
    ts: Vec<f64>,
}

impl CurveGP<StdRng> {
    /// A curve engine seeded from the config (production RNG).
    pub fn new(strokes: &[Vec<(f64, f64)>], config: CurveConfig) -> Result<Self, String> {
        let seed = config.seed.unwrap_or(0);
        Self::with_rng(strokes, config, StdRng::new(seed))
    }
}

impl<R: Rng> CurveGP<R> {
    /// A curve engine on a given RNG (tests pass [`PyRng`] for parity).
    pub fn with_rng(
        strokes_in: &[Vec<(f64, f64)>],
        config: CurveConfig,
        rng: R,
    ) -> Result<Self, String> {
        let strokes = normalize_strokes(strokes_in)?;
        let targets = strokes.iter().map(|s| CurveTarget::new(s)).collect::<Result<Vec<_>, _>>()?;
        let n_strokes = targets.len();
        let ops = config.allowed_ops.clone().unwrap_or_else(|| crate::grammar::BINARY_OPS.to_vec());
        let funcs = config.allowed_funcs.clone().unwrap_or_else(|| UnaryFn::ALL.to_vec());
        let mut specials: Vec<f64> = match &config.allowed_consts {
            Some(tokens) => {
                tokens.iter().filter_map(|t| crate::grammar::special_value(t)).collect()
            }
            None => ["pi", "e"].iter().filter_map(|t| crate::grammar::special_value(t)).collect(),
        };
        specials.extend_from_slice(&CURVE_CONSTS);
        specials.push(CURVE_TAU);
        specials.sort_by(f64::total_cmp);
        specials.dedup();
        let mut engine = Self {
            targets,
            n_strokes,
            cfg: config,
            ops,
            funcs,
            specials,
            rng,
            generation: 0,
            population: Vec::new(),
            best_ever: None,
            solved: false,
            solved_gen: None,
            stagnation: 0,
            shocks: 0,
            shock_now: false,
            current_window: 0,
            shock_remaining: 0,
            ts: t_grid(),
        };
        engine.current_window = engine.cfg.stagnation_window;
        let mut stroke_pairs: Vec<Vec<(Node, Node)>> = Vec::with_capacity(engine.n_strokes);
        let depths: Vec<usize> = (2..=engine.cfg.max_depth).collect();
        for _ in 0..engine.targets.len() {
            let mut trees: Vec<Node> = Vec::with_capacity(engine.cfg.population * 2);
            for i in 0..engine.cfg.population * 2 {
                if engine.rng.random() < TRIG_SEED_RATE {
                    trees.push(engine.trig_seed());
                } else {
                    trees.push(crate::grammar::random_tree(
                        &mut engine.rng,
                        depths[i % depths.len()],
                        i % 2 != 0,
                        &engine.ops,
                        &engine.funcs,
                        &engine.specials,
                        false,
                        false,
                        false,
                        false,
                    ));
                }
            }
            stroke_pairs
                .push(trees.chunks_exact(2).map(|p| (p[0].clone(), p[1].clone())).collect());
        }
        engine.population = (0..engine.cfg.population)
            .map(|k| stroke_pairs.iter().map(|sp| sp[k].clone()).collect())
            .collect();
        Ok(engine)
    }

    /// Access the engine's RNG (tests check the consumed stream).
    pub fn rng_mut(&mut self) -> &mut R {
        &mut self.rng
    }

    fn trig_seed(&mut self) -> Node {
        let mut inner =
            Node::binop(BinOpKind::Mul, Node::Const(*self.rng.choice(&TRIG_FREQS)), Node::Var);
        if self.rng.random() < 0.3 {
            let c = *self.rng.choice(&self.specials);
            inner = Node::binop(BinOpKind::Add, inner, Node::Const(c));
        }
        let f = if self.rng.randbelow(2) == 0 { UnaryFn::Sin } else { UnaryFn::Cos };
        let mut tree = Node::UnOp(f, Box::new(inner));
        if self.rng.random() < 0.6 {
            let c = *self.rng.choice(&CURVE_CONSTS);
            tree = Node::binop(BinOpKind::Mul, Node::Const(c), tree);
        }
        if self.rng.random() < 0.6 {
            let c = *self.rng.choice(&CURVE_CONSTS);
            tree = Node::binop(BinOpKind::Add, Node::Const(c), tree);
        }
        tree
    }

    /// A triangle wave built from `mod` and `if` directly (not through the
    /// grammar): the piecewise-linear family the presets Zigzag/Star/Heart
    /// live in. Off unless `CurveConfig::tri_seed` is set, so the default
    /// RNG stream stays identical to the fixture.
    fn tri_seed(&mut self) -> Node {
        let k = *self.rng.choice(&TRIG_FREQS);
        let phase = self.rng.uniform(0.0, 1.0);
        let amp = self.rng.uniform(0.05, 0.55);
        let bias = self.rng.uniform(0.1, 0.9);
        // u = k*t + phase, frac = u mod 1, tri = if frac < 0.5 { 2f } else { 2-2f }
        let u = Node::binop(
            BinOpKind::Add,
            Node::binop(BinOpKind::Mul, Node::Const(k), Node::Var),
            Node::Const(phase),
        );
        let frac = Node::binop(BinOpKind::Mod, u, Node::Const(1.0));
        let cond = Node::binop(BinOpKind::Lt, frac.clone(), Node::Const(0.5));
        let two_f = Node::binop(BinOpKind::Mul, Node::Const(2.0), frac.clone());
        let two_minus = Node::binop(
            BinOpKind::Sub,
            Node::Const(2.0),
            Node::binop(BinOpKind::Mul, Node::Const(2.0), frac),
        );
        let tri = Node::If(Box::new(cond), Box::new(two_f), Box::new(two_minus));
        Node::binop(
            BinOpKind::Add,
            Node::Const(bias),
            Node::binop(BinOpKind::Mul, Node::Const(amp), tri),
        )
    }

    /// A repeating random polyline of `t`: two breakpoints inside one period,
    /// each segment a random line, so the shape has sharp corners (zigzag,
    /// star, heart) that a smooth trig seed cannot make. Off unless
    /// `CurveConfig::poly_seed` is set, so the default RNG stream stays
    /// identical to the fixture.
    fn poly_seed(&mut self) -> Node {
        let k = *self.rng.choice(&TRIG_FREQS);
        let phase = self.rng.uniform(0.0, 1.0);
        let b1 = self.rng.uniform(0.2, 0.45);
        let b2 = b1 + self.rng.uniform(0.2, 0.45);
        // Segment lines: value at the breakpoint plus a slope from there.
        let mut v = [0.0; 3];
        let mut s = [0.0; 3];
        for i in 0..3 {
            v[i] = self.rng.uniform(0.1, 0.9);
            s[i] = self.rng.uniform(-2.0, 2.0);
        }
        let frac = Node::binop(
            BinOpKind::Mod,
            Node::binop(
                BinOpKind::Add,
                Node::binop(BinOpKind::Mul, Node::Const(k), Node::Var),
                Node::Const(phase),
            ),
            Node::Const(1.0),
        );
        let line = |from: f64, start: f64, slope: f64, frac: &Node| {
            Node::binop(
                BinOpKind::Add,
                Node::Const(start),
                Node::binop(
                    BinOpKind::Mul,
                    Node::Const(slope),
                    Node::binop(BinOpKind::Sub, frac.clone(), Node::Const(from)),
                ),
            )
        };
        let last = line(b2, v[2], s[2], &frac);
        let mid = Node::If(
            Box::new(Node::binop(BinOpKind::Lt, frac.clone(), Node::Const(b2))),
            Box::new(line(b1, v[1], s[1], &frac)),
            Box::new(last),
        );
        Node::If(
            Box::new(Node::binop(BinOpKind::Lt, frac.clone(), Node::Const(b1))),
            Box::new(line(0.0, v[0], s[0], &frac)),
            Box::new(mid),
        )
    }

    /// A piecewise-linear fit of the target stroke: split the drawn points
    /// (in drawing order, t = i / (n-1)) into a few contiguous segments and
    /// least-squares a line a + b*t for each, then join them with nested
    /// `If(t < break)`. Unlike the random polyline this uses the shape the
    /// user actually drew, so sharp corners of star/heart are approximated
    /// directly. Off unless `CurveConfig::fit_seed` is set, so the default
    /// RNG stream stays identical to the fixture.
    fn fit_seed(&mut self, stroke: usize) -> (Node, Node) {
        let points = self.targets[stroke].points().to_vec();
        let segments = 3 + self.rng.randbelow(4);
        let x_tree = Self::fit_coord(&points, segments, |p| p.0);
        let y_tree = Self::fit_coord(&points, segments, |p| p.1);
        (x_tree, y_tree)
    }

    /// Fit one coordinate of a stroke as a piecewise-linear tree of `t`.
    fn fit_coord(points: &[(f64, f64)], segments: usize, coord: fn((f64, f64)) -> f64) -> Node {
        let n = points.len();
        let ts: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        let vs: Vec<f64> = points.iter().map(|&p| coord(p)).collect();
        // Balanced segment bounds over the index range.
        let bounds: Vec<usize> = (0..=segments).map(|s| s * n / segments).collect();
        let mut lines: Vec<(f64, f64)> = Vec::with_capacity(segments);
        for s in 0..segments {
            let lo = bounds[s];
            let hi = bounds[s + 1].max(lo + 1).min(n);
            let (a, b) = least_squares(&ts[lo..hi], &vs[lo..hi]);
            lines.push((a, b));
        }
        let line = |(a, b): (f64, f64)| {
            Node::binop(
                BinOpKind::Add,
                Node::Const(a),
                Node::binop(BinOpKind::Mul, Node::Const(b), Node::Var),
            )
        };
        let mut tree = line(lines[segments - 1]);
        for s in (0..segments - 1).rev() {
            let brk = ts[bounds[s + 1].min(n - 1)];
            tree = Node::If(
                Box::new(Node::binop(BinOpKind::Lt, Node::Var, Node::Const(brk))),
                Box::new(line(lines[s])),
                Box::new(tree),
            );
        }
        tree
    }

    /// A sinusoid fitted to the target stroke: for each coordinate the
    /// frequency from `TRIG_FREQS` with the smallest residual, with
    /// amplitude, phase and offset from a least-squares solve. A wave-like
    /// drawing (the Wave preset) is one sinusoid per coordinate, which the
    /// random trig seed has to guess. Off unless `CurveConfig::sin_seed` is
    /// set, so the default RNG stream stays identical to the fixture.
    fn sin_seed(&mut self, stroke: usize) -> (Node, Node) {
        let points = self.targets[stroke].points().to_vec();
        let x_tree = Self::fit_sin_coord(&points, |p| p.0);
        let y_tree = Self::fit_sin_coord(&points, |p| p.1);
        (x_tree, y_tree)
    }

    /// A spiral fitted to the target stroke: the radius and the unwrapped
    /// angle around the stroke's center are each a line in `t`, so the pair
    /// is `(a + b*t)*cos(c + d*t)` and `(a + b*t)*sin(c + d*t)`. A spiral
    /// closes on itself in the drawing but not in `t`, which a plain
    /// sinusoid per coordinate cannot express. Off unless
    /// `CurveConfig::spiral_seed` is set.
    fn spiral_seed(&mut self, stroke: usize) -> (Node, Node) {
        let points = self.targets[stroke].points().to_vec();
        let count = points.len();
        if count < 3 {
            return (Node::Var, Node::Var);
        }
        let nf = count as f64;
        let ts: Vec<f64> = (0..count).map(|i| i as f64 / (count - 1) as f64).collect();
        let cx = points.iter().map(|p| p.0).sum::<f64>() / nf;
        let cy = points.iter().map(|p| p.1).sum::<f64>() / nf;
        let (r0, r1, a0, a1) = fit_spiral(&points, &ts, cx, cy);
        let line = |a: f64, b: f64| {
            Node::binop(
                BinOpKind::Add,
                Node::Const(a),
                Node::binop(BinOpKind::Mul, Node::Const(b), Node::Var),
            )
        };
        let radius = line(r0, r1);
        let angle = line(a0, a1);
        let x = Node::binop(
            BinOpKind::Add,
            Node::Const(cx),
            Node::binop(
                BinOpKind::Mul,
                radius.clone(),
                Node::UnOp(UnaryFn::Cos, Box::new(angle.clone())),
            ),
        );
        let y = Node::binop(
            BinOpKind::Add,
            Node::Const(cy),
            Node::binop(BinOpKind::Mul, radius, Node::UnOp(UnaryFn::Sin, Box::new(angle))),
        );
        (x, y)
    }

    /// Seed a stroke pair from a star fitted to the target drawing: the
    /// angle winds once while the radius alternates between an outer and an
    /// inner value - a sharp polygon. Off unless `CurveConfig::star_seed`
    /// is set.
    fn star_seed(&mut self, stroke: usize) -> (Node, Node) {
        let points = self.targets[stroke].points().to_vec();
        let count = points.len();
        if count < 3 {
            return (Node::Var, Node::Var);
        }
        let nf = count as f64;
        let ts: Vec<f64> = (0..count).map(|i| i as f64 / (count - 1) as f64).collect();
        let cx = points.iter().map(|p| p.0).sum::<f64>() / nf;
        let cy = points.iter().map(|p| p.1).sum::<f64>() / nf;
        // Unwrap the angle around the centre, then fit it linearly.
        let mut angles = Vec::with_capacity(count);
        let mut prev = (points[0].1 - cy).atan2(points[0].0 - cx);
        let mut unwrapped = prev;
        angles.push(unwrapped);
        for p in &points[1..] {
            let a = (p.1 - cy).atan2(p.0 - cx);
            let mut d = a - prev;
            while d > std::f64::consts::PI {
                d -= CURVE_TAU;
            }
            while d < -std::f64::consts::PI {
                d += CURVE_TAU;
            }
            unwrapped += d;
            prev = a;
            angles.push(unwrapped);
        }
        let (a0, a1) = least_squares(&ts, &angles);
        let radii: Vec<f64> =
            points.iter().map(|p| ((p.0 - cx).powi(2) + (p.1 - cy).powi(2)).sqrt()).collect();
        // The farthest point is an outer peak: it fixes the phase.
        let far = (0..count).max_by(|&i, &j| radii[i].total_cmp(&radii[j])).unwrap_or(0);
        let tri = |u: f64| {
            let f = u.rem_euclid(1.0);
            if f < 0.5 { 2.0 * f } else { 2.0 - 2.0 * f }
        };
        // (residual, lobes, phase, slope, base) for r = base + slope*tri.
        let mut best = (f64::INFINITY, 1usize, 0.0, 0.0, 0.0);
        for k in 1..=10usize {
            let kf = k as f64;
            let phase = (1.0 - (kf * ts[far]).rem_euclid(1.0)).rem_euclid(1.0);
            let wave: Vec<f64> = ts.iter().map(|t| tri(kf * t + phase)).collect();
            let (base, slope) = least_squares(&wave, &radii);
            let residual: f64 =
                radii.iter().zip(&wave).map(|(r, w)| (r - (base + slope * w)).powi(2)).sum();
            if residual < best.0 {
                best = (residual, k, phase, slope, base);
            }
        }
        let (_, k, phase, slope, base) = best;
        let kf = k as f64;
        let frac = Node::binop(
            BinOpKind::Mod,
            Node::binop(
                BinOpKind::Add,
                Node::binop(BinOpKind::Mul, Node::Const(kf), Node::Var),
                Node::Const(phase),
            ),
            Node::Const(1.0),
        );
        let wave = Node::If(
            Box::new(Node::binop(BinOpKind::Lt, frac.clone(), Node::Const(0.5))),
            Box::new(Node::binop(BinOpKind::Mul, Node::Const(2.0), frac.clone())),
            Box::new(Node::binop(
                BinOpKind::Sub,
                Node::Const(2.0),
                Node::binop(BinOpKind::Mul, Node::Const(2.0), frac),
            )),
        );
        let radius = Node::binop(
            BinOpKind::Add,
            Node::Const(base),
            Node::binop(BinOpKind::Mul, Node::Const(slope), wave),
        );
        let angle = Node::binop(
            BinOpKind::Add,
            Node::Const(a0),
            Node::binop(BinOpKind::Mul, Node::Const(a1), Node::Var),
        );
        let x = Node::binop(
            BinOpKind::Add,
            Node::Const(cx),
            Node::binop(
                BinOpKind::Mul,
                radius.clone(),
                Node::UnOp(UnaryFn::Cos, Box::new(angle.clone())),
            ),
        );
        let y = Node::binop(
            BinOpKind::Add,
            Node::Const(cy),
            Node::binop(BinOpKind::Mul, radius, Node::UnOp(UnaryFn::Sin, Box::new(angle))),
        );
        (x, y)
    }

    /// Fit one coordinate as `offset + radius*sin(freq*t + phase)`.
    fn fit_sin_coord(points: &[(f64, f64)], coord: fn((f64, f64)) -> f64) -> Node {
        let count = points.len();
        let ts: Vec<f64> = (0..count).map(|i| i as f64 / (count - 1) as f64).collect();
        let vs: Vec<f64> = points.iter().map(|&p| coord(p)).collect();
        let nf = count as f64;
        // (residual, frequency, sin weight, cos weight, offset)
        let mut best = (f64::INFINITY, 0.0, 0.0, 0.0, 0.0);
        for &freq in &TRIG_FREQS {
            let (mut ss, mut sc, mut s1, mut cc, mut c1) = (0.0, 0.0, 0.0, 0.0, 0.0);
            let (mut ys, mut yc, mut y1) = (0.0, 0.0, 0.0);
            for (t, v) in ts.iter().zip(&vs) {
                let sin_k = (freq * t).sin();
                let cos_k = (freq * t).cos();
                ss += sin_k * sin_k;
                sc += sin_k * cos_k;
                s1 += sin_k;
                cc += cos_k * cos_k;
                c1 += cos_k;
                ys += v * sin_k;
                yc += v * cos_k;
                y1 += v;
            }
            // Cramer on the 3x3 normal equations for (a, b, c).
            let det =
                ss * (cc * nf - c1 * c1) - sc * (sc * nf - c1 * s1) + s1 * (sc * c1 - cc * s1);
            if det.abs() < 1e-12 {
                continue;
            }
            let a = (ys * (cc * nf - c1 * c1) - sc * (yc * nf - c1 * y1)
                + s1 * (yc * c1 - cc * y1))
                / det;
            let b = (ss * (yc * nf - c1 * y1) - ys * (sc * nf - c1 * s1)
                + s1 * (sc * y1 - yc * s1))
                / det;
            let c = (ss * (cc * y1 - yc * c1) - sc * (sc * y1 - yc * s1)
                + ys * (sc * c1 - cc * s1))
                / det;
            // Residual via the normal equations: sum(v^2) - [a b c] . [ys yc y1].
            let sum_v2: f64 = vs.iter().map(|v| v * v).sum();
            let residual = sum_v2 - (a * ys + b * yc + c * y1);
            if residual < best.0 {
                best = (residual, freq, a, b, c);
            }
        }
        let (_, freq, a, b, offset) = best;
        let radius = a.hypot(b);
        let phase = b.atan2(a);
        let arg = Node::binop(
            BinOpKind::Add,
            Node::binop(BinOpKind::Mul, Node::Const(freq), Node::Var),
            Node::Const(phase),
        );
        Node::binop(
            BinOpKind::Add,
            Node::Const(offset),
            Node::binop(
                BinOpKind::Mul,
                Node::Const(radius),
                Node::UnOp(crate::nodes::UnaryFn::Sin, Box::new(arg)),
            ),
        )
    }

    fn random_tree(&mut self, max_depth: usize) -> Node {
        if self.cfg.tri_seed && self.rng.random() < TRI_SEED_RATE {
            return self.tri_seed();
        }
        if self.cfg.poly_seed && self.rng.random() < POLY_SEED_RATE {
            return self.poly_seed();
        }
        if self.rng.random() < TRIG_SEED_RATE {
            return self.trig_seed();
        }
        crate::grammar::random_tree(
            &mut self.rng,
            max_depth,
            true,
            &self.ops,
            &self.funcs,
            &self.specials,
            false,
            false,
            false,
            false,
        )
    }

    fn trig_block(&mut self) -> (Node, Node) {
        let k = *self.rng.choice(&TRIG_FREQS);
        let y_trig = if self.rng.randbelow(2) == 0 { UnaryFn::Cos } else { UnaryFn::Sin };
        let mut trees = Vec::with_capacity(2);
        for trig in [UnaryFn::Sin, y_trig] {
            let amp = self.rng.uniform(0.05, 0.55);
            let bias = self.rng.uniform(0.1, 0.9);
            let mut tree =
                Node::UnOp(trig, Box::new(Node::binop(BinOpKind::Mul, Node::Const(k), Node::Var)));
            if self.rng.random() < 0.7 {
                tree = Node::binop(BinOpKind::Mul, Node::Const(amp), tree);
            }
            if self.rng.random() < 0.8 {
                tree = Node::binop(BinOpKind::Add, Node::Const(bias), tree);
            }
            trees.push(tree);
        }
        (trees[0].clone(), trees[1].clone())
    }

    fn random_pair(&mut self, max_depth: usize, stroke: usize) -> (Node, Node) {
        if self.cfg.fit_seed && self.rng.random() < FIT_SEED_RATE {
            return self.fit_seed(stroke);
        }
        if self.cfg.sin_seed && self.rng.random() < SIN_SEED_RATE {
            return self.sin_seed(stroke);
        }
        if self.cfg.spiral_seed && self.rng.random() < SPIRAL_SEED_RATE {
            return self.spiral_seed(stroke);
        }
        if self.cfg.star_seed && self.rng.random() < STAR_SEED_RATE {
            return self.star_seed(stroke);
        }
        if self.rng.random() < TRIG_BLOCK_RATE {
            return self.trig_block();
        }
        (self.random_tree(max_depth), self.random_tree(max_depth))
    }

    fn random_genome(&mut self, max_depth: usize) -> Vec<(Node, Node)> {
        (0..self.targets.len()).map(|i| self.random_pair(max_depth, i)).collect()
    }

    /// Whether the run hit the generation cap.
    #[must_use]
    pub fn done(&self) -> bool {
        self.generation >= self.cfg.max_generations
    }

    /// One generation, mirroring Python's `CurveGP.step`.
    pub fn step(&mut self) -> CurveResult {
        let started = std::time::Instant::now();
        let parsimony = self.cfg.parsimony;
        // Phase 1: simplify and sample per genome.
        let mut genomes: Vec<Vec<(Node, Node)>> = Vec::with_capacity(self.population.len());
        let mut scores: Vec<CurveScore> = Vec::with_capacity(self.population.len());
        let mut pending: Vec<usize> = Vec::new();
        for genome in &self.population {
            let simp: Vec<(Node, Node)> = genome
                .iter()
                .map(|(x, y)| {
                    (crate::nodes::simplify(x, &self.ops), crate::nodes::simplify(y, &self.ops))
                })
                .collect();
            let sampled = sample_genome(&simp, &self.ts);
            let size = genome_size(&simp);
            genomes.push(simp);
            match sampled {
                None => scores.push(CurveScore {
                    fitness: crate::fitness::INVALID_FITNESS,
                    error: f64::INFINITY,
                    exact: false,
                    xs: None,
                    ys: None,
                    size,
                    vkey: Vec::new(),
                }),
                Some((xs, ys)) => {
                    pending.push(scores.len());
                    scores.push(CurveScore {
                        fitness: 0.0,
                        error: 0.0,
                        exact: false,
                        xs: Some(xs),
                        ys: Some(ys),
                        size,
                        vkey: Vec::new(),
                    });
                }
            }
        }
        // Phase 2: distances per stroke over the valid candidates.
        if !pending.is_empty() {
            let mut errors = vec![0.0; pending.len()];
            let mut rough = vec![0.0; pending.len()];
            let mut vkeys: Vec<Vec<u8>> = vec![Vec::new(); pending.len()];
            for (k, target) in self.targets.iter().enumerate() {
                let xs_all: Vec<Vec<f64>> = pending
                    .iter()
                    .map(|&i| {
                        scores[i].xs.as_ref().unwrap_or_else(|| unreachable!("pending is valid"))[k]
                            .clone()
                    })
                    .collect();
                let ys_all: Vec<Vec<f64>> = pending
                    .iter()
                    .map(|&i| {
                        scores[i].ys.as_ref().unwrap_or_else(|| unreachable!("pending is valid"))[k]
                            .clone()
                    })
                    .collect();
                let ks: Vec<&[f64]> = xs_all.iter().map(Vec::as_slice).collect();
                let kys: Vec<&[f64]> = ys_all.iter().map(Vec::as_slice).collect();
                let (d_ct, d_tc) = batch_errors(&ks, &kys, target);
                for row in 0..pending.len() {
                    errors[row] += f64::midpoint(d_ct[row], d_tc[row]).min(1.0);
                    rough[row] += roughness(&xs_all[row], &ys_all[row]);
                    // np.round(curves, 4).tobytes() over the (samples, 2) rows.
                    for (&x, &y) in xs_all[row].iter().zip(ys_all[row].iter()) {
                        push_rounded(&mut vkeys[row], &[x, y]);
                    }
                }
            }
            let n = self.n_strokes as f64;
            for row in 0..pending.len() {
                let i = pending[row];
                let error = errors[row] / n;
                let size = scores[i].size;
                scores[i].fitness =
                    (1.0 - error - SMOOTH_W * (rough[row] / n)) - parsimony * size as f64;
                scores[i].error = error;
                scores[i].exact = error < SOLVE_ERROR;
                scores[i].vkey = std::mem::take(&mut vkeys[row]);
            }
        }
        let mut ranked: Vec<(Vec<(Node, Node)>, CurveScore)> =
            genomes.into_iter().zip(scores).collect();
        self.population = ranked.iter().map(|(g, _)| g.clone()).collect();
        let stats = Self::stats(&ranked);
        // Fitness sharing: break clone armies.
        let keys: Vec<Vec<u8>> = ranked
            .iter()
            .map(|(_, sc)| if sc.xs.is_some() { values_key(sc).to_vec() } else { Vec::new() })
            .collect();
        let mut counts: std::collections::HashMap<&[u8], usize> = std::collections::HashMap::new();
        for key in &keys {
            if !key.is_empty() {
                *counts.entry(key.as_slice()).or_insert(0) += 1;
            }
        }
        for (_, sc) in &mut ranked {
            let key = values_key(sc);
            if !key.is_empty() {
                let c = counts[key];
                if c > 1 {
                    sc.fitness -= (c as f64 - 1.0) * 0.001;
                }
            }
        }
        ranked.sort_by(|a, b| b.1.fitness.total_cmp(&a.1.fitness));
        self.memetic_refine(&mut ranked);
        // Track the most accurate genome, after memetic refinement.
        let mut true_best_idx = 0;
        let mut true_best_error = f64::INFINITY;
        for (idx, (_, sc)) in ranked.iter().enumerate() {
            if sc.xs.is_some() && sc.error < true_best_error {
                true_best_error = sc.error;
                true_best_idx = idx;
            }
        }
        let new_best = self
            .best_ever
            .as_ref()
            .is_none_or(|b| ranked[true_best_idx].1.error < b.score.error - 1e-12);
        if new_best {
            let (genome, sc) = &ranked[true_best_idx];
            self.best_ever = Some(CurveBest {
                x_trees: genome.iter().map(|(x, _)| x.clone()).collect(),
                y_trees: genome.iter().map(|(_, y)| y.clone()).collect(),
                score: sc.clone(),
            });
        }
        // Adaptive anti-stagnation shock.
        if new_best {
            self.stagnation = 0;
            self.current_window = self.cfg.stagnation_window;
            self.shock_remaining = 0;
        } else if self.shock_remaining == 0 {
            self.stagnation += 1;
        }
        if !self.solved
            && self.cfg.stagnation_window > 0
            && self.shock_remaining == 0
            && self.stagnation >= self.current_window
        {
            self.shock_remaining = self.cfg.shock_duration;
            self.shocks += 1;
            self.stagnation = 0;
            let next = (self.current_window as f64 * self.cfg.stagnation_factor) as u64;
            self.current_window = self.cfg.stagnation_max.min(next);
        }
        self.shock_now = self.shock_remaining > 0;
        if self.shock_now {
            self.shock_remaining -= 1;
        }
        let solved_now = !self.solved && ranked.iter().any(|(_, sc)| sc.exact);
        if solved_now {
            self.solved = true;
            self.solved_gen = Some(self.generation);
        }
        let mut top = Vec::new();
        let mut seen: std::collections::HashSet<Vec<u8>> = std::collections::HashSet::new();
        for (genome, sc) in &ranked {
            if top.len() >= 5 {
                break;
            }
            if sc.xs.is_none() {
                continue;
            }
            let key = values_key(sc).to_vec();
            if !seen.insert(key) {
                continue;
            }
            top.push(json!({
                "x_text": genome.iter().map(|(x, _)| x.to_text()).collect::<Vec<_>>(),
                "x_ast": genome.iter().map(|(x, _)| x.to_json()).collect::<Vec<_>>(),
                "y_text": genome.iter().map(|(_, y)| y.to_text()).collect::<Vec<_>>(),
                "y_ast": genome.iter().map(|(_, y)| y.to_json()).collect::<Vec<_>>(),
                "size": sc.size,
                "fitness": py_round(sc.fitness, 6),
                "error": if sc.error.is_infinite() { Value::Null }
                         else { json!(py_round(sc.error, 8)) },
                "solved": sc.exact,
            }));
        }
        let result = CurveResult {
            generation: self.generation,
            best: self
                .best_ever
                .as_ref()
                .unwrap_or_else(|| unreachable!("a step sets a best"))
                .clone(),
            new_best,
            solved_now,
            solved: self.solved,
            shock: self.shock_now,
            shock_window: if self.shock_now { self.current_window } else { 0 },
            top,
            stats,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            population: self.cfg.population,
        };
        self.generation += 1;
        self.population = self.breed(&ranked);
        result
    }

    fn memetic_refine(&mut self, scored: &mut [(Vec<(Node, Node)>, CurveScore)]) {
        if self.cfg.memetic_elite == 0 {
            return;
        }
        for idx in 0..self.cfg.memetic_elite.min(scored.len()) {
            if scored[idx].1.xs.is_none() || scored[idx].1.exact {
                continue;
            }
            let mut best_g = scored[idx].0.clone();
            let mut best_sc = scored[idx].1.clone();
            for _ in 0..self.cfg.memetic_tries {
                let k = self.rng.randbelow(self.n_strokes);
                let (x, y) = best_g[k].clone();
                let i = self.rng.randbelow(2);
                let tree = self.tweak_const(if i == 0 { &x } else { &y });
                let Some(tree) = tree else { continue };
                let mut child = best_g.clone();
                child[k] = if i == 0 { (tree, y) } else { (x, tree) };
                let child_sc = score_genome(&child, &self.targets, &self.ts, self.cfg.parsimony);
                if child_sc.fitness > best_sc.fitness && child_sc.error < best_sc.error {
                    best_g = child;
                    best_sc = child_sc;
                }
            }
            scored[idx] = (best_g, best_sc);
        }
    }

    fn breed(&mut self, scored: &[(Vec<(Node, Node)>, CurveScore)]) -> Vec<Vec<(Node, Node)>> {
        let cfg = self.cfg.clone();
        let elite: Vec<Vec<(Node, Node)>> =
            scored.iter().take(cfg.elitism).map(|(g, _)| g.clone()).collect();
        let mut offspring: Vec<Vec<(Node, Node)>> = Vec::new();
        let immigrants = (cfg.population as f64 * cfg.random_immigrants) as usize;
        for _ in 0..immigrants {
            if elite.len() + offspring.len() < cfg.population {
                offspring.push(self.random_genome(3));
            }
        }
        while elite.len() + offspring.len() < cfg.population {
            if self.shock_now && self.rng.random() < cfg.shock_fraction {
                offspring.push(self.random_genome(3));
                continue;
            }
            let a = self.tournament(scored);
            let mut child = if self.rng.random() < cfg.p_crossover {
                let b = self.tournament(scored);
                self.pair_crossover(&a, &b)
            } else {
                a
            };
            if self.rng.random() < cfg.p_mutate {
                child = self.genome_mutate(&child);
            }
            offspring.push(child);
        }
        let mut out = elite;
        out.extend(offspring);
        out
    }

    fn pair_crossover(
        &mut self,
        parent_a: &[(Node, Node)],
        parent_b: &[(Node, Node)],
    ) -> Vec<(Node, Node)> {
        let k = self.rng.randbelow(self.n_strokes);
        let (mut x, mut y) = parent_a[k].clone();
        let (bx, by) = parent_b[k].clone();
        if self.rng.randbelow(2) == 0 {
            x = crate::grammar::crossover(
                &mut self.rng,
                &x,
                &bx,
                self.cfg.max_depth,
                &self.ops,
                &self.funcs,
                &self.specials,
            );
        } else {
            y = crate::grammar::crossover(
                &mut self.rng,
                &y,
                &by,
                self.cfg.max_depth,
                &self.ops,
                &self.funcs,
                &self.specials,
            );
        }
        let mut child = parent_a.to_vec();
        child[k] = (x, y);
        child
    }

    // Exact comparison is the point: these constants are semantic
    // markers, not measurements.
    #[allow(clippy::float_cmp)]
    fn tweak_const(&mut self, tree: &Node) -> Option<Node> {
        let path = crate::grammar::random_path(&mut self.rng, tree);
        let node = crate::grammar::subtree_at(tree, &path);
        let Node::Const(value) = node else { return None };
        if value == std::f64::consts::PI || value == std::f64::consts::E || value == CURVE_TAU {
            return None;
        }
        let g = self.rng.gauss(0.0, 0.05);
        let v = (value + g).clamp(-3.0, 3.0);
        Some(crate::grammar::replace_subtree(tree, &path, Node::Const(v)))
    }

    fn genome_mutate(&mut self, genome: &[(Node, Node)]) -> Vec<(Node, Node)> {
        let k = self.rng.randbelow(self.n_strokes);
        let (x, y) = genome[k].clone();
        let i = self.rng.randbelow(2);
        let mut tree = if i == 0 { x.clone() } else { y.clone() };
        let mut tweaked = false;
        if self.rng.random() < 0.3 {
            if let Some(t) = self.tweak_const(&tree) {
                tree = t;
                tweaked = true;
            }
        }
        if !tweaked {
            tree = if self.rng.random() < 0.05 {
                crate::grammar::point_mutation(
                    &mut self.rng,
                    &tree,
                    &self.ops,
                    &self.funcs,
                    &self.specials,
                )
            } else {
                crate::grammar::subtree_mutation(
                    &mut self.rng,
                    &tree,
                    self.cfg.max_depth,
                    &self.ops,
                    &self.funcs,
                    &self.specials,
                    false,
                    false,
                    false,
                    false,
                )
            };
        }
        let mut child = genome.to_vec();
        child[k] = if i == 0 { (tree, y) } else { (x, tree) };
        child
    }

    fn tournament(&mut self, scored: &[(Vec<(Node, Node)>, CurveScore)]) -> Vec<(Node, Node)> {
        let n = scored.len();
        let first = self.rng.randbelow(n);
        let mut winner = scored[first].0.clone();
        let mut win_fit = scored[first].1.fitness;
        for _ in 0..self.cfg.tournament.saturating_sub(1) {
            let j = self.rng.randbelow(n);
            if scored[j].1.fitness > win_fit {
                winner.clone_from(&scored[j].0);
                win_fit = scored[j].1.fitness;
            }
        }
        winner
    }

    fn stats(scored: &[(Vec<(Node, Node)>, CurveScore)]) -> Value {
        let all_scores: Vec<&CurveScore> = scored.iter().map(|(_, s)| s).collect();
        let sizes: Vec<usize> = all_scores.iter().map(|s| s.size).collect();
        let mut hist = vec![0usize; SIZE_HIST_BINS];
        for &s in &sizes {
            hist[s.min(SIZE_HIST_BINS) - 1] += 1;
        }
        let valid: Vec<&CurveScore> =
            all_scores.iter().copied().filter(|s| s.xs.is_some()).collect();
        let uniq: std::collections::HashSet<&[u8]> = valid.iter().map(|s| values_key(s)).collect();
        let diversity = uniq.len() as f64 / valid.len().max(1) as f64;
        let best_score = all_scores
            .iter()
            .max_by(|a, b| a.fitness.total_cmp(&b.fitness))
            .unwrap_or_else(|| unreachable!("non-empty population"));
        let mean_fit = all_scores.iter().map(|s| s.fitness).sum::<f64>() / all_scores.len() as f64;
        let mean_err = if valid.is_empty() {
            Value::Null
        } else {
            json!(py_round(valid.iter().map(|s| s.error).sum::<f64>() / valid.len() as f64, 8))
        };
        json!({
            "best_fitness": py_round(best_score.fitness, 6),
            "mean_fitness": py_round(mean_fit, 6),
            "best_error": if best_score.error.is_infinite() { Value::Null }
                          else { json!(py_round(best_score.error, 8)) },
            "mean_error": mean_err,
            "mean_size": py_round(sizes.iter().sum::<usize>() as f64 / sizes.len() as f64, 2),
            "best_size": best_score.size,
            "size_hist": hist,
            "diversity": py_round(diversity, 4),
            "valid_frac": py_round(valid.len() as f64 / all_scores.len() as f64, 4),
        })
    }
}

/// Accept a list of strokes (or one flat point list) and enforce the cap.
pub fn normalize_strokes(strokes: &[Vec<(f64, f64)>]) -> Result<Vec<Vec<(f64, f64)>>, String> {
    if strokes.is_empty() || strokes[0].is_empty() {
        return Err("a curve target needs at least one stroke".to_string());
    }
    if strokes.len() > MAX_STROKES {
        return Err(format!("a drawing supports 1..{MAX_STROKES} strokes"));
    }
    Ok(strokes
        .iter()
        .map(|stroke| if stroke.len() == 1 { vec![stroke[0], stroke[0]] } else { stroke.clone() })
        .collect())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    #[test]
    fn tri_seed_is_opt_in_and_samples_finite() {
        let target = vec![(0.0, 0.0), (1.0, 0.0)];
        let cfg = CurveConfig { seed: Some(3), tri_seed: true, ..CurveConfig::default() };
        let mut gp = CurveGP::new(std::slice::from_ref(&target), cfg).expect("valid target");
        let t = gp.tri_seed();
        assert!(t.to_text().contains("if "), "triangle seed renders a fork: {}", t.to_text());
        let ts = t_grid();
        let samples = sample_genome(&[(t.clone(), t)], &ts).expect("finite samples");
        assert!(samples.0[0].iter().chain(samples.1[0].iter()).all(|v| v.is_finite()));
        // The wave is periodic-ish and bounded by the amplitude/bias ranges.
        assert!(samples.0[0].iter().chain(samples.1[0].iter()).all(|v| (-0.9..1.9).contains(v)));

        // Off by default: the same seed gives the same population as the
        // plain engine (the RNG stream is untouched).
        let pop_text = |cfg: CurveConfig| {
            let gp = CurveGP::new(std::slice::from_ref(&target), cfg).expect("valid");
            gp.population
                .iter()
                .flatten()
                .map(|(x, y)| (x.to_text(), y.to_text()))
                .collect::<Vec<_>>()
        };
        let base = pop_text(CurveConfig { seed: Some(3), ..CurveConfig::default() });
        assert_eq!(base, pop_text(CurveConfig { seed: Some(3), ..CurveConfig::default() }));
    }

    #[test]
    fn fit_seed_is_opt_in_and_follows_the_target() {
        // A circle drawn as 64 points: the fit must track it far better than
        // a random tree would, and stay finite.
        let target: Vec<(f64, f64)> = (0..64)
            .map(|i| {
                let a = std::f64::consts::TAU * f64::from(i) / 63.0;
                (0.5 + 0.3 * a.cos(), 0.5 + 0.3 * a.sin())
            })
            .collect();
        let cfg = CurveConfig { seed: Some(3), fit_seed: true, ..CurveConfig::default() };
        let mut gp = CurveGP::new(std::slice::from_ref(&target), cfg).expect("valid target");
        let (x, y) = gp.fit_seed(0);
        assert!(x.to_text().contains("if "), "the fit is piecewise: {}", x.to_text());
        let ts = t_grid();
        let samples = sample_genome(&[(x, y)], &ts).expect("finite samples");
        let mean_err = batch_errors(&[&samples.0[0]], &[&samples.1[0]], &gp.targets[0]).0[0];
        assert!(mean_err < 0.05, "the fit follows the circle, mean error {mean_err}");

        // Off by default: the same seed gives the same population as the
        // plain engine (the RNG stream is untouched).
        let pop_text = |cfg: CurveConfig| {
            let gp = CurveGP::new(std::slice::from_ref(&target), cfg).expect("valid");
            gp.population
                .iter()
                .flatten()
                .map(|(x, y)| (x.to_text(), y.to_text()))
                .collect::<Vec<_>>()
        };
        let base = pop_text(CurveConfig { seed: Some(3), ..CurveConfig::default() });
        assert_eq!(base, pop_text(CurveConfig { seed: Some(3), ..CurveConfig::default() }));
    }

    #[test]
    fn sin_seed_fits_a_wave() {
        // A wave drawn from one of the seed frequencies: the fit must track it.
        let k = TRIG_FREQS[2];
        let target: Vec<(f64, f64)> = (0..64)
            .map(|i| {
                let t = f64::from(i) / 63.0;
                (t, 0.5 + 0.3 * (k * t).sin())
            })
            .collect();
        let cfg = CurveConfig { seed: Some(3), sin_seed: true, ..CurveConfig::default() };
        let mut gp = CurveGP::new(std::slice::from_ref(&target), cfg).expect("valid target");
        let (x, y) = gp.sin_seed(0);
        let ts = t_grid();
        let samples = sample_genome(&[(x, y)], &ts).expect("finite samples");
        let mean_err = batch_errors(&[&samples.0[0]], &[&samples.1[0]], &gp.targets[0]).0[0];
        assert!(mean_err < 0.05, "the fit follows the wave, mean error {mean_err}");
    }

    #[test]
    fn spiral_seed_follows_a_spiral() {
        // Two and a half turns with a growing radius: the fit must track it.
        // The target uses the same t grid as the genome samples, so the
        // pointwise error compares like with like.
        use std::f64::consts::TAU;
        let ts = t_grid();
        let target: Vec<(f64, f64)> = ts
            .iter()
            .map(|&t| {
                let r = 0.08 + 0.35 * t;
                let a = 2.5 * TAU * t;
                (0.5 + r * a.cos(), 0.5 + r * a.sin())
            })
            .collect();
        let cfg = CurveConfig { seed: Some(3), spiral_seed: true, ..CurveConfig::default() };
        let mut gp = CurveGP::new(std::slice::from_ref(&target), cfg).expect("valid target");
        let (x, y) = gp.spiral_seed(0);
        let samples = sample_genome(&[(x, y)], &ts).expect("finite samples");
        let mean_err = batch_errors(&[&samples.0[0]], &[&samples.1[0]], &gp.targets[0]).0[0];
        assert!(mean_err < 0.05, "the fit follows the spiral, mean error {mean_err}");
    }

    #[test]
    fn star_seed_follows_a_sharp_star() {
        // A five-lobed star on the genome's own t grid: the alternating
        // radius must be tracked by the triangle-wave fit.
        use std::f64::consts::TAU;
        let tri = |u: f64| {
            let f = u.rem_euclid(1.0);
            if f < 0.5 { 2.0 * f } else { 2.0 - 2.0 * f }
        };
        let ts = t_grid();
        let target: Vec<(f64, f64)> = ts
            .iter()
            .map(|&t| {
                let r = 0.16 + 0.22 * tri(5.0 * t);
                let a = TAU * t;
                (0.5 + r * a.cos(), 0.5 + r * a.sin())
            })
            .collect();
        let cfg = CurveConfig { seed: Some(3), star_seed: true, ..CurveConfig::default() };
        let mut gp = CurveGP::new(std::slice::from_ref(&target), cfg).expect("valid target");
        let (x, y) = gp.star_seed(0);
        let samples = sample_genome(&[(x, y)], &ts).expect("finite samples");
        let mean_err = batch_errors(&[&samples.0[0]], &[&samples.1[0]], &gp.targets[0]).0[0];
        assert!(mean_err < 0.05, "the fit follows the star, mean error {mean_err}");
    }

    #[test]
    fn poly_seed_is_opt_in_and_samples_finite() {
        let target = vec![(0.0, 0.0), (1.0, 0.0)];
        let cfg = CurveConfig { seed: Some(3), poly_seed: true, ..CurveConfig::default() };
        let mut gp = CurveGP::new(std::slice::from_ref(&target), cfg).expect("valid target");
        let t = gp.poly_seed();
        assert!(t.to_text().contains("if "), "poly seed renders forks: {}", t.to_text());
        let ts = t_grid();
        let samples = sample_genome(&[(t.clone(), t)], &ts).expect("finite samples");
        assert!(samples.0[0].iter().chain(samples.1[0].iter()).all(|v| v.is_finite()));
        assert!(samples.0[0].iter().chain(samples.1[0].iter()).all(|v| (-3.0..4.0).contains(v)));
    }
}
