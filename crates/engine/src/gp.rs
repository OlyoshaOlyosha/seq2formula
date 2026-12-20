//! Genetic-programming search engine.
//!
//! Ported from `engine/gp.py`. Classic GP: a population of formula trees,
//! tournament selection, subtree crossover, subtree/point mutation,
//! elitism. One [`GPEngine::step`] is one generation, so the server can
//! pace the search (pause / step / generations per second) and stream a
//! result per generation to the dashboard.
//!
//! After the first exact hit the engine keeps evolving: parsimony keeps
//! shrinking the formula, which is how the hall of fame finds "the
//! shortest correct answer". The server decides when to stop.
//!
//! Scoring (simplify + fitness) is the hot loop and runs on `rayon`;
//! everything that draws from the RNG stays sequential, so a run is
//! reproducible from its seed.

use std::ops::Deref;
use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
use serde_json::{Value, json};

use crate::fitness::{INVALID_FITNESS, Score, py_sum, score_candidate, score_function};
use crate::grammar::special_value;
use crate::grammar::{
    BINARY_OPS, Rng, StdRng, crossover, ensure_grammar, initial_population, point_mutation,
    random_tree, shrink_mutation, subtree_mutation,
};
use crate::nodes::{BinOpKind, Node, UnaryFn, simplify};

/// Curiosity gallery: "almost correct" (mean error below) but comically
/// overbuilt (size at least) formulas, deduped by the values they produce.
pub const CURIOSITY_MAX_ERROR: f64 = 0.2;
pub const CURIOSITY_MIN_SIZE: usize = 8;
pub const CURIOSITY_CAP: usize = 200;

/// After the first exact hit the run keeps evolving this many generations
/// with a much stronger parsimony weight.
pub const SHRINK_GENERATIONS: u64 = 120;
pub const SHRINK_PARSIMONY: f64 = 0.02;

/// Size histogram bins: 1..19 exact sizes, 20+ lumped together.
pub const SIZE_HIST_BINS: usize = 20;

/// Anti-stagnation ("shock") defaults - see `GPConfig`.
pub const STAGNATION_WINDOW: u64 = 30;
pub const SHOCK_FRACTION: f64 = 0.25;
pub const SHOCK_DURATION: u64 = 10;
pub const STAGNATION_MAX: u64 = 120;
pub const STAGNATION_FACTOR: f64 = 1.2;

/// Target function for a functional run: the sampled `x` values and the
/// target's value at each of them.
#[derive(Debug, Clone)]
pub struct FnTarget {
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
}

/// Parent selection scheme.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Selection {
    /// Fitness tournament (the classic).
    #[default]
    Tournament,
    /// Lexicase: filter the pool on one randomly ordered test case at a
    /// time, keeping the best (or within epsilon of the best).
    Lexicase,
}

/// Engine configuration (mirrors Python's `GPConfig`).
#[allow(clippy::struct_excessive_bools)] // independent feature switches
#[derive(Debug, Clone)]
pub struct GPConfig {
    pub population: usize,
    pub max_depth: usize,
    pub tournament: usize,
    pub p_crossover: f64,
    pub p_mutate: f64,
    pub elitism: usize,
    pub parsimony: f64,
    pub max_generations: u64,
    pub seed: Option<u64>,
    /// Parent selection: tournament (classic) or lexicase.
    pub selection: Selection,
    /// Epsilon-lexicase tolerance, in per-term error units; 0 = plain
    /// lexicase.
    pub epsilon: f64,
    /// Portfolio migration period in generations; 0 = no migration.
    pub migration_interval: u64,
    /// `None` = all `BINARY_OPS`.
    pub allowed_ops: Option<Vec<crate::nodes::BinOpKind>>,
    /// `None` = all functions; `Some(vec![])` = functions disabled.
    pub allowed_funcs: Option<Vec<UnaryFn>>,
    /// `None` = π and e; `Some(vec![])` = no specials.
    pub allowed_consts: Option<Vec<String>>,
    pub shrink_generations: u64,
    pub shrink_parsimony: f64,
    pub stagnation_window: u64,
    pub shock_fraction: f64,
    pub shock_duration: u64,
    pub stagnation_max: u64,
    pub stagnation_factor: f64,
    pub random_immigrants: f64,
    /// Enable the `prev` terminal (grammar v3 recurrence). Off by default.
    pub recurrence: bool,
    /// Allow a compound constant side on `^` (`(expr)^k`). Off by default.
    pub expr_base: bool,
    /// Allow Binet-style conjugate pairs of powers. Off by default.
    pub binet: bool,
    /// Allow sums over k = 1..n (`Σ` chip). Off by default.
    pub sum: bool,
    /// Charge extra parsimony for long decimal constants, so the search
    /// prefers round numbers and named constants. Off by default.
    pub round_consts: bool,
    /// Functional mode: fit this target function (sampled `x` and its
    /// values) instead of the sequence. Off by default.
    pub functional: Option<FnTarget>,
    /// Scale mutation up and crossover down while the search stagnates.
    /// Off by default: the parity fixture pins the base rates.
    pub adaptive_rates: bool,
    /// Keep an archive of the best individual per (size, error) niche and
    /// re-inject its elites into the offspring. Off by default.
    pub map_elites: bool,
    /// Smallest formula size a candidate may have; 0 = no minimum. Trees
    /// outside the bounds are never solutions and never parents.
    pub min_size: usize,
    /// Largest formula size a candidate may have; 0 = no maximum.
    pub max_size: usize,
}

impl Default for GPConfig {
    fn default() -> Self {
        Self {
            population: 500,
            max_depth: 6,
            tournament: 3,
            p_crossover: 1.0,
            p_mutate: 0.25,
            elitism: 2,
            parsimony: 0.003,
            max_generations: 10_000,
            seed: None,
            selection: Selection::Tournament,
            epsilon: 0.0,
            migration_interval: 0,
            allowed_ops: None,
            allowed_funcs: Some(Vec::new()),
            allowed_consts: Some(Vec::new()),
            shrink_generations: SHRINK_GENERATIONS,
            shrink_parsimony: SHRINK_PARSIMONY,
            stagnation_window: STAGNATION_WINDOW,
            shock_fraction: SHOCK_FRACTION,
            shock_duration: SHOCK_DURATION,
            stagnation_max: STAGNATION_MAX,
            stagnation_factor: STAGNATION_FACTOR,
            random_immigrants: 0.02,
            recurrence: false,
            expr_base: false,
            binet: false,
            sum: false,
            round_consts: false,
            functional: None,
            adaptive_rates: false,
            map_elites: false,
            min_size: 0,
            max_size: 0,
        }
    }
}

/// The best formula seen so far, with its score.
#[derive(Debug, Clone)]
pub struct Best {
    pub node: Node,
    pub score: Score,
}

impl Best {
    /// The JSON the dashboard reads (mirrors Python's `Best.payload`).
    #[must_use]
    pub fn payload(&self) -> Value {
        json!({
            "text": self.node.to_text(),
            "ast": self.node.to_json(),
            "size": self.score.size,
            "fitness": py_round(self.score.fitness, 6),
            "error": if self.score.error.is_infinite() { Value::Null }
                     else { json!(py_round(self.score.error, 8)) },
            "exact": self.score.exact,
            "values": match &self.score.values {
                None => Value::Null,
                Some(values) => json!(values.iter().map(|v| py_round(*v, 6)).collect::<Vec<_>>()),
            },
            "errors": match &self.score.errors {
                None => Value::Null,
                Some(errors) => json!(errors.iter().map(|e| py_round(*e, 6)).collect::<Vec<_>>()),
            },
        })
    }
}

/// One node of a formula's genealogy: a tree that existed in some
/// generation, with the trees it was bred from.
#[derive(Debug)]
pub struct Lineage {
    pub generation: u64,
    pub text: String,
    pub ast: Node,
    pub parents: Vec<Arc<Lineage>>,
}

/// Limits for the streamed lineage tree: a deep chain would flood the UI.
pub const MAX_LINEAGE_NODES: usize = 40;
/// Depth limit for the streamed lineage tree.
pub const MAX_LINEAGE_DEPTH: usize = 12;

impl Drop for Lineage {
    /// Unlink the parents iteratively: a child holds its ancestors, so a
    /// long run builds a chain thousands deep, and the default recursive
    /// drop would overflow the stack (seen as a tokio worker crash).
    fn drop(&mut self) {
        let mut stack: Vec<Arc<Lineage>> = std::mem::take(&mut self.parents);
        while let Some(arc) = stack.pop() {
            if let Ok(mut inner) = Arc::try_unwrap(arc) {
                stack.extend(std::mem::take(&mut inner.parents));
            }
        }
    }
}

impl Lineage {
    /// The JSON tree the dashboard draws (bounded by [`MAX_LINEAGE_NODES`]
    /// and [`MAX_LINEAGE_DEPTH`], newest node first).
    #[must_use]
    pub fn to_json(&self) -> Value {
        fn walk(node: &Lineage, depth: usize, left: &mut usize) -> Value {
            *left = left.saturating_sub(1);
            let mut parents: Vec<Value> = Vec::new();
            if depth < MAX_LINEAGE_DEPTH {
                for p in &node.parents {
                    if *left == 0 {
                        break;
                    }
                    parents.push(walk(p, depth + 1, left));
                }
            }
            json!({ "gen": node.generation, "text": node.text, "ast": node.ast.to_json(),
                    "parents": parents })
        }
        let mut left = MAX_LINEAGE_NODES;
        walk(self, 0, &mut left)
    }
}

/// One generation's result, streamed to the dashboard.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct GenerationResult {
    /// the generation index (JSON key `gen`)
    pub generation: u64,
    pub best: Best,
    pub new_best: bool,
    pub solved_now: bool,
    pub solved: bool,
    pub shock: bool,
    pub shock_window: u64,
    pub top: Vec<Value>,
    pub stats: Value,
    pub elapsed_ms: f64,
    pub population: usize,
    /// Genealogy of the best formula (JSON tree, bounded); not part of
    /// [`Self::payload`] so the parity fixtures stay untouched.
    pub lineage: Value,
}

impl GenerationResult {
    /// The WebSocket payload (mirrors Python's `GenerationResult.payload`).
    #[must_use]
    pub fn payload(&self) -> Value {
        json!({
            "type": "gen",
            "gen": self.generation,
            "population": self.population,
            "best": self.best.payload(),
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

/// Python's `round(x, ndigits)` (round-half-to-even on the binary value).
/// Rust's `f64::round` is half-away-from-zero, so format+parse instead -
/// Rust's formatter does correct rounding with ties-to-even.
#[must_use]
pub fn py_round(value: f64, digits: usize) -> f64 {
    if !value.is_finite() {
        return value;
    }
    format!("{value:.digits$}").parse().unwrap_or(value)
}

/// The GP search over one sequence.
// Two feature flags (`recur`, `expr_base`) plus run state is fine.
#[allow(clippy::struct_excessive_bools)]
pub struct GPEngine<R: Rng> {
    pub seq: Vec<f64>,
    pub cfg: GPConfig,
    pub ops: Vec<crate::nodes::BinOpKind>,
    pub funcs: Vec<UnaryFn>,
    pub specials: Vec<f64>,
    /// `prev` terminal enabled (grammar v3 recurrence).
    pub recur: bool,
    /// Compound constant side on `^` allowed (`(expr)^k`).
    pub expr_base: bool,
    /// Binet-style conjugate pairs of powers allowed.
    pub binet: bool,
    /// Sum over k = 1..n allowed (`Σ` chip).
    pub sum: bool,
    /// Extra parsimony for long decimal constants.
    pub round_consts: bool,
    /// Functional mode target, if any.
    pub functional: Option<FnTarget>,
    pub rng: R,
    pub generation: u64,
    pub population: Vec<Node>,
    /// Genealogy of each individual in `population`, index-aligned with it.
    pub lin_pop: Vec<Arc<Lineage>>,
    /// Genealogy of the best formula seen so far.
    pub best_lineage: Option<Arc<Lineage>>,
    pub best_ever: Option<Best>,
    pub shortest_exact: Option<Best>,
    pub solved: bool,
    pub solved_gen: Option<u64>,
    exact_pool: Vec<(Node, Score)>,
    pub stagnation: u64,
    pub shocks: u64,
    shock_now: bool,
    current_window: u64,
    shock_remaining: u64,
    /// Generations since the last new best, used by `adaptive_rates`.
    stagnation_run: u64,
    /// keyed by the rounded values produced
    pub curiosities: Vec<(Vec<f64>, Best, u64)>,
    /// Phase timings of the last step in milliseconds: score, stats,
    /// share, sort, post, breed. A measurement aid for the examples; not
    /// part of the streamed payload.
    pub timings: Vec<(&'static str, f64)>,
    /// MAP-Elites archive (niche -> best) when `cfg.map_elites` is on.
    pub archive: std::collections::HashMap<(u64, u64), Best>,
}

/// Python-tuple-compatible key for rounded values: `-0.0` equals `0.0`,
/// while a NaN key never equals anything (the callers count each one on its
/// own, as a Python set or Counter does).
fn value_key(values: &[f64]) -> Option<Vec<u64>> {
    if values.iter().any(|x| x.is_nan()) {
        return None;
    }
    Some(values.iter().map(|x| if *x == 0.0 { 0 } else { x.to_bits() }).collect())
}

/// Record one phase's duration and restart the clock.
fn mark(timings: &mut Vec<(&'static str, f64)>, name: &'static str, since: &mut Instant) {
    timings.push((name, since.elapsed().as_secs_f64() * 1000.0));
    *since = Instant::now();
}

impl GPEngine<StdRng> {
    /// An engine with the fast production RNG.
    #[must_use]
    pub fn new(seq: Vec<f64>, config: GPConfig) -> Self {
        let seed = config.seed.unwrap_or(0);
        Self::with_rng(seq, config, StdRng::new(seed.wrapping_add(0x9E37_79B9)))
    }
}

impl<R: Rng> GPEngine<R> {
    /// An engine over an explicit RNG (the parity tests use [`crate::grammar::PyRng`]).
    pub fn with_rng(seq: Vec<f64>, cfg: GPConfig, mut rng: R) -> Self {
        let ops: Vec<_> = cfg.allowed_ops.clone().unwrap_or_else(|| BINARY_OPS.to_vec());
        let funcs: Vec<_> = cfg.allowed_funcs.clone().unwrap_or_else(|| UnaryFn::ALL.to_vec());
        let const_tokens: Vec<String> =
            cfg.allowed_consts.clone().unwrap_or_else(|| vec!["pi".to_string(), "e".to_string()]);
        let specials: Vec<f64> = const_tokens.iter().filter_map(|t| special_value(t)).collect();
        let recur = cfg.recurrence;
        let expr_base = cfg.expr_base;
        let binet = cfg.binet;
        let sum = cfg.sum;
        let round_consts = cfg.round_consts;
        let functional = cfg.functional.clone();
        let population = initial_population(
            &mut rng,
            cfg.population,
            cfg.max_depth,
            &ops,
            &funcs,
            &specials,
            recur,
            expr_base,
            binet,
            sum,
        );
        let lin_pop: Vec<Arc<Lineage>> = population
            .iter()
            .map(|n| {
                Arc::new(Lineage {
                    generation: 0,
                    text: n.to_text(),
                    ast: n.clone(),
                    parents: Vec::new(),
                })
            })
            .collect();
        let current_window = cfg.stagnation_window;
        Self {
            seq,
            cfg,
            ops,
            funcs,
            specials,
            recur,
            expr_base,
            binet,
            sum,
            round_consts,
            functional,
            rng,
            generation: 0,
            population,
            lin_pop,
            best_lineage: None,
            best_ever: None,
            shortest_exact: None,
            solved: false,
            solved_gen: None,
            exact_pool: Vec::new(),
            stagnation: 0,
            shocks: 0,
            shock_now: false,
            current_window,
            shock_remaining: 0,
            stagnation_run: 0,
            curiosities: Vec::new(),
            timings: Vec::new(),
            archive: std::collections::HashMap::new(),
        }
    }

    /// True when the run has no reason to continue: out of budget, or
    /// solved and the shrink phase is over.
    #[must_use]
    pub fn done(&self) -> bool {
        if self.generation >= self.cfg.max_generations {
            return true;
        }
        self.solved && self.generation - self.solved_gen.unwrap_or(0) >= self.cfg.shrink_generations
    }

    /// Run one generation and return its streamed result.
    pub fn step(&mut self) -> GenerationResult {
        let started = Instant::now();
        let mut phase = started;
        self.timings.clear();
        let parsimony = if self.solved { self.cfg.shrink_parsimony } else { self.cfg.parsimony };
        let round_consts = self.round_consts;
        let seq = &self.seq;
        let ops = &self.ops;
        let functional = self.functional.as_ref();
        // Scoring (simplify + evaluate + error) is independent per tree:
        // the parallel hot loop. Collected in order, so the result is
        // identical to the sequential version.
        let mut scored: Vec<(Node, Score)> = self
            .population
            .par_iter()
            .map(|node| {
                let simplified = simplify(node, ops);
                let mut score = if let Some(target) = functional {
                    score_function(&simplified, &target.xs, &target.ys, parsimony)
                } else {
                    score_candidate(&simplified, seq, parsimony)
                };
                if round_consts {
                    score.fitness -= parsimony * simplified.fraction_penalty();
                }
                (simplified, score)
            })
            .collect();
        mark(&mut self.timings, "score", &mut phase);

        // Hard size bounds: a candidate outside them is neither a solution
        // nor a parent, and it never becomes the displayed best.
        let (min_size, max_size) = (self.cfg.min_size, self.cfg.max_size);
        let in_bounds: Vec<bool> = scored
            .iter()
            .map(|(_, sc)| sc.size >= min_size && (max_size == 0 || sc.size <= max_size))
            .collect();
        // Kept for display: the top list still shows a blocked formula with
        // its real fitness, so a narrow bound does not empty it.
        let orig_fitness: Vec<f64> = scored.iter().map(|(_, sc)| sc.fitness).collect();
        if in_bounds.iter().any(|ok| !ok) {
            for ((_, sc), ok) in scored.iter_mut().zip(&in_bounds) {
                if !ok {
                    sc.fitness = INVALID_FITNESS;
                    sc.exact = false;
                }
            }
        }

        // One rounded key per individual, reused by the stats and by the
        // clone grouping below (rounding is the expensive part of both).
        let keys: Vec<Option<Vec<u64>>> = scored
            .iter()
            .map(|(_, sc)| {
                sc.values
                    .as_ref()
                    .and_then(|v| value_key(&v.iter().map(|x| py_round(*x, 4)).collect::<Vec<_>>()))
            })
            .collect();

        // Stats come from the raw scores: the winner-take-all override
        // below would plunge the dashboard's mean fitness to -1.
        let stats = Self::stats(&scored, &keys);

        if self.solved {
            // Winner-take-all shrink: almost-correct trees must not
            // outrank exact ones.
            for (_, sc) in &mut scored {
                if !sc.exact {
                    sc.fitness = INVALID_FITNESS;
                }
            }
        }

        // Most accurate formula (lowest error), for display.
        let mut true_best_error = f64::INFINITY;
        let mut true_best_node = scored[0].0.clone();
        let mut true_best_score = scored[0].1.clone();
        let mut true_best_idx = 0;
        for (i, (node, sc)) in scored.iter().enumerate() {
            if in_bounds[i] && sc.values.is_some() && sc.error < true_best_error {
                true_best_error = sc.error;
                true_best_node = node.clone();
                true_best_score = sc.clone();
                true_best_idx = i;
            }
        }
        let new_best =
            self.best_ever.as_ref().is_none_or(|b| true_best_score.error < b.score.error - 1e-12);
        if new_best {
            self.best_lineage = Some(Arc::clone(&self.lin_pop[true_best_idx]));
            self.best_ever = Some(Best { node: true_best_node, score: true_best_score });
        }
        mark(&mut self.timings, "stats", &mut phase);

        // Fitness sharing: penalize clones after determining new_best.
        if !self.solved {
            // Group by value, like Python's Counter over rounded tuples;
            // the key keeps its semantics (-0.0 == 0.0, NaN never matches).
            let mut groups: std::collections::HashMap<&[u64], usize> =
                std::collections::HashMap::new();
            for key in keys.iter().flatten() {
                *groups.entry(key).or_insert(0) += 1;
            }
            for ((_, sc), key) in scored.iter_mut().zip(&keys) {
                if let Some(key) = key {
                    if let Some(count) = groups.get(key.as_slice()) {
                        if *count > 1 {
                            sc.fitness -= (*count - 1) as f64 * 0.001;
                        }
                    }
                }
            }
            // Python's best_ever holds a REFERENCE to this same Score
            // object, so the clone penalty above is visible in its payload.
            // Mirror that: copy the penalized fitness back.
            if new_best {
                if let Some(best) = self.best_ever.as_mut() {
                    best.score.fitness = scored[true_best_idx].1.fitness;
                }
            }
        }

        mark(&mut self.timings, "share", &mut phase);

        // Sort exactly once, after all fitness modifications (stable, like
        // Python's sorted()). Genealogy travels with the score, so one
        // stable sort orders both.
        let mut paired: Vec<(Node, Score, Arc<Lineage>)> = scored
            .into_iter()
            .zip(self.lin_pop.iter().cloned())
            .map(|((n, s), l)| (n, s, l))
            .collect();
        paired.sort_by(|a, b| {
            b.1.fitness.partial_cmp(&a.1.fitness).unwrap_or(std::cmp::Ordering::Equal)
        });
        let lin_sorted: Vec<Arc<Lineage>> = paired.iter().map(|(_, _, l)| Arc::clone(l)).collect();
        let scored: Vec<(Node, Score)> = paired.into_iter().map(|(n, s, _)| (n, s)).collect();
        self.exact_pool = scored.iter().filter(|(_, sc)| sc.exact).cloned().collect();
        mark(&mut self.timings, "sort", &mut phase);
        if self.cfg.map_elites {
            self.update_archive(&scored);
        }

        // Adaptive rates: while no new best appears, push mutation up and
        // crossover down (exploration); a new best resets to the base rates.
        self.stagnation_run = if new_best { 0 } else { self.stagnation_run + 1 };

        // Anti-stagnation: adaptive shock.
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
            self.current_window = self
                .cfg
                .stagnation_max
                .min((self.current_window as f64 * self.cfg.stagnation_factor) as u64);
        }
        self.shock_now = self.shock_remaining > 0;
        if self.shock_now {
            self.shock_remaining -= 1;
        }

        // Solve detection scans the WHOLE population, not just the leader.
        let solved_now = !self.solved && scored.iter().any(|(_, sc)| sc.exact);
        if solved_now {
            self.solved = true;
            self.solved_gen = Some(self.generation);
        }
        for (node, sc) in &scored {
            if sc.exact && self.shortest_exact.as_ref().is_none_or(|s| sc.size < s.score.size) {
                self.shortest_exact = Some(Best { node: node.clone(), score: sc.clone() });
            }
        }

        self.collect_curiosities(&scored);

        // Top-10 by fitness, skipping invalid / shrink-overridden entries
        // and deduplicating by values.
        let mut top = Vec::new();
        let mut seen_values: Vec<Vec<f64>> = Vec::new();
        for (i, (node, sc)) in scored.iter().enumerate() {
            if top.len() >= 10 {
                break;
            }
            // A formula blocked by the size bounds is still shown (with its
            // real fitness): the top list is the dashboard's window into the
            // generation, and a narrow bound must not empty it.
            let blocked = !in_bounds[i];
            if sc.fitness == INVALID_FITNESS && !self.solved && !blocked {
                continue;
            }
            if self.solved && !sc.exact {
                continue;
            }
            if let Some(values) = &sc.values {
                let key: Vec<f64> = values.iter().map(|v| py_round(*v, 4)).collect();
                if seen_values.contains(&key) {
                    continue;
                }
                seen_values.push(key);
            }
            top.push(json!({
                "text": node.to_text(),
                "ast": node.to_json(),
                "fitness": py_round(if blocked { orig_fitness[i] } else { sc.fitness }, 6),
                "size": sc.size,
                "error": if sc.error.is_infinite() { Value::Null }
                         else { json!(py_round(sc.error, 8)) },
                "values": match &sc.values {
                    None => Value::Null,
                    Some(v) => json!(v.iter().map(|x| py_round(*x, 6)).collect::<Vec<_>>()),
                },
            }));
        }

        // The UI shows the historical best, so the displayed error does
        // not jump around when fitness sharing penalizes clones.
        let mut display_best = self
            .best_ever
            .clone()
            .unwrap_or_else(|| Best { node: scored[0].0.clone(), score: scored[0].1.clone() });
        if self.solved {
            if let Some(shortest) = &self.shortest_exact {
                display_best = shortest.clone();
            }
        }

        let result = GenerationResult {
            generation: self.generation,
            best: display_best,
            new_best,
            solved_now,
            solved: self.solved,
            shock: self.shock_now,
            shock_window: if self.shock_now { self.current_window } else { 0 },
            top,
            stats,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            population: self.cfg.population,
            lineage: self.best_lineage.as_ref().map_or(Value::Null, |l| l.to_json()),
        };
        mark(&mut self.timings, "post", &mut phase);
        let (population, lin_pop) = self.breed(&scored, &lin_sorted);
        mark(&mut self.timings, "breed", &mut phase);
        self.population = population;
        self.lin_pop = lin_pop;
        self.generation += 1;
        result
    }

    // -- breeding -------------------------------------------------------

    /// Replace the tail of the population (the youngest offspring) with
    /// `node`; used by portfolio migration to plant another island's best.
    pub fn inject(&mut self, node: Node) {
        let Some(i) = self.population.len().checked_sub(1) else {
            return;
        };
        let lineage = Arc::new(Lineage {
            generation: self.generation,
            text: node.to_text(),
            ast: node.clone(),
            parents: Vec::new(),
        });
        self.population[i] = node;
        self.lin_pop[i] = lineage;
    }

    /// Re-target the search at a changed grammar (the page's chips changed
    /// on Continue): repair every tree to the new operator set and drop
    /// the cached elites, which may hold tokens that are now disabled.
    /// `None` members mean the full set, exactly like `GPConfig`.
    #[allow(clippy::fn_params_excessive_bools)] // one bool per grammar chip
    pub fn set_grammar(
        &mut self,
        allowed_ops: Option<&[BinOpKind]>,
        allowed_funcs: Option<&[UnaryFn]>,
        allowed_consts: Option<&[String]>,
        recur: bool,
        expr_base: bool,
        binet: bool,
        sum: bool,
    ) {
        let ops: Vec<BinOpKind> =
            allowed_ops.map_or_else(|| BINARY_OPS.to_vec(), <[BinOpKind]>::to_vec);
        let funcs: Vec<UnaryFn> =
            allowed_funcs.map_or_else(|| UnaryFn::ALL.to_vec(), <[UnaryFn]>::to_vec);
        let const_tokens: Vec<String> = allowed_consts
            .map_or_else(|| vec!["pi".to_string(), "e".to_string()], <[String]>::to_vec);
        let specials: Vec<f64> = const_tokens.iter().filter_map(|t| special_value(t)).collect();
        let Self { population, rng, .. } = self;
        for node in population.iter_mut() {
            *node = ensure_grammar(node, rng, &ops, &funcs, recur, expr_base, sum);
        }
        self.ops = ops;
        self.funcs = funcs;
        self.specials = specials;
        self.recur = recur;
        self.expr_base = expr_base;
        self.binet = binet;
        self.sum = sum;
        self.exact_pool.clear();
    }

    /// MAP-Elites archive update: one niche per (size, error magnitude)
    /// cell keeps its fittest individual, so the archive remembers good
    /// solutions from regions the population has left behind.
    fn update_archive(&mut self, scored: &[(Node, Score)]) {
        const ARCHIVE_CAP: usize = 400;
        for (node, sc) in scored {
            if sc.values.is_none() || !sc.error.is_finite() {
                continue;
            }
            let size_bin = (sc.size.min(40) / 4) as u64;
            let err_bin = ((-sc.error.abs().max(1e-15).log10()).round() as i64).clamp(0, 14) as u64;
            let niche = (size_bin, err_bin);
            let better = self.archive.get(&niche).is_none_or(|b| sc.fitness > b.score.fitness);
            if better && (self.archive.contains_key(&niche) || self.archive.len() < ARCHIVE_CAP) {
                self.archive.insert(niche, Best { node: node.clone(), score: sc.clone() });
            }
        }
    }

    fn breed(
        &mut self,
        scored: &[(Node, Score)],
        lin: &[Arc<Lineage>],
    ) -> (Vec<Node>, Vec<Arc<Lineage>>) {
        let cfg = self.cfg.clone();
        // Adaptive rates: ramp from the base rates to more mutation and
        // less crossover as the stagnation run grows.
        let (p_crossover, p_mutate) = if cfg.adaptive_rates {
            let run = self.stagnation_run as f64;
            let window = (self.current_window.max(1)) as f64;
            let ramp = (run / window).min(1.0);
            ((cfg.p_crossover * (1.0 - 0.25 * ramp)), (cfg.p_mutate + 0.1 * ramp))
        } else {
            (cfg.p_crossover, cfg.p_mutate)
        };
        let elite: Vec<(Node, Arc<Lineage>)> = if self.solved {
            // Elites must stay exact: a short almost-correct tree could
            // outscore a long exact one and drag the population back.
            let mut exact = self.exact_pool.clone();
            exact.sort_by_key(|(_, sc)| sc.size);
            if exact.is_empty() {
                scored
                    .iter()
                    .zip(lin)
                    .take(cfg.elitism)
                    .map(|((n, _), l)| (n.clone(), Arc::clone(l)))
                    .collect()
            } else {
                // Exact-pool entries keep no genealogy; root them here.
                exact
                    .iter()
                    .take(cfg.elitism)
                    .map(|(n, _)| self.fresh_lineage(n.clone(), Vec::new()))
                    .collect()
            }
        } else {
            scored
                .iter()
                .zip(lin)
                .take(cfg.elitism)
                .map(|((n, _), l)| (n.clone(), Arc::clone(l)))
                .collect()
        };
        let mut offspring: Vec<(Node, Arc<Lineage>)> = Vec::new();
        // MAP-Elites: a few archive elites join the offspring, so niches
        // the population has drifted away from are not forgotten.
        if cfg.map_elites && !self.archive.is_empty() {
            let keys: Vec<(u64, u64)> = self.archive.keys().copied().collect();
            let count = keys.len().min(1);
            for _ in 0..count {
                if elite.len() + offspring.len() >= cfg.population {
                    break;
                }
                let key = keys[self.rng.randbelow(keys.len())];
                let node = match self.archive.get(&key) {
                    Some(best) => best.node.clone(),
                    None => continue,
                };
                let entry = self.fresh_lineage(node, Vec::new());
                offspring.push(entry);
            }
        }
        // Random immigrants: a constant trickle of fresh trees keeps
        // baseline diversity from collapsing into clones.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let immigrants = (cfg.population as f64 * cfg.random_immigrants) as usize;
        for _ in 0..immigrants {
            if elite.len() + offspring.len() < cfg.population {
                let child = random_tree(
                    &mut self.rng,
                    3,
                    true,
                    &self.ops,
                    &self.funcs,
                    &self.specials,
                    self.recur,
                    self.expr_base,
                    self.binet,
                    self.sum,
                );
                let entry = self.fresh_lineage(child, Vec::new());
                offspring.push(entry);
            }
        }
        while elite.len() + offspring.len() < cfg.population {
            if self.shock_now && self.rng.random() < cfg.shock_fraction {
                let child = random_tree(
                    &mut self.rng,
                    3,
                    true,
                    &self.ops,
                    &self.funcs,
                    &self.specials,
                    self.recur,
                    self.expr_base,
                    self.binet,
                    self.sum,
                );
                let entry = self.fresh_lineage(child, Vec::new());
                offspring.push(entry);
                continue;
            }
            let (a, a_lin) = self.tournament(scored, lin);
            let mut parents = vec![a_lin];
            let mut child = if self.rng.random() < p_crossover {
                let (b, b_lin) = self.tournament(scored, lin);
                parents.push(b_lin);
                crossover(
                    &mut self.rng,
                    &a,
                    &b,
                    cfg.max_depth,
                    &self.ops,
                    &self.funcs,
                    &self.specials,
                )
            } else {
                a
            };
            if self.solved {
                if self.rng.random() < 0.4 {
                    child = shrink_mutation(&mut self.rng, &child, &self.specials);
                }
                if self.rng.random() < p_mutate {
                    child = subtree_mutation(
                        &mut self.rng,
                        &child,
                        cfg.max_depth,
                        &self.ops,
                        &self.funcs,
                        &self.specials,
                        self.recur,
                        self.expr_base,
                        self.binet,
                        self.sum,
                    );
                }
            } else {
                if self.rng.random() < p_mutate {
                    child = subtree_mutation(
                        &mut self.rng,
                        &child,
                        cfg.max_depth,
                        &self.ops,
                        &self.funcs,
                        &self.specials,
                        self.recur,
                        self.expr_base,
                        self.binet,
                        self.sum,
                    );
                }
                if self.rng.random() < 0.05 {
                    child = point_mutation(
                        &mut self.rng,
                        &child,
                        &self.ops,
                        &self.funcs,
                        &self.specials,
                    );
                }
            }
            let entry = self.fresh_lineage(child, parents);
            offspring.push(entry);
        }
        let mut population: Vec<Node> = Vec::with_capacity(elite.len() + offspring.len());
        let mut lin_pop: Vec<Arc<Lineage>> = Vec::with_capacity(elite.len() + offspring.len());
        for (node, lin) in elite.into_iter().chain(offspring) {
            population.push(node);
            lin_pop.push(lin);
        }
        (population, lin_pop)
    }

    fn fresh_lineage(&self, node: Node, parents: Vec<Arc<Lineage>>) -> (Node, Arc<Lineage>) {
        let lin = Arc::new(Lineage {
            generation: self.generation,
            text: node.to_text(),
            ast: node.clone(),
            parents,
        });
        (node, lin)
    }

    fn tournament(
        &mut self,
        scored: &[(Node, Score)],
        lin: &[Arc<Lineage>],
    ) -> (Node, Arc<Lineage>) {
        if self.cfg.selection == Selection::Lexicase && !(self.solved && self.exact_pool.len() >= 2)
        {
            return self.lexicase(scored, lin);
        }
        // During shrink breed only within the exact pool: with two elites in
        // 500 trees a blind tournament never picks them.
        let exact =
            if self.solved && self.exact_pool.len() >= 2 { &self.exact_pool[..] } else { &[] };
        if !exact.is_empty() {
            let n = exact.len();
            let idx = self.rng.randbelow(n);
            let mut winner = (
                exact[idx].0.clone(),
                Arc::new(Lineage {
                    generation: self.generation,
                    text: exact[idx].0.to_text(),
                    ast: exact[idx].0.clone(),
                    parents: Vec::new(),
                }),
            );
            let mut win_fit = exact[idx].1.fitness;
            for _ in 0..self.cfg.tournament.saturating_sub(1) {
                let (node, sc) = &exact[self.rng.randbelow(n)];
                if sc.fitness > win_fit {
                    winner = (
                        node.clone(),
                        Arc::new(Lineage {
                            generation: self.generation,
                            text: node.to_text(),
                            ast: node.clone(),
                            parents: Vec::new(),
                        }),
                    );
                    win_fit = sc.fitness;
                }
            }
            return winner;
        }
        let n = scored.len();
        let idx = self.rng.randbelow(n);
        let mut winner = (scored[idx].0.clone(), Arc::clone(&lin[idx]));
        let mut win_fit = scored[idx].1.fitness;
        for _ in 0..self.cfg.tournament.saturating_sub(1) {
            let i = self.rng.randbelow(n);
            let (node, sc) = &scored[i];
            if sc.fitness > win_fit {
                winner = (node.clone(), Arc::clone(&lin[i]));
                win_fit = sc.fitness;
            }
        }
        winner
    }

    // -- statistics -----------------------------------------------------

    /// Lexicase selection: shuffle the test cases, then keep only the
    /// candidates with the best (or within `epsilon` of the best) error on
    /// one case at a time; a random survivor becomes the parent. A
    /// specialist on a single term survives instead of being averaged away.
    fn lexicase(&mut self, scored: &[(Node, Score)], lin: &[Arc<Lineage>]) -> (Node, Arc<Lineage>) {
        if scored.is_empty() {
            return (
                Node::Var,
                Arc::new(Lineage {
                    generation: self.generation,
                    text: Node::Var.to_text(),
                    ast: Node::Var,
                    parents: Vec::new(),
                }),
            );
        }
        let cases = self.seq.len().max(1);
        let mut order: Vec<usize> = (0..cases).collect();
        for i in (1..order.len()).rev() {
            let j = self.rng.randbelow(i + 1);
            order.swap(i, j);
        }
        let mut pool: Vec<usize> = (0..scored.len()).collect();
        for case in order {
            if pool.len() <= 1 {
                break;
            }
            let err = |i: usize| {
                scored[i]
                    .1
                    .errors
                    .as_ref()
                    .and_then(|e| e.get(case).copied())
                    .unwrap_or(f64::INFINITY)
            };
            let min = pool.iter().map(|&i| err(i)).fold(f64::INFINITY, f64::min);
            let bar = min + self.cfg.epsilon;
            pool.retain(|&i| err(i) <= bar);
        }
        let idx = pool[self.rng.randbelow(pool.len())];
        (scored[idx].0.clone(), Arc::clone(&lin[idx]))
    }

    fn stats(scored: &[(Node, Score)], keys: &[Option<Vec<u64>>]) -> Value {
        let all_scores: Vec<&Score> = scored.iter().map(|(_, s)| s).collect();
        let sizes: Vec<usize> = all_scores.iter().map(|s| s.size).collect();
        let mut hist = vec![0usize; SIZE_HIST_BINS];
        for s in &sizes {
            hist[(*s).min(SIZE_HIST_BINS) - 1] += 1;
        }
        let valid: Vec<&&Score> = all_scores.iter().filter(|s| s.values.is_some()).collect();
        // Denominator is the VALID count: shock trees are often invalid.
        // A hash set instead of a linear scan; a NaN key is its own entry.
        let mut distinct: std::collections::HashSet<&[u64]> = std::collections::HashSet::new();
        let mut nan_keys = 0usize;
        for ((_, sc), key) in scored.iter().zip(keys) {
            if sc.values.is_none() {
                continue;
            }
            match key {
                Some(key) => {
                    distinct.insert(key);
                }
                None => nan_keys += 1,
            }
        }
        let diversity = (distinct.len() + nan_keys) as f64 / valid.len().max(1) as f64;

        // max by fitness: the FIRST maximum wins, like Python's max
        let mut best_score = all_scores[0];
        for s in &all_scores {
            if s.fitness > best_score.fitness {
                best_score = s;
            }
        }

        let mean_error = if valid.is_empty() {
            Value::Null
        } else {
            let sum: f64 = py_sum(valid.iter().map(|s| s.error));
            json!(py_round(sum / valid.len() as f64, 8))
        };
        json!({
            "best_fitness": py_round(best_score.fitness, 6),
            "mean_fitness": py_round(py_sum(all_scores.iter().map(|s| s.fitness)) / all_scores.len() as f64, 6),
            "best_error": if best_score.error.is_infinite() { Value::Null }
                          else { json!(py_round(best_score.error, 8)) },
            "mean_error": mean_error,
            "mean_size": py_round(sizes.iter().sum::<usize>() as f64 / sizes.len() as f64, 2),
            "best_size": best_score.size,
            "size_hist": hist,
            "diversity": py_round(diversity, 4),
            "valid_frac": py_round(valid.len() as f64 / all_scores.len() as f64, 4),
        })
    }

    fn collect_curiosities(&mut self, scored: &[(Node, Score)]) {
        for (node, sc) in scored {
            if sc.values.is_none()
                || sc.exact
                || sc.error >= CURIOSITY_MAX_ERROR
                || sc.size < CURIOSITY_MIN_SIZE
            {
                continue;
            }
            let key: Vec<f64> = sc
                .values
                .as_ref()
                .map(|v| v.iter().map(|x| py_round(*x, 6)).collect())
                .unwrap_or_default();
            match self.curiosities.iter_mut().find(|(k, _, _)| *k == key) {
                Some((_, best, gen_no)) => {
                    if sc.size > best.score.size {
                        *best = Best { node: node.clone(), score: sc.clone() };
                        *gen_no = self.generation;
                    }
                }
                None => self.curiosities.push((
                    key,
                    Best { node: node.clone(), score: sc.clone() },
                    self.generation,
                )),
            }
        }
        if self.curiosities.len() > CURIOSITY_CAP {
            // Keep the most absurd (largest) ones.
            self.curiosities.sort_by_key(|(_, best, _)| std::cmp::Reverse(best.score.size));
            self.curiosities.truncate(CURIOSITY_CAP);
        }
    }

    /// The curiosity gallery rows (largest first).
    #[must_use]
    pub fn curiosity_payloads(&self, limit: usize) -> Vec<Value> {
        let mut entries = self.curiosities.clone();
        entries.sort_by_key(|(_, best, _)| std::cmp::Reverse(best.score.size));
        entries
            .iter()
            .take(limit)
            .map(|(_, best, gen_no)| json!({"formula": best.payload(), "gen": gen_no}))
            .collect()
    }
}

/// A portfolio of independent populations evolved in lockstep: every
/// logical generation steps each [`GPEngine`] once and the winning
/// population drives the streamed result. `K = 1` is exactly a plain
/// engine, so a portfolio run stays byte-identical to a single run.
pub struct Portfolio<R: Rng> {
    /// The populations, each with its own RNG stream.
    pub engines: Vec<GPEngine<R>>,
    /// Index of the winning population after the last step.
    pub winner: usize,
}

impl<R: Rng> Portfolio<R> {
    /// Re-target every population at a changed grammar (see
    /// `GPEngine::set_grammar`).
    #[allow(clippy::fn_params_excessive_bools)] // one bool per grammar chip
    pub fn set_grammar(
        &mut self,
        allowed_ops: Option<&[BinOpKind]>,
        allowed_funcs: Option<&[UnaryFn]>,
        allowed_consts: Option<&[String]>,
        recur: bool,
        expr_base: bool,
        binet: bool,
        sum: bool,
    ) {
        for engine in &mut self.engines {
            engine.set_grammar(
                allowed_ops,
                allowed_funcs,
                allowed_consts,
                recur,
                expr_base,
                binet,
                sum,
            );
        }
    }
}

impl Portfolio<StdRng> {
    /// `k` populations over the same sequence; population `i` gets its own
    /// seed derived from the run seed, so `k = 1` replays a plain run.
    #[must_use]
    pub fn new(seq: &[f64], cfg: &GPConfig, k: usize) -> Self {
        let base = cfg.seed.unwrap_or(0);
        let engines = (0..k.max(1))
            .map(|i| {
                let mut c = cfg.clone();
                c.seed = Some(base.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9)));
                GPEngine::new(seq.to_vec(), c)
            })
            .collect();
        Self { engines, winner: 0 }
    }
}

impl<R: Rng> Portfolio<R> {
    /// Rank of a population: a solved one always outranks an unsolved one,
    /// then the historical best fitness decides.
    fn rank(e: &GPEngine<R>) -> (bool, f64) {
        (e.solved, e.best_ever.as_ref().map_or(f64::NEG_INFINITY, |b| b.score.fitness))
    }

    /// Re-apply the formula size bounds to every population (a slider
    /// moved mid-run takes effect on resume or continue).
    pub fn set_size_bounds(&mut self, min_size: usize, max_size: usize) {
        for engine in &mut self.engines {
            engine.cfg.min_size = min_size;
            engine.cfg.max_size = max_size;
        }
    }

    /// Step every population once and return the winner's generation result.
    pub fn step(&mut self) -> GenerationResult {
        let mut results = Vec::with_capacity(self.engines.len());
        let mut winner = 0;
        let mut winner_rank = (false, f64::NEG_INFINITY);
        for (i, engine) in self.engines.iter_mut().enumerate() {
            results.push(engine.step());
            let rank = Self::rank(engine);
            let better = match (rank.0, winner_rank.0) {
                (true, false) => true,
                (false, true) => false,
                _ => rank.1 > winner_rank.1, // strict: ties keep the earliest
            };
            if better {
                winner_rank = rank;
                winner = i;
            }
        }
        self.winner = winner;
        let interval = self.engines[0].cfg.migration_interval;
        if interval > 0 && self.engines.len() > 1 && self.engines[0].generation % interval == 0 {
            let best: Vec<Option<Node>> =
                self.engines.iter().map(|e| e.best_ever.as_ref().map(|b| b.node.clone())).collect();
            let k = self.engines.len();
            for (i, node) in best.into_iter().enumerate() {
                if let Some(node) = node {
                    self.engines[(i + 1) % k].inject(node);
                }
            }
        }
        results.swap_remove(winner)
    }

    /// True when any population is done: the run has its answer or one
    /// population spent the budget.
    #[must_use]
    pub fn done(&self) -> bool {
        self.engines.iter().any(GPEngine::done)
    }

    /// Per-population best fitness and the winner, or `None` for `k = 1`
    /// so a plain run's payload stays byte-identical to the parity fixtures.
    #[must_use]
    pub fn portfolio_payload(&self) -> Option<Value> {
        if self.engines.len() <= 1 {
            return None;
        }
        Some(json!({
            "size": self.engines.len(),
            "winner": self.winner,
            "best_fitness": self.engines.iter()
                .map(|e| py_round(
                    e.best_ever.as_ref().map_or(f64::NEG_INFINITY, |b| b.score.fitness),
                    6,
                ))
                .collect::<Vec<_>>(),
        }))
    }
}

impl<R: Rng> Deref for Portfolio<R> {
    type Target = GPEngine<R>;

    fn deref(&self) -> &Self::Target {
        &self.engines[self.winner]
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    fn count_nodes(value: &Value) -> usize {
        let kids = value
            .get("parents")
            .and_then(Value::as_array)
            .map_or(0, |p| p.iter().map(count_nodes).sum::<usize>());
        1 + kids
    }

    fn check_links(node: &Lineage, current: u64) {
        assert!(node.generation < current, "child {current} not younger than its parent");
        for parent in &node.parents {
            check_links(parent, node.generation);
        }
    }

    /// Does the tree use `op` anywhere?
    fn uses(node: &Node, op: BinOpKind) -> bool {
        match node {
            Node::BinOp(o, l, r) => *o == op || uses(l, op) || uses(r, op),
            Node::UnOp(_, c) | Node::Neg(c) => uses(c, op),
            Node::If(c, a, b) => uses(c, op) || uses(a, op) || uses(b, op),
            _ => false,
        }
    }

    #[test]
    fn set_grammar_repairs_the_population() {
        // Start wide enough that the population surely holds mod and pow.
        let cfg = GPConfig {
            seed: Some(1),
            allowed_ops: Some(vec![BinOpKind::Add, BinOpKind::Mod, BinOpKind::Pow]),
            allowed_funcs: Some(Vec::new()),
            allowed_consts: Some(Vec::new()),
            ..GPConfig::default()
        };
        let seq = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut eng = GPEngine::new(seq.to_vec(), cfg);
        for _ in 0..3 {
            eng.step();
        }
        eng.set_grammar(Some(&[BinOpKind::Add]), Some(&[]), Some(&[]), false, false, false, false);
        assert!(
            eng.population.iter().all(|n| !uses(n, BinOpKind::Mod) && !uses(n, BinOpKind::Pow))
        );
    }

    fn synthetic(errs: Vec<f64>, fitness: f64, node: Node) -> (Node, Score) {
        let error = errs.iter().sum::<f64>() / errs.len() as f64;
        (
            node,
            Score {
                fitness,
                error,
                exact: false,
                values: Some(vec![0.0; errs.len()]),
                errors: Some(errs),
                size: 1,
            },
        )
    }

    #[test]
    fn lexicase_keeps_a_specialist_alive() {
        // The first candidate has the best mean error, the second is a
        // specialist on the second term: lexicase picks the specialist
        // whenever that term is filtered first, a mean-based tournament
        // almost never does.
        let cfg = GPConfig {
            population: 3,
            seed: Some(5),
            selection: Selection::Lexicase,
            ..GPConfig::default()
        };
        let mut eng = GPEngine::new(vec![1.0, 2.0], cfg);
        let scored = vec![
            synthetic(vec![0.001, 5.0], 10.0, Node::Var),
            synthetic(
                vec![0.002, 0.001],
                5.0,
                Node::binop(BinOpKind::Add, Node::Var, Node::Const(1.0)),
            ),
            synthetic(vec![9.0, 9.0], 1.0, Node::Const(9.0)),
        ];
        let lin: Vec<Arc<Lineage>> = scored
            .iter()
            .map(|(n, _)| {
                Arc::new(Lineage {
                    generation: 0,
                    text: n.to_text(),
                    ast: n.clone(),
                    parents: Vec::new(),
                })
            })
            .collect();
        let specialist = scored[1].0.to_text();
        let mut picked = 0;
        for _ in 0..100 {
            if eng.lexicase(&scored, &lin).0.to_text() == specialist {
                picked += 1;
            }
        }
        assert!(picked > 0, "a term specialist should be selectable");
    }

    #[test]
    fn portfolio_migration_plants_the_best() {
        let cfg = GPConfig {
            population: 30,
            seed: Some(2),
            migration_interval: 1,
            ..GPConfig::default()
        };
        let mut port = Portfolio::new(&[1.0, 2.0, 4.0, 8.0, 16.0], &cfg, 3);
        port.step();
        let donors: Vec<String> =
            port.engines.iter().map(|e| e.best_ever.as_ref().unwrap().node.to_text()).collect();
        for (i, donor) in donors.iter().enumerate() {
            let to = (i + 1) % 3;
            assert_eq!(port.engines[to].population.last().unwrap().to_text(), *donor);
        }
    }

    #[test]
    fn dropping_a_long_lineage_chain_does_not_recurse() {
        // A chain this deep overflows the stack with the default recursive
        // drop; the iterative Drop unlinks it on the heap.
        let mut head = Arc::new(Lineage {
            generation: 0,
            text: "n".to_string(),
            ast: Node::Var,
            parents: Vec::new(),
        });
        for generation in 1..200_000 {
            head = Arc::new(Lineage {
                generation,
                text: "n".to_string(),
                ast: Node::Var,
                parents: vec![head],
            });
        }
        drop(head);
    }

    #[test]
    fn size_bounds_block_trivial_solutions() {
        // The constant 5 exactly matches a constant target, but the
        // minimum size keeps it out: only a bigger formula may solve.
        let cfg = GPConfig {
            population: 60,
            seed: Some(1),
            min_size: 4,
            max_generations: 30,
            ..GPConfig::default()
        };
        let mut eng = GPEngine::new(vec![5.0; 5], cfg);
        for _ in 0..30 {
            eng.step();
        }
        assert!(eng.shortest_exact.as_ref().is_none_or(|b| b.score.size >= 4));
    }

    #[test]
    fn size_bounds_do_not_empty_the_top_list() {
        // Every tree is blocked by the bound, but the dashboard still
        // gets its window into the generation.
        let cfg = GPConfig { population: 40, seed: Some(1), min_size: 200, ..GPConfig::default() };
        let mut eng = GPEngine::new(vec![1.0, 2.0, 4.0, 8.0, 16.0], cfg);
        let result = eng.step();
        assert!(!result.top.is_empty(), "a blocked generation still lists its formulas");
    }

    #[test]
    fn max_size_caps_the_best_formula() {
        let cfg = GPConfig {
            population: 60,
            seed: Some(2),
            max_size: 5,
            max_generations: 20,
            ..GPConfig::default()
        };
        let mut eng = GPEngine::new(vec![1.0, 2.0, 4.0, 8.0, 16.0], cfg);
        for _ in 0..20 {
            eng.step();
        }
        let best = eng.best_ever.as_ref().expect("a best after 20 generations");
        assert!(best.score.size <= 5);
    }

    #[test]
    fn lineage_links_every_child_to_an_older_parent() {
        let cfg =
            GPConfig { population: 40, max_generations: 8, seed: Some(3), ..GPConfig::default() };
        let mut engine = GPEngine::new(vec![1.0, 2.0, 4.0, 8.0, 16.0], cfg);
        for _ in 0..8 {
            engine.step();
        }
        let best = engine.best_lineage.as_ref().expect("a best lineage after 8 generations");
        check_links(best, engine.generation);
        assert!(count_nodes(&best.to_json()) <= MAX_LINEAGE_NODES);
        // Every lineage entry is a formula that the engine rendered at some point.
        assert_ne!(best.text, "");
    }

    #[test]
    fn lineage_json_stays_bounded() {
        let mut node = Arc::new(Lineage {
            generation: 0,
            text: "n".to_string(),
            ast: Node::Var,
            parents: Vec::new(),
        });
        for g in 1..100 {
            node = Arc::new(Lineage {
                generation: g,
                text: format!("n + {g}"),
                ast: Node::binop(crate::nodes::BinOpKind::Add, Node::Var, Node::Const(g as f64)),
                parents: vec![Arc::clone(&node)],
            });
        }
        let json = node.to_json();
        assert!(count_nodes(&json) <= MAX_LINEAGE_NODES);
        // Depth is capped too: walk down and count the levels.
        let mut depth = 1;
        let mut cur = &json;
        while let Some(next) = cur.get("parents").and_then(Value::as_array).and_then(|p| p.first())
        {
            depth += 1;
            cur = next;
        }
        assert!(depth <= MAX_LINEAGE_DEPTH + 1);
    }

    fn strip_elapsed(mut payload: Value) -> Value {
        payload.as_object_mut().unwrap().remove("elapsed_ms");
        payload
    }

    #[test]
    fn recurrence_puzzle_is_solved_by_gp() {
        // t4-recur-chain: prev^2 + 1 -> 2, 5, 26, 677, 458330.
        let seq = vec![2.0, 5.0, 26.0, 677.0, 458_330.0];
        let mut solved = 0;
        for seed in 1..=9 {
            let cfg = GPConfig {
                population: 200,
                max_generations: 60,
                seed: Some(seed),
                recurrence: true,
                allowed_funcs: Some(vec![]),
                allowed_consts: Some(vec![]),
                ..GPConfig::default()
            };
            let mut eng = GPEngine::new(seq.clone(), cfg);
            while !eng.done() {
                eng.step();
            }
            if eng.solved {
                solved += 1;
            }
        }
        assert!(solved >= 1, "recurrence puzzle solved by {solved}/9 seeds");
    }

    #[test]
    fn portfolio_of_one_replays_the_plain_engine() {
        let seq = vec![1.0, 2.0, 4.0, 8.0];
        let cfg =
            GPConfig { population: 40, max_generations: 6, seed: Some(7), ..GPConfig::default() };
        let mut plain = GPEngine::new(seq.clone(), cfg.clone());
        let mut portfolio = Portfolio::new(&seq, &cfg, 1);
        assert_eq!(portfolio.engines.len(), 1);
        for _ in 0..6 {
            assert_eq!(
                strip_elapsed(plain.step().payload()),
                strip_elapsed(portfolio.step().payload()),
                "k=1 must be indistinguishable from a plain run"
            );
        }
        assert_eq!(portfolio.winner, 0);
        assert!(portfolio.portfolio_payload().is_none(), "k=1 adds no portfolio payload");
    }

    #[test]
    fn portfolio_runs_k_populations_and_the_winner_is_the_best() {
        let cfg =
            GPConfig { population: 30, max_generations: 5, seed: Some(11), ..GPConfig::default() };
        let mut portfolio = Portfolio::new(&[1.0, 2.0, 4.0, 8.0, 16.0], &cfg, 4);
        assert_eq!(portfolio.engines.len(), 4, "k populations run");
        for _ in 0..5 {
            portfolio.step();
        }
        let ranks: Vec<(bool, f64)> = portfolio.engines.iter().map(Portfolio::rank).collect();
        let win = ranks[portfolio.winner];
        for (i, rank) in ranks.iter().enumerate() {
            let beats = rank.0 && !win.0 || rank.0 == win.0 && rank.1 > win.1;
            assert!(!beats, "population {i} beats the winner");
        }
        let payload = portfolio.portfolio_payload().unwrap();
        assert_eq!(payload["size"], Value::from(4));
        assert_eq!(payload["winner"], Value::from(portfolio.winner));
    }

    #[test]
    fn portfolio_ties_go_to_the_earliest_population() {
        let seq = vec![1.0, 2.0, 4.0, 8.0];
        let cfg =
            GPConfig { population: 30, max_generations: 4, seed: Some(3), ..GPConfig::default() };
        // Two populations with the same seed evolve identically: a tie.
        let a = GPEngine::new(seq.clone(), cfg.clone());
        let b = GPEngine::new(seq, cfg);
        let mut portfolio = Portfolio { engines: vec![a, b], winner: 0 };
        for _ in 0..4 {
            portfolio.step();
        }
        assert_eq!(portfolio.winner, 0, "ties keep the earliest population");
    }

    #[test]
    fn functional_mode_finds_an_alternative_sin() {
        // Target sin(n) on [-3, 3] with `sin` unavailable: the search must
        // find another representation (it finds cos(pi/2 - n) shapes).
        let xs: Vec<f64> = (-12..=12).map(|i| f64::from(i) * 0.25).collect();
        let ys: Vec<f64> = xs.iter().map(|x| x.sin()).collect();
        let mut solved = 0;
        for seed in [1, 2, 7] {
            let cfg = GPConfig {
                seed: Some(seed),
                max_generations: 60,
                allowed_funcs: Some(vec![
                    UnaryFn::Cos,
                    UnaryFn::Sqrt,
                    UnaryFn::Abs,
                    UnaryFn::Floor,
                ]),
                allowed_consts: Some(vec!["pi".to_string()]),
                functional: Some(FnTarget { xs: xs.clone(), ys: ys.clone() }),
                ..GPConfig::default()
            };
            let mut eng = GPEngine::new(ys.clone(), cfg);
            while !eng.done() && !eng.solved {
                eng.step();
            }
            if eng.solved {
                solved += 1;
            }
        }
        assert!(solved >= 1, "functional GP never found an alternative for sin");
    }
}
