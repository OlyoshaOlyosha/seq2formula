//! Neuro engine (stage 2): a small policy network builds formulas
//! token-by-token and learns from the SAME fitness the GP engine uses.
//!
//! Ported from `engine/neuro.py`. At every decision point of an expression
//! slot (root / operand / function argument) the network sees the slot's
//! context (depth budget left, slot kind, previously chosen token) plus
//! features of the target sequence, and outputs a distribution over the
//! grammar's token vocabulary. Sampling tokens until the root slot resolves
//! yields a complete AST, scored by [`score_candidate`] unchanged.
//!
//! One [`NeuroEngine::step`] is one generation: a rollout batch, a
//! memetic refinement of the top formulas, then one cross-entropy update
//! (MLE on the elite episodes with an entropy bonus). Everything is plain
//! matrix code - no ML dependency.
//!
//! Design note on `^`: the grammar requires the exponent to be a constant
//! or exactly n, so the vocabulary has dedicated power tokens: n^k and
//! k^n (one expression slot plus one constant-only decision), ^en
//! ((expr)^n) and ^nn (bare n^n, no slots at all).

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use serde_json::{Map, Value, json};

use crate::fitness::{INVALID_FITNESS, Score, score_candidate};
use crate::gp::{Best, GenerationResult};
use crate::grammar::{
    EXP_RANGE, Rng, StdRng, pow_legal, random_path, replace_subtree, special_value, subtree_at,
};
use crate::nodes::{BinOpKind, Node, UnaryFn};

/// Constant tokens: the network must learn WHICH number fits the puzzle,
/// so the token set mirrors the grammar's draw buckets.
pub const DEFAULT_CONSTS: [f64; 19] = [
    -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 0.5, 1.5,
    100.0,
];
/// Exponent / base for `^` forms.
pub const EXP_BASE_CONSTS: [f64; 11] = [-5.0, -3.0, -2.0, -1.0, 0.5, 1.5, 2.0, 3.0, 4.0, 5.0, 10.0];
pub const POW_NK: &str = "^nk";
pub const POW_KN: &str = "^kn";
pub const POW_EN: &str = "^en";
pub const POW_NN: &str = "^nn";
pub const NEG_TOKEN: &str = "neg";
pub const IF_TOKEN: &str = "if";

/// Memetic constant nudges.
pub const MEMETIC_DELTAS: [f64; 6] = [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0];
/// Share of memetic tries spent on the WRAP move (add/subtract a constant
/// term to the whole formula): finishes composite families like
/// 4n^2-4n+1 that no constant nudge reaches. Improvements-only.
pub const MEMETIC_WRAP_P: f64 = 0.25;
/// Share of memetic tries spent on the VAR-SUBSTITUTION move
/// (n -> c1*n+c2), which turns n^2 into (2n-1)^2 in one move.
pub const VAR_SUBST_P: f64 = 0.2;
pub const VAR_SUBST_MULTS: [f64; 5] = [2.0, 3.0, 4.0, 0.5, 1.5];
pub const VAR_SUBST_OFFSETS: [f64; 7] = [0.0, 1.0, -1.0, 0.5, -0.5, 2.0, -2.0];

/// Slot kinds fed to the policy (one-hot).
pub const SLOT_ROOT: usize = 0;
pub const SLOT_LEFT: usize = 1;
pub const SLOT_RIGHT: usize = 2;
pub const SLOT_ARG: usize = 3;
pub const SLOT_POW: usize = 4;
pub const SLOT_CMP: usize = 5;
pub const SLOT_COUNT: usize = 6;

/// Mask modes for [`NeuroEngine::legal_mask`].
pub const MASK_NORMAL: usize = 0;
pub const MASK_POW: usize = 1;
pub const MASK_CMP: usize = 2;

pub const STAGNATION_WINDOW: u64 = 30;
pub const SHOCK_SIGMA: f64 = 0.05;
pub const SOFT_EPS: f64 = 0.1;
pub const ELITE_FRAC: f64 = 0.25;
pub const STAGE_BASE: usize = 0;
pub const STAGE_FUNCS: usize = 1;
pub const STAGE_PIECE: usize = 2;
pub const WIDEN_WINDOW: u64 = 40;
pub const DIFF_W: f64 = 1.0;
pub const HIDDEN: usize = 48;

/// Engine configuration; defaults are the Python `NeuroConfig` defaults.
#[derive(Debug, Clone)]
pub struct NeuroConfig {
    pub population: usize,
    pub max_depth: usize,
    pub lr: f64,
    pub entropy_beta: f64,
    pub baseline_decay: f64,
    pub seed: u64,
    pub allowed_ops: Vec<BinOpKind>,
    pub allowed_funcs: Vec<UnaryFn>,
    pub allowed_consts: Vec<f64>,
    pub parsimony: f64,
    pub max_generations: u64,
    pub memetic: bool,
    pub memetic_top: usize,
    pub memetic_tries: usize,
    pub progressive: bool,
    pub widen_window: u64,
    /// Allow a compound constant expression on the constant side of `^`
    /// (the `(expr)^k` option). Off by default.
    pub expr_base: bool,
}

impl Default for NeuroConfig {
    fn default() -> Self {
        Self {
            population: 256,
            max_depth: 6,
            // 0.02 under-trained the policy: 0.1 lifts T3 17->44 and T4
            // 71->81 of 9 seeds (200 gens), with T1/T2/T5 also up.
            lr: 0.1,
            entropy_beta: 0.02,
            baseline_decay: 0.9,
            seed: 0,
            allowed_ops: vec![
                BinOpKind::Add,
                BinOpKind::Sub,
                BinOpKind::Mul,
                BinOpKind::Div,
                BinOpKind::Pow,
                BinOpKind::Mod,
            ],
            allowed_funcs: Vec::new(),
            allowed_consts: DEFAULT_CONSTS.to_vec(),
            parsimony: 0.001,
            max_generations: 1000,
            memetic: true,
            memetic_top: 4,
            memetic_tries: 16,
            progressive: true,
            widen_window: WIDEN_WINDOW,
            expr_base: false,
        }
    }
}

/// Dense row-major matrix: data, rows, cols.
pub type Mat = (Vec<f64>, usize, usize);

fn mat_new(rows: usize, cols: usize) -> Mat {
    (vec![0.0; rows * cols], rows, cols)
}

fn mat_get(m: &Mat, r: usize, c: usize) -> f64 {
    m.0[r * m.2 + c]
}

/// `x @ w + b` for each row of `x`: `(N, in) @ (in, out) + (out,)`.
fn dense(x: &[Vec<f64>], w: &Mat, b: &[f64]) -> Vec<Vec<f64>> {
    x.iter()
        .map(|row| {
            (0..w.2)
                .map(|c| {
                    let mut acc = 0.0;
                    for (k, v) in row.iter().enumerate() {
                        acc += v * mat_get(w, k, c);
                    }
                    acc + b[c]
                })
                .collect()
        })
        .collect()
}

/// `h^T @ dz`: `(N, h) x (N, out) -> (h, out)`.
fn transpose_dot(h: &[Vec<f64>], dz: &[Vec<f64>]) -> Mat {
    let rows = h.first().map_or(0, Vec::len);
    let cols = dz.first().map_or(0, Vec::len);
    let mut out = mat_new(rows, cols);
    for (h_row, dz_row) in h.iter().zip(dz.iter()) {
        for (a, hv) in h_row.iter().enumerate() {
            for (c, dv) in dz_row.iter().enumerate() {
                out.0[a * cols + c] += hv * dv;
            }
        }
    }
    out
}

/// Column sums of `dz`.
fn col_sum(dz: &[Vec<f64>]) -> Vec<f64> {
    let cols = dz.first().map_or(0, Vec::len);
    let mut out = vec![0.0; cols];
    for row in dz {
        for (c, v) in row.iter().enumerate() {
            out[c] += v;
        }
    }
    out
}

/// `dz @ w^T`: `(N, out) x (in, out)^T -> (N, in)`.
fn dot_transposed(dz: &[Vec<f64>], w: &Mat) -> Vec<Vec<f64>> {
    dz.iter()
        .map(|row| {
            (0..w.1)
                .map(|k| {
                    let mut acc = 0.0;
                    for (c, v) in row.iter().enumerate() {
                        acc += v * mat_get(w, k, c);
                    }
                    acc
                })
                .collect()
        })
        .collect()
}

/// Mean of a slice (0 for an empty one).
fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    crate::fitness::py_sum(values.iter().copied()) / values.len() as f64
}

/// 3-layer MLP: context -> hidden -> hidden -> token logits. The first
/// weight matrix doubles as the token embedding (inputs are one-hots).
#[derive(Debug, Clone)]
pub struct Policy {
    pub w1: Mat,
    pub b1: Vec<f64>,
    pub w2: Mat,
    pub b2: Vec<f64>,
    pub w3: Mat,
    pub b3: Vec<f64>,
}

/// Cache of one forward pass, needed by the backward pass.
pub struct ForwardCache {
    x: Vec<Vec<f64>>,
    h1: Vec<Vec<f64>>,
    h2: Vec<Vec<f64>>,
}

impl Policy {
    /// Random init: logits near-uniform (high-entropy exploration).
    #[must_use]
    pub fn new(in_dim: usize, hidden: usize, vocab: usize, rng: &mut impl Rng) -> Self {
        let mut normal = |rows: usize, cols: usize, scale: f64| -> Mat {
            let mut m = mat_new(rows, cols);
            for v in &mut m.0 {
                *v = rng.gauss(0.0, scale);
            }
            m
        };
        Self {
            w1: normal(in_dim, hidden, 1.0 / (in_dim as f64).sqrt()),
            b1: vec![0.0; hidden],
            w2: normal(hidden, hidden, 1.0 / (hidden as f64).sqrt()),
            b2: vec![0.0; hidden],
            w3: normal(hidden, vocab, 1.0 / (hidden as f64).sqrt()),
            b3: vec![0.0; vocab],
        }
    }

    /// Softmax probabilities per row plus the backward cache.
    #[must_use]
    pub fn forward(&self, x: &[Vec<f64>]) -> (Vec<Vec<f64>>, ForwardCache) {
        let z1 = dense(x, &self.w1, &self.b1);
        let h1: Vec<Vec<f64>> = z1.iter().map(|r| r.iter().map(|v| v.tanh()).collect()).collect();
        let z2 = dense(&h1, &self.w2, &self.b2);
        let h2: Vec<Vec<f64>> = z2.iter().map(|r| r.iter().map(|v| v.tanh()).collect()).collect();
        let mut z3 = dense(&h2, &self.w3, &self.b3);
        for row in &mut z3 {
            let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            for v in row.iter_mut() {
                *v -= max;
                *v = v.exp();
            }
            let total: f64 = row.iter().sum();
            for v in row.iter_mut() {
                *v /= total;
            }
        }
        (z3, ForwardCache { x: x.to_vec(), h1, h2 })
    }

    /// Gradients for the softmax-input gradient `dz3`.
    #[must_use]
    pub fn backward(&self, cache: &ForwardCache, dz3: &[Vec<f64>]) -> Gradients {
        let gw3 = transpose_dot(&cache.h2, dz3);
        let gb3 = col_sum(dz3);
        let dh2 = dot_transposed(dz3, &self.w3);
        let dz2: Vec<Vec<f64>> = dh2
            .iter()
            .zip(cache.h2.iter())
            .map(|(d, h)| d.iter().zip(h.iter()).map(|(dv, hv)| dv * (1.0 - hv * hv)).collect())
            .collect();
        let gw2 = transpose_dot(&cache.h1, &dz2);
        let gb2 = col_sum(&dz2);
        let dh1 = dot_transposed(&dz2, &self.w2);
        let dz1: Vec<Vec<f64>> = dh1
            .iter()
            .zip(cache.h1.iter())
            .map(|(d, h)| d.iter().zip(h.iter()).map(|(dv, hv)| dv * (1.0 - hv * hv)).collect())
            .collect();
        Gradients {
            w1: transpose_dot(&cache.x, &dz1),
            b1: col_sum(&dz1),
            w2: gw2,
            b2: gb2,
            w3: gw3,
            b3: gb3,
        }
    }

    /// Plain SGD step.
    pub fn sgd(&mut self, g: &Gradients, lr: f64) {
        for (w, gw) in [(&mut self.w1, &g.w1), (&mut self.w2, &g.w2), (&mut self.w3, &g.w3)] {
            for (a, b) in w.0.iter_mut().zip(gw.0.iter()) {
                *a -= lr * b;
            }
        }
        for (b, gb) in [(&mut self.b1, &g.b1), (&mut self.b2, &g.b2), (&mut self.b3, &g.b3)] {
            for (a, c) in b.iter_mut().zip(gb.iter()) {
                *a -= lr * c;
            }
        }
    }

    /// Every parameter by name, with its shape and flat values.
    #[must_use]
    pub fn params(&self) -> Vec<(&'static str, (usize, usize), &[f64])> {
        vec![
            ("w1", (self.w1.1, self.w1.2), &self.w1.0),
            ("b1", (1, self.b1.len()), &self.b1),
            ("w2", (self.w2.1, self.w2.2), &self.w2.0),
            ("b2", (1, self.b2.len()), &self.b2),
            ("w3", (self.w3.1, self.w3.2), &self.w3.0),
            ("b3", (1, self.b3.len()), &self.b3),
        ]
    }

    /// Overwrite one parameter (by name) from flat values.
    pub fn set_param(&mut self, name: &str, data: &[f64]) {
        let target: &mut Vec<f64> = match name {
            "w1" => &mut self.w1.0,
            "b1" => &mut self.b1,
            "w2" => &mut self.w2.0,
            "b2" => &mut self.b2,
            "w3" => &mut self.w3.0,
            "b3" => &mut self.b3,
            _ => return,
        };
        target.clear();
        target.extend_from_slice(data);
    }
}

/// Gradients of the policy's parameters.
pub struct Gradients {
    pub w1: Mat,
    pub b1: Vec<f64>,
    pub w2: Mat,
    pub b2: Vec<f64>,
    pub w3: Mat,
    pub b3: Vec<f64>,
}

/// One decision recorded for the update: the context row and the action.
pub type Trace = Vec<(Vec<f64>, usize)>;

/// Cached sampling distribution of one decision context.
type CachedDistribution = (Vec<f64>, Vec<f64>);

/// The neuro engine; same external protocol as the GP engine.
pub struct NeuroEngine<R: Rng = StdRng> {
    seq: Vec<f64>,
    /// Run configuration (mirrors the other engines' public field).
    pub cfg: NeuroConfig,
    rng: R,
    /// Second, independent stream for the policy init and the weight shocks.
    nprng: NpRng,
    pub consts: Vec<f64>,
    pub funcs: Vec<UnaryFn>,
    pub terminal_tokens: Vec<String>,
    pub op_tokens: Vec<BinOpKind>,
    pub vocab: Vec<String>,
    pub if_enabled: bool,
    pub tok_id: HashMap<String, usize>,
    pub const_ids: Vec<usize>,
    pub exp_ids: Vec<usize>,
    pub tok_stage: Vec<usize>,
    pub max_stage: usize,
    pub progressive: bool,
    pub stage: usize,
    widen_stag: u64,
    enabled_ops: Vec<BinOpKind>,
    enabled_funcs: Vec<UnaryFn>,
    puzzle_feats: Vec<f64>,
    pub in_dim: usize,
    pub policy: Policy,
    pub generation: u64,
    pub solved: bool,
    pub solved_gen: Option<u64>,
    pub best_ever: Option<Best>,
    baseline: f64,
    stagnation: u64,
    mask_cache: HashMap<(usize, usize, usize), Vec<f64>>,
    sv_cache: HashMap<(usize, usize, usize), Vec<f64>>,
    /// (budget, slot, last id, stage) -> (state, cumulative probabilities)
    prob_cache: HashMap<(usize, usize, usize, usize), CachedDistribution>,
    target_diffs: Vec<f64>,
}

impl<R: Rng> NeuroEngine<R> {
    /// Build an engine with the given random sources.
    #[must_use]
    pub fn with_rng(seq: &[f64], cfg: NeuroConfig, rng: R, mut nprng: NpRng) -> Self {
        let consts: Vec<f64> = {
            let mut seen = HashSet::new();
            cfg.allowed_consts.iter().copied().filter(|c| seen.insert(c.to_bits())).collect()
        };
        let funcs = cfg.allowed_funcs.clone();
        let terminal_tokens: Vec<String> = std::iter::once("var".to_string())
            .chain(consts.iter().map(|c| format!("c{}", token_num(*c))))
            .collect();
        let op_tokens: Vec<BinOpKind> =
            cfg.allowed_ops.iter().copied().filter(|o| *o != BinOpKind::Pow).collect();
        let mut vocab: Vec<String> = terminal_tokens.clone();
        vocab.extend(op_tokens.iter().map(|o| op_token(*o)));
        vocab.extend(funcs.iter().map(|f| f.as_str().to_string()));
        vocab.push(NEG_TOKEN.to_string());
        vocab.push(POW_NK.to_string());
        vocab.push(POW_KN.to_string());
        if cfg.allowed_ops.contains(&BinOpKind::Pow) {
            // (expr)^n / n^n need no functions: n^n is always legal, and
            // the base of (expr)^n can be any op expression.
            vocab.push(POW_EN.to_string());
            vocab.push(POW_NN.to_string());
        }
        let if_enabled = cfg.allowed_ops.iter().any(|o| matches!(o, BinOpKind::Lt | BinOpKind::Gt));
        if if_enabled {
            vocab.push(IF_TOKEN.to_string());
        }
        let tok_id: HashMap<String, usize> =
            vocab.iter().enumerate().map(|(i, t)| (t.clone(), i)).collect();
        let const_ids: Vec<usize> =
            consts.iter().map(|c| tok_id[&format!("c{}", token_num(*c))]).collect();
        let exp_ids: Vec<usize> = EXP_BASE_CONSTS
            .iter()
            .filter_map(|c| tok_id.get(&format!("c{}", token_num(*c))).copied())
            .collect();
        let specials: Vec<f64> = ["pi", "e"].iter().filter_map(|t| special_value(t)).collect();
        let tok_stage: Vec<usize> = vocab
            .iter()
            .map(|tok| {
                if funcs.iter().any(|f| f.as_str() == tok) {
                    STAGE_FUNCS
                } else if tok == POW_EN
                    || tok == POW_NN
                    || tok == IF_TOKEN
                    || matches!(tok.as_str(), "<" | ">")
                    || (tok.starts_with('c')
                        && tok[1..].parse::<f64>().is_ok_and(|v| specials.contains(&v)))
                {
                    STAGE_PIECE
                } else {
                    STAGE_BASE
                }
            })
            .collect();
        let max_stage = tok_stage.iter().copied().max().unwrap_or(0);
        let progressive = cfg.progressive && max_stage > STAGE_BASE;

        let m = seq.iter().fold(1.0_f64, |acc, v| acc.max(v.abs())).max(1.0);
        let mut puzzle_feats = vec![seq.len() as f64 / 12.0];
        puzzle_feats.extend(seq.iter().take(6).map(|v| v / m));
        puzzle_feats.extend(seq.windows(2).take(5).map(|w| (w[1] - w[0]) / m));
        let in_dim = puzzle_feats.len() + (cfg.max_depth + 1) + SLOT_COUNT + vocab.len();
        let policy = Policy::new(in_dim, HIDDEN, vocab.len(), &mut nprng);

        let mut engine = Self {
            seq: seq.to_vec(),
            cfg,
            rng,
            nprng,
            consts,
            funcs,
            terminal_tokens,
            op_tokens,
            vocab,
            if_enabled,
            tok_id,
            const_ids,
            exp_ids,
            tok_stage,
            max_stage,
            progressive,
            stage: STAGE_BASE,
            widen_stag: 0,
            enabled_ops: Vec::new(),
            enabled_funcs: Vec::new(),
            puzzle_feats,
            in_dim,
            policy,
            generation: 0,
            solved: false,
            solved_gen: None,
            best_ever: None,
            baseline: 0.0,
            stagnation: 0,
            mask_cache: HashMap::new(),
            sv_cache: HashMap::new(),
            prob_cache: HashMap::new(),
            target_diffs: Vec::new(),
        };
        engine.enabled_ops = engine.stage_ops();
        engine.enabled_funcs = engine.stage_funcs();
        engine.target_diffs = engine.seq.windows(2).map(|w| w[1] - w[0]).collect();
        engine
    }

    /// Overwrite the policy weights (parity tests load Python's weights).
    pub fn set_policy_weights(&mut self, params: &[(&str, Vec<f64>)]) {
        for (name, data) in params {
            self.policy.set_param(name, data);
        }
        self.prob_cache.clear();
    }

    // ---- vocabulary helpers ----

    /// Ops unlocked at the current stage (the memetic swap pool).
    #[must_use]
    pub fn stage_ops(&self) -> Vec<BinOpKind> {
        self.cfg
            .allowed_ops
            .iter()
            .copied()
            .filter(|o| {
                self.tok_id.get(&op_token(*o)).is_none_or(|id| self.tok_stage[*id] <= self.stage)
            })
            .collect()
    }

    /// Unary functions unlocked at the current stage.
    #[must_use]
    pub fn stage_funcs(&self) -> Vec<UnaryFn> {
        self.funcs
            .iter()
            .copied()
            .filter(|f| {
                self.tok_id.get(f.as_str()).is_none_or(|id| self.tok_stage[*id] <= self.stage)
            })
            .collect()
    }

    /// Legal-token mask for a slot (cached: depends only on the arguments).
    #[must_use]
    pub fn legal_mask(&mut self, budget: usize, mode: usize, stage: usize) -> Vec<f64> {
        let key = (budget, mode, stage);
        if let Some(cached) = self.mask_cache.get(&key) {
            return cached.clone();
        }
        let mut mask = vec![0.0; self.vocab.len()];
        if mode == MASK_POW {
            for i in &self.exp_ids {
                mask[*i] = 1.0;
            }
            // (expr)^k: the constant side may be a small constant
            // expression, built from the enabled ops and sqrt.
            if self.cfg.expr_base && budget >= 2 {
                for op in &self.op_tokens {
                    if matches!(
                        op,
                        BinOpKind::Add | BinOpKind::Sub | BinOpKind::Mul | BinOpKind::Div
                    ) {
                        mask[self.tok_id[&op_token(*op)]] = 1.0;
                    }
                }
                if self.funcs.contains(&UnaryFn::Sqrt) {
                    mask[self.tok_id[UnaryFn::Sqrt.as_str()]] = 1.0;
                }
            }
        } else if mode == MASK_CMP {
            for op in ["<", ">"] {
                if let Some(id) = self.tok_id.get(op) {
                    mask[*id] = 1.0;
                }
            }
        } else if budget <= 1 {
            // no room for another internal node: terminal only
            for m in mask.iter_mut().take(self.terminal_tokens.len()) {
                *m = 1.0;
            }
        } else {
            for m in mask.iter_mut().take(self.terminal_tokens.len()) {
                *m = 1.0;
            }
            for op in &self.op_tokens {
                let id = self.tok_id[&op_token(*op)];
                mask[id] = 1.0;
            }
            if budget >= 2 {
                for f in &self.funcs {
                    let id = self.tok_id[f.as_str()];
                    mask[id] = 1.0;
                }
                mask[self.tok_id[NEG_TOKEN]] = 1.0;
                if self.cfg.allowed_ops.contains(&BinOpKind::Pow) {
                    mask[self.tok_id[POW_NK]] = 1.0;
                    mask[self.tok_id[POW_KN]] = 1.0;
                    mask[self.tok_id[POW_EN]] = 1.0;
                    mask[self.tok_id[POW_NN]] = 1.0;
                }
                if self.if_enabled {
                    mask[self.tok_id[IF_TOKEN]] = 1.0;
                }
            }
        }
        for (i, tok_stage) in self.tok_stage.iter().enumerate() {
            if *tok_stage > stage {
                mask[i] = 0.0;
            }
        }
        self.mask_cache.insert(key, mask.clone());
        mask
    }

    /// Context vector of one decision point (cached).
    #[must_use]
    pub fn state_vec(&mut self, budget: usize, slot: usize, last_id: usize) -> Vec<f64> {
        let key = (budget, slot, last_id);
        if let Some(cached) = self.sv_cache.get(&key) {
            return cached.clone();
        }
        let mut vec = self.puzzle_feats.clone();
        let mut depth_oh = vec![0.0; self.cfg.max_depth + 1];
        depth_oh[budget.min(self.cfg.max_depth)] = 1.0;
        vec.extend(depth_oh);
        let mut slot_oh = vec![0.0; SLOT_COUNT];
        slot_oh[slot] = 1.0;
        vec.extend(slot_oh);
        let mut last_oh = vec![0.0; self.vocab.len()];
        last_oh[last_id] = 1.0;
        vec.extend(last_oh);
        self.sv_cache.insert(key, vec.clone());
        vec
    }

    // ---- episode generation (policy rollout) ----

    /// Fill one expression slot: sample a token, recurse per grammar.
    fn rollout_slot(
        &mut self,
        budget: usize,
        slot: usize,
        trace: &mut Trace,
        last_id: usize,
    ) -> Node {
        let aid = self.sample(budget, slot, last_id, trace);
        let tok = self.vocab[aid].clone();

        if tok == "var" {
            return Node::Var;
        }
        if self.funcs.iter().any(|f| f.as_str() == tok) {
            // before the const check: "cos" starts with c
            let f = self.funcs.iter().copied().find(|f| f.as_str() == tok).unwrap_or(UnaryFn::Abs);
            return Node::UnOp(f, Box::new(self.rollout_slot(budget - 1, SLOT_ARG, trace, aid)));
        }
        if tok == NEG_TOKEN {
            return Node::Neg(Box::new(self.rollout_slot(budget - 1, SLOT_ARG, trace, aid)));
        }
        if let Some(rest) = tok.strip_prefix('c') {
            return Node::Const(rest.parse::<f64>().unwrap_or(0.0));
        }
        if tok == IF_TOKEN {
            // piecewise fork: one comparison choice, two condition slots
            // (one level down), then both branches
            let cid = self.sample(budget - 1, SLOT_CMP, aid, trace);
            let cond_left = self.rollout_slot(budget - 2, SLOT_LEFT, trace, cid);
            let cond_right = self.rollout_slot(budget - 2, SLOT_RIGHT, trace, cid);
            let then = self.rollout_slot(budget - 1, SLOT_RIGHT, trace, cid);
            let otherwise = self.rollout_slot(budget - 1, SLOT_RIGHT, trace, cid);
            let cond = Node::binop(cmp_kind(&self.vocab[cid]), cond_left, cond_right);
            return Node::If(Box::new(cond), Box::new(then), Box::new(otherwise));
        }
        if tok == POW_NK || tok == POW_KN {
            // constant side first: one const-only decision, then the one slot
            let cid = self.sample(budget - 1, SLOT_POW, aid, trace);
            let const_node = self.rollout_const(budget - 1, trace, cid);
            let sub = self.rollout_slot(budget - 1, SLOT_RIGHT, trace, cid);
            return if tok == POW_NK {
                Node::binop(BinOpKind::Pow, sub, const_node)
            } else {
                Node::binop(BinOpKind::Pow, const_node, sub)
            };
        }
        if tok == POW_EN {
            let sub = self.rollout_slot(budget - 1, SLOT_RIGHT, trace, aid);
            return Node::binop(BinOpKind::Pow, sub, Node::Var);
        }
        if tok == POW_NN {
            return Node::binop(BinOpKind::Pow, Node::Var, Node::Var);
        }
        let kind = op_kind(&tok);
        let left = self.rollout_slot(budget - 1, SLOT_LEFT, trace, aid);
        let right = self.rollout_slot(budget - 1, SLOT_RIGHT, trace, aid);
        Node::binop(kind, left, right)
    }

    /// Fill the constant side of a `^` form from an already-drawn token.
    /// With the `(expr)^k` option off this is always a single constant
    /// token; on, it may be a small constant expression such as `1+sqrt(2)`.
    fn rollout_const(&mut self, budget: usize, trace: &mut Trace, id: usize) -> Node {
        let tok = self.vocab[id].clone();
        if let Some(rest) = tok.strip_prefix('c') {
            return Node::Const(rest.parse::<f64>().unwrap_or(0.0));
        }
        if self.funcs.iter().any(|f| f.as_str() == tok) {
            let f = self.funcs.iter().copied().find(|f| f.as_str() == tok).unwrap_or(UnaryFn::Abs);
            let child = self.sample(budget - 1, SLOT_POW, id, trace);
            return Node::UnOp(f, Box::new(self.rollout_const(budget - 1, trace, child)));
        }
        let kind = op_kind(&tok);
        let left = self.sample(budget - 1, SLOT_POW, id, trace);
        let right = self.sample(budget - 1, SLOT_POW, id, trace);
        Node::binop(
            kind,
            self.rollout_const(budget - 1, trace, left),
            self.rollout_const(budget - 1, trace, right),
        )
    }

    /// One policy decision: sample from the masked, epsilon-soft
    /// distribution. The distribution is cached per context (the weights
    /// are constant within a generation); the draw is one `random()` plus a
    /// search over the cumulative probabilities.
    fn sample(&mut self, budget: usize, slot: usize, last_id: usize, trace: &mut Trace) -> usize {
        let key = (budget, slot, last_id, self.stage);
        let cached = self.prob_cache.get(&key).cloned();
        let (state, cum) = if let Some(cached) = cached {
            cached
        } else {
            let mode = if slot == SLOT_CMP {
                MASK_CMP
            } else if slot == SLOT_POW {
                MASK_POW
            } else {
                MASK_NORMAL
            };
            let state = self.state_vec(budget, slot, last_id);
            let mask = self.legal_mask(budget, mode, self.stage);
            let (p, _) = self.policy.forward(std::slice::from_ref(&state));
            let mut probs: Vec<f64> = p[0].iter().zip(mask.iter()).map(|(a, b)| a * b).collect();
            let mut total: f64 = probs.iter().sum();
            if total <= 1e-9 {
                // defensive: masks are built to be non-empty, but never crash
                if mask.iter().any(|m| *m > 0.0) {
                    probs.clone_from(&mask);
                } else {
                    probs = vec![0.0; self.vocab.len()];
                    for prob in probs.iter_mut().take(self.terminal_tokens.len()) {
                        *prob = 1.0;
                    }
                }
                total = probs.iter().sum();
            }
            for prob in &mut probs {
                *prob /= total;
            }
            // epsilon-soft: mix in the uniform distribution over legal tokens
            let legal = mask.iter().filter(|m| **m > 0.0).count().max(1) as f64;
            for (prob, m) in probs.iter_mut().zip(mask.iter()) {
                *prob = (1.0 - SOFT_EPS) * *prob + SOFT_EPS * m / legal;
            }
            let total: f64 = probs.iter().sum();
            for prob in &mut probs {
                *prob /= total;
            }
            let mut cum = probs;
            for i in 1..cum.len() {
                cum[i] += cum[i - 1];
            }
            if let Some(last) = cum.last_mut() {
                *last = 1.0; // guard float rounding: r may exceed cum[-1]
            }
            self.prob_cache.insert(key, (state.clone(), cum.clone()));
            (state, cum)
        };
        let r = self.rng.random();
        // np.searchsorted(cum, r, side="right")
        let mut aid = cum.partition_point(|c| *c <= r);
        if aid >= self.vocab.len() {
            aid = self.vocab.len() - 1;
        }
        trace.push((state, aid));
        aid
    }

    // ---- learning ----

    /// One cross-entropy update: supervised MLE on the elite episodes'
    /// decisions, all elite decisions in one matrix, plus an entropy bonus.
    fn update(
        &mut self,
        traces: &[Trace],
        rewards: &[f64],
        vals: &[Option<Vec<f64>>],
    ) -> Map<String, Value> {
        let k = 2.max((rewards.len() as f64 * ELITE_FRAC) as usize);
        let mut order: Vec<usize> = (0..rewards.len()).collect();
        // stable sort by reward, descending (Python's sorted(reverse=True))
        order.sort_by(|a, b| {
            rewards[*b].partial_cmp(&rewards[*a]).unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut elite: Vec<usize> = Vec::new();
        let mut seen: HashSet<Vec<u64>> = HashSet::new();
        for i in order {
            if elite.len() >= k {
                break;
            }
            let Some(v) = &vals[i] else { continue };
            if !seen.insert(value_key(v)) {
                continue; // a duplicate of an existing mode
            }
            elite.push(i);
        }

        let x: Vec<Vec<f64>> =
            traces.iter().flat_map(|tr| tr.iter().map(|(s, _)| s.clone())).collect();
        let aids: Vec<usize> = traces.iter().flat_map(|tr| tr.iter().map(|(_, a)| *a)).collect();
        let (mut p, cache) = self.policy.forward(&x);
        let d0 = self.puzzle_feats.len();
        let masks: Vec<Vec<f64>> = x
            .iter()
            .map(|row| {
                let depth = argmax(&row[d0..=d0 + self.cfg.max_depth]);
                let slot = argmax(
                    &row[d0 + self.cfg.max_depth + 1..d0 + self.cfg.max_depth + 1 + SLOT_COUNT],
                );
                let mode = if slot == SLOT_POW {
                    MASK_POW
                } else if slot == SLOT_CMP {
                    MASK_CMP
                } else {
                    MASK_NORMAL
                };
                self.legal_mask(depth, mode, self.stage)
            })
            .collect();
        for (row, mask) in p.iter_mut().zip(masks.iter()) {
            let legal: f64 = mask.iter().sum();
            for (prob, m) in row.iter_mut().zip(mask.iter()) {
                *prob = (1.0 - SOFT_EPS) * *prob + SOFT_EPS * m / legal;
            }
            let total: f64 = row.iter().sum();
            for prob in row.iter_mut() {
                *prob /= total;
            }
        }
        let logp: Vec<Vec<f64>> =
            p.iter().map(|row| row.iter().map(|v| (v + 1e-9).ln()).collect()).collect();
        let h_rows: Vec<f64> = p
            .iter()
            .zip(logp.iter())
            .map(|(row, l)| -row.iter().zip(l.iter()).map(|(a, b)| a * b).sum::<f64>())
            .collect();
        let entropy = mean(&h_rows);

        let mut elite_rows: Vec<usize> = Vec::new();
        let mut start = 0;
        for (i, tr) in traces.iter().enumerate() {
            if elite.contains(&i) {
                elite_rows.extend(start..start + tr.len());
            }
            start += tr.len();
        }
        let n = elite_rows.len().max(1) as f64;
        let mut dz3 = vec![vec![0.0; self.vocab.len()]; p.len()];
        for &row in &elite_rows {
            dz3[row].clone_from(&p[row]);
            dz3[row][aids[row]] -= 1.0;
        }
        for row in &mut dz3 {
            for v in row.iter_mut() {
                *v /= n;
            }
        }
        let n_rows = p.len() as f64;
        for ((dz_row, p_row), (l_row, h)) in
            dz3.iter_mut().zip(p.iter()).zip(logp.iter().zip(h_rows.iter()))
        {
            for ((dz, pv), lv) in dz_row.iter_mut().zip(p_row.iter()).zip(l_row.iter()) {
                *dz += (self.cfg.entropy_beta / n_rows) * pv * (lv + h);
            }
        }
        let grads = self.policy.backward(&cache, &dz3);
        self.policy.sgd(&grads, self.cfg.lr);
        self.baseline = self.cfg.baseline_decay * self.baseline
            + (1.0 - self.cfg.baseline_decay) * mean(rewards);

        let grad_norm = [&grads.w1.0, &grads.b1, &grads.w2.0, &grads.b2, &grads.w3.0, &grads.b3]
            .iter()
            .map(|g| g.iter().map(|v| v * v).sum::<f64>())
            .sum::<f64>()
            .sqrt();
        let mut stats = Map::new();
        stats.insert("reward".into(), json!(mean(rewards)));
        stats.insert(
            "best_reward".into(),
            json!(rewards.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
        );
        stats.insert("entropy".into(), json!(entropy));
        stats.insert("baseline".into(), json!(self.baseline));
        stats.insert("grad_norm".into(), json!(grad_norm));
        stats
    }

    // ---- protocol ----

    /// Training reward: fitness plus the first-difference match bonus
    /// (shaping only - solve status comes from `score_candidate` alone).
    fn reward(&self, sc: &Score) -> f64 {
        if sc.fitness == INVALID_FITNESS {
            return sc.fitness;
        }
        let Some(values) = &sc.values else {
            return sc.fitness;
        };
        let got: Vec<f64> = values.windows(2).map(|w| w[1] - w[0]).collect();
        let d_err = got
            .iter()
            .zip(self.target_diffs.iter())
            .map(|(g, t)| (1.0_f64).min((g - t).abs() / (1.0_f64).max(t.abs())))
            .sum::<f64>()
            / self.target_diffs.len().max(1) as f64;
        sc.fitness + DIFF_W * (1.0 - d_err)
    }

    /// One generation: rollout batch, memetic pass, policy update.
    pub fn step(&mut self) -> GenerationResult {
        let t0 = Instant::now();
        self.generation += 1;
        // new generation -> new weights after the last update/shock
        self.prob_cache.clear();
        let mut scored: Vec<(Node, Score)> = Vec::new();
        let mut traces: Vec<Trace> = Vec::new();
        let mut vals: Vec<Option<Vec<f64>>> = Vec::new();
        // a batch re-produces the same trees many times: score each
        // distinct tree once, keyed by its exact structure
        let mut score_cache: HashMap<String, Score> = HashMap::new();
        let mut val_cache: HashMap<String, Option<Vec<f64>>> = HashMap::new();
        for _ in 0..self.cfg.population {
            let mut trace: Trace = Vec::new();
            let node = self.rollout_slot(self.cfg.max_depth, SLOT_ROOT, &mut trace, 0);
            let key = format!("{node:?}");
            let sc = if let Some(sc) = score_cache.get(&key) {
                sc.clone()
            } else {
                let sc = score_candidate(&node, &self.seq, self.cfg.parsimony);
                score_cache.insert(key.clone(), sc.clone());
                val_cache.insert(
                    key.clone(),
                    sc.values.as_ref().map(|vs| vs.iter().map(|v| round6(*v)).collect()),
                );
                sc
            };
            scored.push((node, sc));
            traces.push(trace);
            vals.push(val_cache[&key].clone());
        }
        // Memetic pass BEFORE the policy update: refine the top formulas
        // with local algebraic moves; a better neighbor raises its parent's
        // trace reward.
        let mut memetic_children: Vec<(Node, Score)> = Vec::new();
        let mut memetic_hits = 0;
        let mut rewards: Vec<f64> = scored.iter().map(|(_, sc)| self.reward(sc)).collect();
        if self.cfg.memetic {
            let mut ranked: Vec<usize> =
                (0..scored.len()).filter(|i| scored[*i].1.fitness != INVALID_FITNESS).collect();
            ranked.sort_by(|a, b| {
                scored[*b]
                    .1
                    .fitness
                    .partial_cmp(&scored[*a].1.fitness)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            for &i in ranked.iter().take(self.cfg.memetic_top) {
                let parent = scored[i].0.clone();
                let psc = scored[i].1.clone();
                let mut best: Option<(Node, Score)> = None;
                for _ in 0..self.cfg.memetic_tries {
                    let Some(nb) = self.mutated_neighbor(&parent) else {
                        continue;
                    };
                    let nsc = score_candidate(&nb, &self.seq, self.cfg.parsimony);
                    if nsc.fitness != INVALID_FITNESS
                        && nsc.fitness > psc.fitness
                        && best.as_ref().is_none_or(|b| nsc.fitness > b.1.fitness)
                    {
                        best = Some((nb, nsc));
                    }
                }
                if let Some((nb, nsc)) = best {
                    memetic_hits += 1;
                    let child_reward = self.reward(&nsc);
                    // the FIRST structural duplicate on purpose: with
                    // duplicate parents the raised slots (and thus the CEM
                    // elite) must stay exactly as they were when the bench
                    // was measured; index-preserving "cleanups" here change
                    // search behavior.
                    if let Some(p_idx) = scored.iter().position(|(n, _)| *n == parent) {
                        rewards[p_idx] = rewards[p_idx].max(child_reward);
                    }
                    memetic_children.push((nb, nsc));
                }
            }
        }
        let mut stats = self.update(&traces, &rewards, &vals);
        stats.insert("memetic_hits".into(), json!(memetic_hits));
        scored.extend(memetic_children);

        let mut valid: Vec<(Node, Score)> =
            scored.into_iter().filter(|(_, s)| s.fitness != INVALID_FITNESS).collect();
        valid.sort_by(|a, b| {
            b.1.fitness.partial_cmp(&a.1.fitness).unwrap_or(std::cmp::Ordering::Equal)
        });
        stats.insert(
            "valid_frac".into(),
            json!(valid.len() as f64 / (traces.len() + memetic_hits.max(0) as usize).max(1) as f64),
        );

        // protocol bookkeeping, same semantics as the GP engine
        let new_best = !valid.is_empty()
            && self.best_ever.as_ref().is_none_or(|b| valid[0].1.fitness > b.score.fitness);
        let solved_now = !valid.is_empty() && valid[0].1.exact;
        self.solved = self.solved || solved_now;
        if solved_now && self.solved_gen.is_none() {
            self.solved_gen = Some(self.generation - 1); // 0-based, like the GP
        }
        if new_best {
            self.best_ever = Some(Best { node: valid[0].0.clone(), score: valid[0].1.clone() });
        }
        if let Some(best) = &self.best_ever {
            stats.insert("best_fitness".into(), json!(best.score.fitness));
            stats.insert("best_error".into(), json!(best.score.error));
        }

        // stagnation shock: perturb the weights, reset the baseline
        self.stagnation = if new_best { 0 } else { self.stagnation + 1 };
        let shock = STAGNATION_WINDOW > 0 && !self.solved && self.stagnation >= STAGNATION_WINDOW;
        if shock {
            for w in [&mut self.policy.w1, &mut self.policy.w2, &mut self.policy.w3] {
                for v in &mut w.0 {
                    *v += self.nprng.gauss(0.0, SHOCK_SIGMA);
                }
            }
            self.baseline = stats["reward"].as_f64().unwrap_or(0.0);
            self.stagnation = 0;
        }
        stats.insert("shock".into(), json!(shock));

        // progressive grammar: unlock the next token group after a stretch
        // of generations with no new best fitness (independent counter)
        let mut widened = false;
        if self.progressive && self.stage < self.max_stage {
            self.widen_stag = if new_best { 0 } else { self.widen_stag + 1 };
            if self.widen_stag >= self.cfg.widen_window {
                self.stage += 1;
                self.widen_stag = 0;
                widened = true;
                self.enabled_ops = self.stage_ops();
                self.enabled_funcs = self.stage_funcs();
            }
        }
        stats.insert("stage".into(), json!(self.stage));
        stats.insert("widened".into(), json!(widened));

        // "what the network is thinking": marginal token distribution at
        // the root decision right now
        let root_state = self.state_vec(self.cfg.max_depth, SLOT_ROOT, 0);
        let (root_p, _) = self.policy.forward(std::slice::from_ref(&root_state));
        let row = &root_p[0];
        let mut order: Vec<usize> = (0..row.len()).collect();
        // np.argsort (stable, ascending) then [::-1]
        order.sort_by(|a, b| row[*a].partial_cmp(&row[*b]).unwrap_or(std::cmp::Ordering::Equal));
        order.reverse();
        stats.insert(
            "root_probs".into(),
            json!(
                order.iter().take(8).map(|i| json!([self.vocab[*i], row[*i]])).collect::<Vec<_>>()
            ),
        );

        let top: Vec<Value> = valid
            .iter()
            .take(5)
            .map(|(n, sc)| Best { node: n.clone(), score: sc.clone() }.payload())
            .collect();
        let best = if let Some((n, sc)) = valid.first() {
            Best { node: n.clone(), score: sc.clone() }
        } else if let Some(b) = &self.best_ever {
            b.clone()
        } else {
            Best {
                node: Node::Const(0.0),
                score: Score {
                    fitness: INVALID_FITNESS,
                    error: f64::INFINITY,
                    exact: false,
                    values: None,
                    errors: None,
                    size: 1,
                },
            }
        };
        GenerationResult {
            generation: self.generation,
            best,
            new_best,
            solved_now,
            solved: self.solved,
            shock,
            shock_window: 0,
            top,
            stats: Value::Object(stats),
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            population: self.cfg.population,
            // Genealogy is tracked by the GP engine only for now.
            lineage: Value::Null,
        }
    }

    /// One small algebraic mutation of a formula: nudge a constant, swap an
    /// operator/function, drop a wrapper, add/subtract a constant term, or
    /// re-substitute n -> c1*n+c2. `None` when the spot has no local move.
    fn mutated_neighbor(&mut self, tree: &Node) -> Option<Node> {
        if self.rng.random() < MEMETIC_WRAP_P {
            let delta = *self.rng.choice(&MEMETIC_DELTAS);
            return Some(if self.rng.random() < 0.5 {
                Node::binop(BinOpKind::Add, tree.clone(), Node::Const(delta))
            } else {
                Node::binop(BinOpKind::Sub, tree.clone(), Node::Const(delta))
            });
        }
        let path = random_path(&mut self.rng, tree);
        let target = subtree_at(tree, &path);
        if self.rng.random() < VAR_SUBST_P && matches!(target, Node::Var) {
            let mult = *self.rng.choice(&VAR_SUBST_MULTS);
            let off = *self.rng.choice(&VAR_SUBST_OFFSETS);
            return Some(replace_subtree(
                tree,
                &path,
                Node::binop(
                    BinOpKind::Add,
                    Node::binop(BinOpKind::Mul, Node::Const(mult), Node::Var),
                    Node::Const(off),
                ),
            ));
        }
        let new = match &target {
            Node::Const(value) => Node::Const(value + *self.rng.choice(&MEMETIC_DELTAS)),
            Node::BinOp(op, left, right) => {
                let ops = &self.enabled_ops;
                let others: Vec<BinOpKind> = ops.iter().copied().filter(|o| o != op).collect();
                if others.is_empty() {
                    return None;
                }
                let new_op = *self.rng.choice(&others);
                let mut right = (**right).clone();
                if new_op == BinOpKind::Pow && !pow_legal(left, &right) {
                    right = Node::Const(self.rng.randint(EXP_RANGE.0, EXP_RANGE.1) as f64);
                }
                Node::binop(new_op, (**left).clone(), right)
            }
            Node::If(cond, then, otherwise) => {
                // flip the comparison or swap the branches
                if self.rng.random() < 0.5
                    && let Node::BinOp(op, l, r) = &**cond
                    && matches!(op, BinOpKind::Lt | BinOpKind::Gt)
                {
                    let flipped = if *op == BinOpKind::Gt { BinOpKind::Lt } else { BinOpKind::Gt };
                    Node::If(
                        Box::new(Node::binop(flipped, (**l).clone(), (**r).clone())),
                        then.clone(),
                        otherwise.clone(),
                    )
                } else {
                    Node::If(cond.clone(), otherwise.clone(), then.clone())
                }
            }
            Node::UnOp(_, child) => {
                let funcs = &self.enabled_funcs;
                if funcs.is_empty() {
                    (**child).clone()
                } else {
                    Node::UnOp(*self.rng.choice(funcs), child.clone())
                }
            }
            Node::Neg(child) => (**child).clone(),
            // Terminals have no memetic move here.
            Node::Prev | Node::Var | Node::Sum(_) => return None,
        };
        Some(replace_subtree(tree, &path, new))
    }

    /// No reason to continue: solved, or out of generations.
    #[must_use]
    pub fn done(&self) -> bool {
        self.solved || self.generation >= self.cfg.max_generations
    }

    /// Minimal status payload.
    #[must_use]
    pub fn payload(&self) -> Value {
        json!({"mode": "neuro", "generation": self.generation})
    }
}

/// Python's `round(x, 6)` on the value (banker's rounding at the half).
fn round6(v: f64) -> f64 {
    crate::gp::py_round(v, 6)
}

/// Hashable form of a value tuple: Python tuples compare -0.0 == 0.0, so a
/// raw bit key would keep them apart (same trick as the GP engine's
/// value-based dedupe).
fn value_key(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| if *v == 0.0 { 0.0_f64 } else { *v }.to_bits()).collect()
}

/// Index of the maximum (first on ties), like `np.argmax`.
fn argmax(row: &[f64]) -> usize {
    let mut best = 0;
    for (i, v) in row.iter().enumerate().skip(1) {
        if *v > row[best] {
            best = i;
        }
    }
    best
}

/// Token text of a constant, like Python's `f"c{c:g}"`.
#[must_use]
pub fn token_num(c: f64) -> String {
    crate::nodes::num_text(c)
}

/// Token text of a binary operator.
#[must_use]
pub fn op_token(op: BinOpKind) -> String {
    match op {
        BinOpKind::Add => "+",
        BinOpKind::Sub => "-",
        BinOpKind::Mul => "*",
        BinOpKind::Div => "/",
        BinOpKind::Mod => "mod",
        BinOpKind::Pow => "^",
        BinOpKind::Lt => "<",
        BinOpKind::Gt => ">",
    }
    .to_string()
}

fn op_kind(tok: &str) -> BinOpKind {
    match tok {
        "-" => BinOpKind::Sub,
        "*" => BinOpKind::Mul,
        "/" => BinOpKind::Div,
        "mod" => BinOpKind::Mod,
        "^" => BinOpKind::Pow,
        "<" => BinOpKind::Lt,
        ">" => BinOpKind::Gt,
        _ => BinOpKind::Add,
    }
}

fn cmp_kind(tok: &str) -> BinOpKind {
    if tok == "<" { BinOpKind::Lt } else { BinOpKind::Gt }
}

impl NeuroEngine<StdRng> {
    /// Build an engine with the default [`StdRng`] streams for `seed`.
    #[must_use]
    pub fn new(seq: &[f64], cfg: NeuroConfig) -> Self {
        let seed = cfg.seed;
        Self::with_rng(seq, cfg, StdRng::new(seed), NpRng::new(seed.wrapping_add(1)))
    }
}

/// NumPy-compatible PCG64 stream (`np.random.default_rng(seed)`).
///
/// Wraps `pcg64_np` (`SeedSequence` + `PCG64` `XSL-RR`) instead of hand-rolling
/// the generator. `random` matches numpy's doubles bit for bit; `gauss`
/// stays `Box-Muller` - numpy's ziggurat is not ported, so normal draws
/// differ from numpy while the underlying stream does not.
pub struct NpRng {
    inner: pcg64_np::Pcg64,
}

impl NpRng {
    /// The `default_rng(seed)` stream.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self { inner: pcg64_np::numpy_pcg64_from_seed(seed) }
    }
}

impl Rng for NpRng {
    fn random(&mut self) -> f64 {
        self.inner.gen_f64()
    }

    fn randbelow(&mut self, n: usize) -> usize {
        // numpy's bounded_uint64: Lemire's multiply-shift with rejection.
        let n = n as u64;
        let mut m = u128::from(self.inner.next_u64()) * u128::from(n);
        let mut leftover = m as u64;
        if leftover < n {
            let threshold = n.wrapping_neg() % n;
            while leftover < threshold {
                m = u128::from(self.inner.next_u64()) * u128::from(n);
                leftover = m as u64;
            }
        }
        (m >> 64) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Expected values come from numpy 2.5.4:
    //   np.random.default_rng(seed).random()
    //   np.random.default_rng(seed).bit_generator.random_raw()
    #[test]
    #[allow(clippy::unreadable_literal)]
    fn np_rng_matches_numpy_stream() {
        let mut rng = NpRng::new(42);
        assert_eq!(rng.random(), 0.7739560485559633);
        assert_eq!(rng.random(), 0.4388784397520523);
        assert_eq!(rng.random(), 0.8585979199113825);
        assert_eq!(NpRng::new(0).random(), 0.6369616873214543);
        assert_eq!(NpRng::new(1).random(), 0.5118216247002567);
        assert_eq!(NpRng::new(123).random(), 0.6823518632481435);

        // The raw 64-bit stream, not just the 53-bit doubles.
        for (seed, raw) in [
            (0, 11749869230777074271),
            (1, 9441442522235856127),
            (7, 11530976094092348043),
            (42, 14276969152011380360),
            (123, 12587170189557361101),
        ] {
            assert_eq!(NpRng::new(seed).inner.next_u64(), raw, "seed {seed}");
        }
    }

    #[test]
    fn pow_slot_allows_a_constant_expression_only_with_the_option() {
        fn walk(node: &Node, compound: &mut usize) {
            match node {
                Node::BinOp(BinOpKind::Pow, left, right) => {
                    for side in [left, right] {
                        if side.is_const_expr() && !matches!(**side, Node::Const(_)) {
                            *compound += 1;
                        }
                        walk(side, compound);
                    }
                }
                Node::BinOp(_, left, right) => {
                    walk(left, compound);
                    walk(right, compound);
                }
                Node::If(c, t, o) => {
                    walk(c, compound);
                    walk(t, compound);
                    walk(o, compound);
                }
                Node::Neg(c) | Node::UnOp(_, c) => walk(c, compound),
                _ => {}
            }
        }
        let seq = [1.0, 2.0, 4.0, 8.0];
        let mut off = NeuroEngine::with_rng(
            &seq,
            NeuroConfig { seed: 1, ..NeuroConfig::default() },
            StdRng::new(1),
            NpRng::new(1),
        );
        let mask = off.legal_mask(4, MASK_POW, STAGE_BASE);
        let allowed: Vec<usize> = (0..mask.len()).filter(|&i| mask[i] > 0.5).collect();
        let mut exp_ids = off.exp_ids.clone();
        exp_ids.sort_unstable();
        assert_eq!(allowed, exp_ids, "off: only plain constant tokens");

        let mut on = NeuroEngine::with_rng(
            &seq,
            NeuroConfig { seed: 1, expr_base: true, ..NeuroConfig::default() },
            StdRng::new(1),
            NpRng::new(1),
        );
        let mask = on.legal_mask(4, MASK_POW, STAGE_BASE);
        for op in ["+", "-", "*", "/"] {
            assert!(mask[on.tok_id[op]] > 0.5, "on: {op} is a legal constant-side token");
        }
        // No room to expand an operator: terminals only.
        let tight = on.legal_mask(1, MASK_POW, STAGE_BASE);
        assert!(tight[on.tok_id["+"]] < 0.5);

        // The rollout really builds compound constant sides.
        let mut compound = 0;
        for _ in 0..30 {
            let mut trace = Vec::new();
            let tree = on.rollout_slot(on.cfg.max_depth, SLOT_ROOT, &mut trace, 0);
            walk(&tree, &mut compound);
        }
        assert!(compound > 0, "the option never rolled out a compound constant side");
    }
}
