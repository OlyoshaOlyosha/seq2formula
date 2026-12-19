//! Random formula generation and genetic operators over the AST.
//!
//! Ported from `engine/grammar.py`. Grammar v1: terminals are n and
//! numeric constants; binary ops are `+ - * / ^ mod`. `^` constrains the
//! exponent (see [`pow_legal`]). Grammar v2 adds unary functions and the
//! π/e special constants; v3 adds comparisons and the piecewise `If`.
//! Empty op/function/special slices mean "feature not enabled" and
//! reproduce the v1 behavior exactly.
//!
//! Every draw uses a caller-supplied [`Rng`] so a run is reproducible from
//! its seed. [`PyRng`] reproduces Python's `random.Random` exactly (used by
//! the parity tests); [`StdRng`] is the fast default for production.

use crate::nodes::{BinOpKind, E, Node, PI, UnaryFn};

/// Binary operators of the classic grammar.
pub const BINARY_OPS: [BinOpKind; 6] = [
    BinOpKind::Add,
    BinOpKind::Sub,
    BinOpKind::Mul,
    BinOpKind::Div,
    BinOpKind::Pow,
    BinOpKind::Mod,
];

/// Comparison operators (grammar v3) - opt-in, they gate `If`.
pub const CMP_OPS: [BinOpKind; 2] = [BinOpKind::Lt, BinOpKind::Gt];

/// Small integer constant range (inclusive).
pub const CONST_RANGE: (i64, i64) = (-10, 10);
/// Half constants for the rational puzzles.
pub const HALF_CONSTS: [f64; 4] = [-1.5, -0.5, 0.5, 1.5];
/// Chance a constant draw is a half.
pub const HALF_CONST_P: f64 = 0.25;
/// Large constants: reachable but rare.
pub const LARGE_CONSTS: [f64; 5] = [20.0, 25.0, 50.0, 100.0, 1000.0];
/// Chance a constant draw is large.
pub const LARGE_CONST_P: f64 = 0.10;
/// Constant exponent range for the n^k form (inclusive).
pub const EXP_RANGE: (i64, i64) = (-3, 3);
/// Constant base range for the k^n form (inclusive).
pub const BASE_RANGE: (i64, i64) = (-3, 3);
/// Default init depth.
pub const MAX_INIT_DEPTH: usize = 6;
/// Chance an internal node is a function application.
pub const UNARY_NODE_P: f64 = 0.18;
/// Chance a constant draw is π or e (when specials are enabled).
pub const SPECIAL_CONST_P: f64 = 0.12;
/// Chance an internal node is a piecewise fork when comparisons are on.
pub const IF_NODE_P: f64 = 0.05;
/// Chance a grow branch terminates early.
const GROW_TERMINATE_P: f64 = 0.25;

/// Chance a leaf is `prev` when recurrence is enabled. Kept low: the
/// terminal is a whole extra dimension of the search.
pub const PREV_P: f64 = 0.2;
/// Chance the `^` form is n^k / k^n / (expr)^n.
const POW_NK_P: f64 = 0.45;
const POW_KN_P: f64 = 0.90;
/// Chance, with the `(expr)^k` option on, that a `^` node uses a compound
/// constant side instead of the plain forms.
pub const POW_EXPR_BASE_P: f64 = 0.25;
/// Chance, with the conjugate-pair chip on, that a node is a Binet pair.
const CONJ_PAIR_P: f64 = 0.08;
/// Chance, with the sum chip on, that a node is a sum over k = 1..n.
const SUM_P: f64 = 0.1;

/// The random source the grammar draws from.
pub trait Rng {
    /// Uniform float in `[0, 1)`.
    fn random(&mut self) -> f64;
    /// Uniform integer in `0..n` (`n > 0`).
    fn randbelow(&mut self, n: usize) -> usize;

    /// Inclusive integer range, like Python's `randint`.
    fn randint(&mut self, a: i64, b: i64) -> i64 {
        // all grammar ranges are tiny positive widths
        let width = usize::try_from(b - a + 1).unwrap_or(1);
        a + i64::try_from(self.randbelow(width)).unwrap_or(0)
    }
    /// Element of a non-empty slice.
    fn choice<'a, T>(&mut self, seq: &'a [T]) -> &'a T {
        &seq[self.randbelow(seq.len())]
    }
    /// `-1` or `1`.
    fn sign(&mut self) -> f64 {
        if self.randbelow(2) == 0 { -1.0 } else { 1.0 }
    }
    /// Uniform float in `[lo, hi)`, like Python's `random.uniform`.
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.random()
    }
    /// Gaussian sample, like Python's `random.gauss`.
    fn gauss(&mut self, mu: f64, sigma: f64) -> f64 {
        // Box-Muller; exact parity with Python's `gauss` comes from PyRng
        // overriding this with its cached polar algorithm.
        let u1 = 1.0 - self.random();
        let u2 = self.random();
        mu + sigma * (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// `splitmix64`-seeded `xoshiro`-style generator: fast, no dependencies.
/// Distinct from Python's stream on purpose - only [`PyRng`] matches it.
#[derive(Debug, Clone)]
pub struct StdRng {
    state: u64,
}

impl StdRng {
    /// Deterministic generator for a seed (0 is remapped to a non-zero state).
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self { state: if seed == 0 { 1 } else { seed } }
    }

    fn next_u64(&mut self) -> u64 {
        // splitmix64: tiny state, good enough for a search engine.
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

impl Rng for StdRng {
    fn random(&mut self) -> f64 {
        // 53-bit float like Python's random()
        ((self.next_u64() >> 11) as f64) / (1u64 << 53) as f64
    }

    fn randbelow(&mut self, n: usize) -> usize {
        debug_assert!(n > 0);
        // Lemire's multiply-shift with rejection: unbiased, one draw
        // most of the time.
        let n = n as u64;
        let mut x = self.next_u64();
        let mut m = u128::from(x) * u128::from(n);
        let mut low = m as u64;
        if low < n {
            let threshold = n.wrapping_neg() % n;
            while low < threshold {
                x = self.next_u64();
                m = u128::from(x) * u128::from(n);
                low = m as u64;
            }
        }
        (m >> 64) as usize
    }
}

/// A re-implementation of Python's `random.Random` (MT19937 + the
/// `_randbelow` rejection loop), so a Rust test regenerates the exact
/// stream a Python script recorded.
#[derive(Debug, Clone)]
pub struct PyRng {
    mt: [u32; 624],
    index: usize,
    /// Second polar-method gaussian, like Python's `Random.gauss_next`.
    gauss_next: Option<f64>,
}

impl PyRng {
    /// `random.Random(seed)`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let mut rng = Self { mt: [0; 624], index: 624, gauss_next: None };
        rng.seed_int(seed);
        rng
    }

    fn init_genrand(&mut self, s: u32) {
        self.mt[0] = s;
        for i in 1..624 {
            let prev = self.mt[i - 1];
            self.mt[i] = 1_812_433_253u32.wrapping_mul(prev ^ (prev >> 30)).wrapping_add(i as u32);
        }
        self.index = 624;
    }

    /// Seeding for an int: `init_by_array` over the integer's
    /// little-endian 32-bit digits (leading zero words dropped).
    fn seed_int(&mut self, seed: u64) {
        let mut key = Vec::new();
        let mut s = seed;
        loop {
            key.push((s & 0xFFFF_FFFF) as u32);
            s >>= 32;
            if s == 0 {
                break;
            }
        }
        self.init_by_array(&key);
    }

    fn init_by_array(&mut self, init_key: &[u32]) {
        self.init_genrand(19_650_218);
        let mut i = 1usize;
        let mut j = 0usize;
        for _ in 0..624.max(init_key.len()) {
            let prev = self.mt[i - 1];
            let x = (prev ^ (prev >> 30)).wrapping_mul(1_664_525);
            self.mt[i] = (self.mt[i] ^ x).wrapping_add(init_key[j]).wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= 624 {
                self.mt[0] = self.mt[623];
                i = 1;
            }
            if j >= init_key.len() {
                j = 0;
            }
        }
        for _ in 0..623 {
            let prev = self.mt[i - 1];
            let x = (prev ^ (prev >> 30)).wrapping_mul(1_566_083_941);
            self.mt[i] = (self.mt[i] ^ x).wrapping_sub(i as u32);
            i += 1;
            if i >= 624 {
                self.mt[0] = self.mt[623];
                i = 1;
            }
        }
        self.mt[0] = 0x8000_0000u32;
        self.index = 624;
    }

    fn genrand_uint32(&mut self) -> u32 {
        const MATRIX_A: u32 = 0x9908_b0df;
        const UPPER_MASK: u32 = 0x8000_0000;
        const LOWER_MASK: u32 = 0x7fff_ffff;
        if self.index >= 624 {
            // CPython's twist: it uses the mt[] values as they are being
            // overwritten, so mt[kk + 397] here is the ALREADY twisted one
            // for kk >= 227 - a plain in-place loop reproduces that.
            for kk in 0..624 {
                let y = (self.mt[kk] & UPPER_MASK) | (self.mt[(kk + 1) % 624] & LOWER_MASK);
                let mut mag = y >> 1;
                if y & 1 != 0 {
                    mag ^= MATRIX_A;
                }
                self.mt[kk] = self.mt[(kk + 397) % 624] ^ mag;
            }
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// `getrandbits(k)` for k up to 64, little-endian words like `CPython`.
    fn getrandbits(&mut self, k: u32) -> u64 {
        if k <= 32 {
            u64::from(self.genrand_uint32()) >> (32 - k)
        } else {
            let lo = u64::from(self.genrand_uint32());
            let hi = u64::from(self.genrand_uint32()) >> (64 - k);
            (hi << 32) | lo
        }
    }
}

impl Rng for PyRng {
    fn random(&mut self) -> f64 {
        let a = u64::from(self.genrand_uint32()) >> 5;
        let b = u64::from(self.genrand_uint32()) >> 6;
        ((a << 26) + b) as f64 / (1u64 << 53) as f64
    }

    fn randbelow(&mut self, n: usize) -> usize {
        debug_assert!(n > 0);
        let n = n as u64;
        // CPython: k = n.bit_length() (NOT (n-1).bit_length())
        let k = 64 - n.leading_zeros();
        let mut r = self.getrandbits(k);
        while r >= n {
            r = self.getrandbits(k);
        }
        r as usize
    }

    /// Python's `random.gauss` (the polar method with a cached second
    /// value) needs mutable state, so `PyRng` keeps the cache here.
    fn gauss(&mut self, mu: f64, sigma: f64) -> f64 {
        if let Some(z) = self.gauss_next.take() {
            return mu + z * sigma;
        }
        loop {
            let x2pi = self.random() * 2.0 * std::f64::consts::PI;
            let g2rad = (-2.0 * (1.0 - self.random()).ln()).sqrt();
            let z = g2rad * x2pi.cos();
            self.gauss_next = Some(g2rad * x2pi.sin());
            if z != 0.0 {
                return mu + z * sigma;
            }
            // z == 0: Python draws again (a zero would bias the tail).
            self.gauss_next = None;
        }
    }
}

/// Whether comparisons in the op set make `If` legal.
#[must_use]
pub fn if_enabled(ops: &[BinOpKind]) -> bool {
    ops.iter().any(|op| CMP_OPS.contains(op))
}

/// `^` legality: a constant on either side (n^k / k^(expr)) or an
/// exponent of exactly n ((expr)^n - Pell/Lucas - including bare n^n).
/// Still banned: an arbitrary base with an arbitrary non-n exponent.
#[must_use]
pub fn pow_legal(left: &Node, right: &Node) -> bool {
    matches!(left, Node::Const(_)) || matches!(right, Node::Const(_) | Node::Var)
}

/// `^` legality with the `(expr)^k` option: when `expr_base` is on, a
/// compound constant expression counts as the constant side, so
/// `(n+1)^(2+1)` and `(1+sqrt(2))^n` are legal. Two non-constant sides
/// are still banned.
#[must_use]
pub fn pow_legal_opt(left: &Node, right: &Node, expr_base: bool) -> bool {
    if !expr_base {
        return pow_legal(left, right);
    }
    matches!(right, Node::Var) || left.is_const_expr() || right.is_const_expr()
}

/// A small constant expression such as `1+sqrt(2)` or `(1+sqrt(5))/2`,
/// built only from enabled operators and functions.
fn const_expr(
    rng: &mut impl Rng,
    depth: usize,
    ops: &[BinOpKind],
    funcs: &[UnaryFn],
    specials: &[f64],
) -> Node {
    if depth == 0 {
        return rand_const(rng, specials);
    }
    let mut arms: Vec<u8> = vec![0, 0]; // bias toward a plain constant
    if funcs.contains(&UnaryFn::Sqrt) {
        arms.push(1);
    }
    if ops.contains(&BinOpKind::Add) {
        arms.push(2);
    }
    if ops.contains(&BinOpKind::Div) {
        arms.push(3);
    }
    if ops.contains(&BinOpKind::Mul) {
        arms.push(4);
    }
    match *rng.choice(&arms) {
        1 => Node::UnOp(UnaryFn::Sqrt, Box::new(const_expr(rng, depth - 1, ops, funcs, specials))),
        2 => Node::binop(
            BinOpKind::Add,
            Node::Const(1.0),
            const_expr(rng, depth - 1, ops, funcs, specials),
        ),
        3 => Node::binop(
            BinOpKind::Div,
            const_expr(rng, depth - 1, ops, funcs, specials),
            Node::Const(2.0),
        ),
        4 => Node::binop(
            BinOpKind::Mul,
            const_expr(rng, depth - 1, ops, funcs, specials),
            Node::Const(0.5),
        ),
        _ => rand_const(rng, specials),
    }
}

/// A Binet-style conjugate pair of powers: the roots `(p ± sqrt(d))/2` of
/// `x^2 - p x + (p^2 - d)/4` raised to n and either summed (Lucas-like) or
/// subtracted and divided by `sqrt(d)` (Pell-like: `(u^n - v^n)/(u - v)`).
/// Both terms share the same `p`/`d`, so a mutation tunes the pair together.
fn conj_pair(rng: &mut impl Rng) -> Node {
    let p = rng.randint(-4, 4) as f64;
    let d = *rng.choice(&[2.0, 3.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0]);
    let a = Node::Const(p / 2.0);
    let root = Node::UnOp(UnaryFn::Sqrt, Box::new(Node::Const(d)));
    let b = Node::binop(BinOpKind::Div, root.clone(), Node::Const(2.0));
    let up =
        Node::binop(BinOpKind::Pow, Node::binop(BinOpKind::Add, a.clone(), b.clone()), Node::Var);
    let down = Node::binop(BinOpKind::Pow, Node::binop(BinOpKind::Sub, a, b), Node::Var);
    if rng.random() < 0.5 {
        Node::binop(BinOpKind::Add, up, down)
    } else {
        Node::binop(BinOpKind::Div, Node::binop(BinOpKind::Sub, up, down), root)
    }
}

/// A constant from the terminal pool: specials, large, halves, small ints.
#[must_use]
pub fn rand_const(rng: &mut impl Rng, specials: &[f64]) -> Node {
    if !specials.is_empty() && rng.random() < SPECIAL_CONST_P {
        return Node::Const(*rng.choice(specials));
    }
    let roll = rng.random();
    if roll < LARGE_CONST_P {
        return Node::Const(rng.choice(&LARGE_CONSTS) * rng.sign());
    }
    if roll < LARGE_CONST_P + HALF_CONST_P {
        return Node::Const(*rng.choice(&HALF_CONSTS));
    }
    Node::Const(rng.randint(CONST_RANGE.0, CONST_RANGE.1) as f64)
}

/// Constant exponent for the n^k form.
#[must_use]
pub fn rand_exp(rng: &mut impl Rng) -> Node {
    Node::Const(rng.randint(EXP_RANGE.0, EXP_RANGE.1) as f64)
}

/// Constant base for the k^n form.
#[must_use]
pub fn rand_base(rng: &mut impl Rng) -> Node {
    Node::Const(rng.randint(BASE_RANGE.0, BASE_RANGE.1) as f64)
}

/// `fact` of a random subtree is junk almost always: keep it only on a
/// bare variable or a small non-negative integer constant.
fn wrap_func(name: UnaryFn, child: Node) -> Node {
    if name != UnaryFn::Fact {
        return Node::UnOp(name, Box::new(child));
    }
    match &child {
        Node::Var => Node::UnOp(name, Box::new(child)),
        Node::Const(v) if (0.0..=170.0).contains(v) && v.fract() == 0.0 => {
            Node::UnOp(name, Box::new(child))
        }
        _ => child,
    }
}

/// Random tree of depth at most `max_depth`; `full` builds op nodes to the
/// limit, `grow` may terminate a branch early. A depth of 1 is a leaf.
/// `recur` enables the `prev` terminal (the previous term's value);
/// `expr_base` lets a `^` node put a compound constant expression on one
/// side (`(expr)^k`); `binet` lets a node be a conjugate pair of powers.
#[must_use]
#[allow(clippy::fn_params_excessive_bools)] // grammar feature flags, not state
pub fn random_tree(
    rng: &mut impl Rng,
    max_depth: usize,
    grow: bool,
    ops: &[BinOpKind],
    funcs: &[UnaryFn],
    specials: &[f64],
    recur: bool,
    expr_base: bool,
    binet: bool,
    sum: bool,
) -> Node {
    if max_depth <= 1 || (grow && rng.random() < GROW_TERMINATE_P) {
        if recur && rng.random() < PREV_P {
            return Node::Prev;
        }
        return if rng.random() < 0.5 { Node::Var } else { rand_const(rng, specials) };
    }
    if binet
        && max_depth >= 3
        && ops.contains(&BinOpKind::Pow)
        && funcs.contains(&UnaryFn::Sqrt)
        && rng.random() < CONJ_PAIR_P
    {
        return conj_pair(rng);
    }
    if sum && max_depth >= 3 && rng.random() < SUM_P {
        let body = random_tree(
            rng,
            max_depth - 1,
            grow,
            ops,
            funcs,
            specials,
            recur,
            expr_base,
            binet,
            sum,
        );
        return Node::Sum(Box::new(body));
    }
    if !funcs.is_empty() && rng.random() < UNARY_NODE_P {
        let name = *rng.choice(funcs);
        let child = random_tree(
            rng,
            max_depth - 1,
            grow,
            ops,
            funcs,
            specials,
            recur,
            expr_base,
            binet,
            sum,
        );
        return wrap_func(name, child);
    }
    if if_enabled(ops) && max_depth >= 3 && rng.random() < IF_NODE_P {
        let cmp_ops: Vec<BinOpKind> =
            ops.iter().copied().filter(|op| CMP_OPS.contains(op)).collect();
        let cond = Node::binop(
            *rng.choice(&cmp_ops),
            random_tree(
                rng,
                max_depth - 2,
                grow,
                ops,
                funcs,
                specials,
                recur,
                expr_base,
                binet,
                sum,
            ),
            random_tree(
                rng,
                max_depth - 2,
                grow,
                ops,
                funcs,
                specials,
                recur,
                expr_base,
                binet,
                sum,
            ),
        );
        let then = random_tree(
            rng,
            max_depth - 1,
            grow,
            ops,
            funcs,
            specials,
            recur,
            expr_base,
            binet,
            sum,
        );
        let otherwise = random_tree(
            rng,
            max_depth - 1,
            grow,
            ops,
            funcs,
            specials,
            recur,
            expr_base,
            binet,
            sum,
        );
        return Node::If(Box::new(cond), Box::new(then), Box::new(otherwise));
    }
    let op = *rng.choice(ops);
    if op == BinOpKind::Pow {
        // The (expr)^k option only enriches the constant side of the
        // existing three shapes; it never replaces an arm.
        let want_compound = expr_base && rng.random() < POW_EXPR_BASE_P;
        let r = rng.random();
        if r < POW_NK_P {
            let left = random_tree(
                rng,
                max_depth - 1,
                grow,
                ops,
                funcs,
                specials,
                recur,
                expr_base,
                binet,
                sum,
            );
            let exponent = if want_compound {
                const_expr(rng, 2, ops, funcs, specials)
            } else {
                rand_exp(rng)
            };
            return Node::binop(op, left, exponent);
        }
        if r < POW_KN_P {
            // draw order matters: Python draws the base constant first
            let base = if want_compound {
                const_expr(rng, 2, ops, funcs, specials)
            } else {
                rand_base(rng)
            };
            let right = random_tree(
                rng,
                max_depth - 1,
                grow,
                ops,
                funcs,
                specials,
                recur,
                expr_base,
                binet,
                sum,
            );
            return Node::binop(op, base, right);
        }
        let left = if want_compound {
            const_expr(rng, 2, ops, funcs, specials)
        } else {
            random_tree(
                rng,
                max_depth - 1,
                grow,
                ops,
                funcs,
                specials,
                recur,
                expr_base,
                binet,
                sum,
            )
        };
        return Node::binop(op, left, Node::Var);
    }
    let left =
        random_tree(rng, max_depth - 1, grow, ops, funcs, specials, recur, expr_base, binet, sum);
    let right =
        random_tree(rng, max_depth - 1, grow, ops, funcs, specials, recur, expr_base, binet, sum);
    Node::binop(op, left, right)
}

/// Node at `path`; an overshooting path stops at the terminal it reached.
#[must_use]
pub fn subtree_at(node: &Node, path: &[usize]) -> Node {
    let mut node = node.clone();
    for &step in path {
        node = match node {
            Node::BinOp(_, left, right) => {
                if step == 0 {
                    *left
                } else {
                    *right
                }
            }
            Node::If(cond, then, otherwise) => match step {
                0 => *cond,
                1 => *then,
                _ => *otherwise,
            },
            Node::Neg(child) | Node::UnOp(_, child) => *child,
            terminal => return terminal,
        };
    }
    node
}

/// Functional splice: returns a new tree, never mutates the input.
#[must_use]
pub fn replace_subtree(node: &Node, path: &[usize], new: Node) -> Node {
    if path.is_empty() {
        return new;
    }
    let rest = &path[1..];
    match node {
        Node::BinOp(op, left, right) => {
            if path[0] == 0 {
                Node::binop(*op, replace_subtree(left, rest, new), (**right).clone())
            } else {
                Node::binop(*op, (**left).clone(), replace_subtree(right, rest, new))
            }
        }
        Node::If(cond, then, otherwise) => match path[0] {
            0 => Node::If(
                Box::new(replace_subtree(cond, rest, new)),
                then.clone(),
                otherwise.clone(),
            ),
            1 => Node::If(
                cond.clone(),
                Box::new(replace_subtree(then, rest, new)),
                otherwise.clone(),
            ),
            _ => Node::If(
                cond.clone(),
                then.clone(),
                Box::new(replace_subtree(otherwise, rest, new)),
            ),
        },
        Node::UnOp(name, child) if path[0] == 0 => {
            Node::UnOp(*name, Box::new(replace_subtree(child, rest, new)))
        }
        Node::Neg(child) if path[0] == 0 => Node::Neg(Box::new(replace_subtree(child, rest, new))),
        other => other.clone(),
    }
}

/// Path to a node chosen uniformly among ALL nodes (preorder), by a single
/// counting descent - the hot-loop form of "list every path, pick one".
#[must_use]
pub fn random_path(rng: &mut impl Rng, node: &Node) -> Vec<usize> {
    let mut k = rng.randbelow(node.size());
    let mut node = node.clone();
    let mut path = Vec::new();
    while k > 0 {
        k -= 1;
        match node {
            Node::BinOp(_, left, right) => {
                let left_size = left.size();
                if k < left_size {
                    node = *left;
                    path.push(0);
                } else {
                    k -= left_size;
                    node = *right;
                    path.push(1);
                }
            }
            Node::If(cond, then, otherwise) => {
                let cond_size = cond.size();
                let then_size = then.size();
                if k < cond_size {
                    node = *cond;
                    path.push(0);
                } else if k < cond_size + then_size {
                    k -= cond_size;
                    node = *then;
                    path.push(1);
                } else {
                    k -= cond_size + then_size;
                    node = *otherwise;
                    path.push(2);
                }
            }
            Node::Neg(child) | Node::UnOp(_, child) => {
                node = *child;
                path.push(0);
            }
            _ => break, // leaf: k was within the subtree, so it is 0 here
        }
    }
    path
}

/// Repair a freshly spliced tree by walking only the splice path: `^` that
/// lost its constant child gets a new constant exponent (or a new operator
/// when `^` is disabled), and a fork's condition is normalized to a
/// comparison.
/// Post-splice repair of `^`: an illegal power is rewritten to n^k.
#[must_use]
pub fn repair_splice(
    node: &Node,
    path: &[usize],
    rng: &mut impl Rng,
    ops: &[BinOpKind],
    expr_base: bool,
) -> Node {
    if path.is_empty() {
        return node.clone(); // the graft point: valid by construction
    }
    let step = path[0];
    let rest = &path[1..];
    match node {
        Node::BinOp(op, left, right) => {
            let (left, right) = if step == 0 {
                (repair_splice(left, rest, rng, ops, expr_base), (**right).clone())
            } else {
                ((**left).clone(), repair_splice(right, rest, rng, ops, expr_base))
            };
            if *op == BinOpKind::Pow {
                if !ops.contains(&BinOpKind::Pow) {
                    return Node::binop(*rng.choice(ops), left, right);
                }
                if !pow_legal_opt(&left, &right, expr_base) {
                    return Node::binop(*op, left, rand_exp(rng));
                }
            }
            Node::binop(*op, left, right)
        }
        Node::If(cond, then, otherwise) => {
            let cond = if step == 0 {
                repair_splice(cond, rest, rng, ops, expr_base)
            } else {
                (**cond).clone()
            };
            let then = if step == 1 {
                repair_splice(then, rest, rng, ops, expr_base)
            } else {
                (**then).clone()
            };
            let otherwise = if step == 2 {
                repair_splice(otherwise, rest, rng, ops, expr_base)
            } else {
                (**otherwise).clone()
            };
            let cond = if matches!(&cond, Node::BinOp(op, _, _) if CMP_OPS.contains(op)) {
                cond
            } else {
                Node::binop(BinOpKind::Gt, cond, Node::Const(0.0))
            };
            Node::If(Box::new(cond), Box::new(then), Box::new(otherwise))
        }
        Node::UnOp(name, child) => {
            Node::UnOp(*name, Box::new(repair_splice(child, rest, rng, ops, expr_base)))
        }
        Node::Neg(child) => Node::Neg(Box::new(repair_splice(child, rest, rng, ops, expr_base))),
        terminal => terminal.clone(),
    }
}

/// Post-crossover repair: `^` keeps a constant or exactly-n exponent, a
/// disabled function strips to its argument, a disabled comparison strips
/// to its left side, a disabled `If` keeps one branch.
#[must_use]
pub fn ensure_grammar(
    node: &Node,
    rng: &mut impl Rng,
    ops: &[BinOpKind],
    funcs: &[UnaryFn],
    recur: bool,
    expr_base: bool,
    sum: bool,
) -> Node {
    match node {
        Node::BinOp(op, left, right) => {
            let left = ensure_grammar(left, rng, ops, funcs, recur, expr_base, sum);
            let right = ensure_grammar(right, rng, ops, funcs, recur, expr_base, sum);
            if *op == BinOpKind::Pow {
                if !ops.contains(&BinOpKind::Pow) {
                    return Node::binop(*rng.choice(ops), left, right);
                }
                if !pow_legal_opt(&left, &right, expr_base) {
                    return Node::binop(*op, left, rand_exp(rng));
                }
            }
            if CMP_OPS.contains(op) && !ops.contains(op) {
                return left;
            }
            if !ops.contains(op) {
                // Any other disabled operator is replaced, never kept.
                let legal: Vec<BinOpKind> = ops
                    .iter()
                    .copied()
                    .filter(|o| *o != BinOpKind::Pow || pow_legal_opt(&left, &right, expr_base))
                    .collect();
                if legal.is_empty() {
                    return left;
                }
                return Node::binop(*rng.choice(&legal), left, right);
            }
            Node::binop(*op, left, right)
        }
        Node::If(cond, then, otherwise) => {
            let cond = ensure_grammar(cond, rng, ops, funcs, recur, expr_base, sum);
            let then = ensure_grammar(then, rng, ops, funcs, recur, expr_base, sum);
            let otherwise = ensure_grammar(otherwise, rng, ops, funcs, recur, expr_base, sum);
            if !if_enabled(ops) {
                return then;
            }
            let cond = if matches!(&cond, Node::BinOp(op, _, _) if CMP_OPS.contains(op)) {
                cond
            } else {
                Node::binop(BinOpKind::Gt, cond, Node::Const(0.0))
            };
            Node::If(Box::new(cond), Box::new(then), Box::new(otherwise))
        }
        Node::UnOp(name, child) => {
            let child = ensure_grammar(child, rng, ops, funcs, recur, expr_base, sum);
            if !funcs.contains(name) {
                return child;
            }
            Node::UnOp(*name, Box::new(child))
        }
        Node::Sum(child) => {
            let child = ensure_grammar(child, rng, ops, funcs, recur, expr_base, sum);
            if !sum {
                return child;
            }
            Node::Sum(Box::new(child))
        }
        Node::Neg(child) => {
            Node::Neg(Box::new(ensure_grammar(child, rng, ops, funcs, recur, expr_base, sum)))
        }
        // A disabled feature is repaired, never kept.
        Node::Prev if !recur => Node::Var,
        terminal => terminal.clone(),
    }
}

/// Ramped half-and-half initial population: depths cycle 2..=max depth,
/// alternating full/grow.
#[must_use]
#[allow(clippy::fn_params_excessive_bools)] // one bool per grammar chip
pub fn initial_population(
    rng: &mut impl Rng,
    pop_size: usize,
    max_depth: usize,
    ops: &[BinOpKind],
    funcs: &[UnaryFn],
    specials: &[f64],
    recur: bool,
    expr_base: bool,
    binet: bool,
    sum: bool,
) -> Vec<Node> {
    let depths: Vec<usize> = (2..=max_depth).collect();
    (0..pop_size)
        .map(|i| {
            let grow = i % 2 != 0;
            random_tree(
                rng,
                depths[i % depths.len()],
                grow,
                ops,
                funcs,
                specials,
                recur,
                expr_base,
                binet,
                sum,
            )
        })
        .collect()
}

/// Replace a random subtree with a fresh random one, then repair.
#[must_use]
#[allow(clippy::fn_params_excessive_bools)] // one bool per grammar chip
pub fn subtree_mutation(
    rng: &mut impl Rng,
    tree: &Node,
    max_depth: usize,
    ops: &[BinOpKind],
    funcs: &[UnaryFn],
    specials: &[f64],
    recur: bool,
    expr_base: bool,
    binet: bool,
    sum: bool,
) -> Node {
    let path = random_path(rng, tree);
    let budget = max_depth.saturating_sub(path.len()).max(1);
    let replacement =
        random_tree(rng, budget.min(3), true, ops, funcs, specials, recur, expr_base, binet, sum);
    let spliced = replace_subtree(tree, &path, replacement);
    repair_splice(&spliced, &path, rng, ops, expr_base)
}

/// Replace a random subtree with a terminal (the post-solution shrink
/// phase needs active shortening, not lucky crossovers).
#[must_use]
pub fn shrink_mutation(rng: &mut impl Rng, tree: &Node, specials: &[f64]) -> Node {
    let path = random_path(rng, tree);
    let replacement = if rng.random() < 0.7 { Node::Var } else { rand_const(rng, specials) };
    let spliced = replace_subtree(tree, &path, replacement);
    repair_splice(&spliced, &path, rng, &BINARY_OPS, false)
}

/// Swap one node in place: a constant value, an operator (with the `^`
/// rule re-checked), a function choice, or a small simplifying move.
#[must_use]
pub fn point_mutation(
    rng: &mut impl Rng,
    tree: &Node,
    ops: &[BinOpKind],
    funcs: &[UnaryFn],
    specials: &[f64],
) -> Node {
    let path = random_path(rng, tree);
    let target = subtree_at(tree, &path);
    let new = match target {
        Node::Const(_) | Node::Var => rand_const(rng, specials),
        Node::BinOp(_, left, right) => {
            let op = *rng.choice(ops);
            if op == BinOpKind::Pow && !pow_legal(&left, &right) {
                Node::binop(op, *left, rand_exp(rng))
            } else {
                Node::binop(op, *left, *right)
            }
        }
        // Swap the branches: the cheapest restructure of a fork.
        Node::If(cond, then, otherwise) => Node::If(cond, otherwise, then),
        // prev is a terminal; drop it to n when mutated.
        Node::Prev => Node::Var,
        Node::UnOp(_, child) => {
            if funcs.is_empty() {
                *child
            } else {
                Node::UnOp(*rng.choice(funcs), child)
            }
        }
        Node::Neg(child) | Node::Sum(child) => *child,
    };
    // Mirrors Python exactly: no repair here. A swapped-in node can leave
    // an illegal ^ under a parent or a non-comparison in a fork's cond
    // slot; `ensure_grammar` fixes that when a caller asks for it (the
    // parity fixture records both the raw and the repaired tree).
    replace_subtree(tree, &path, new)
}

/// Subtree swap between two parents; retries for the depth limit, falls
/// back to a copy of `a`. `funcs`/`specials` are part of the uniform
/// operator signature so the GP call sites stay symmetric (the splice
/// itself needs only `ops`).
#[must_use]
pub fn crossover(
    rng: &mut impl Rng,
    a: &Node,
    b: &Node,
    max_depth: usize,
    ops: &[BinOpKind],
    _funcs: &[UnaryFn],
    _specials: &[f64],
) -> Node {
    for _ in 0..6 {
        let path = random_path(rng, a);
        let donor = subtree_at(b, &random_path(rng, b));
        let child = replace_subtree(a, &path, donor);
        let child = repair_splice(&child, &path, rng, ops, false);
        if child.depth() <= max_depth {
            return child;
        }
    }
    a.clone()
}

/// Structural jump: wrap the whole tree in a new root operation.
#[must_use]
#[allow(clippy::fn_params_excessive_bools)] // one bool per grammar chip
pub fn root_mutation(
    rng: &mut impl Rng,
    tree: &Node,
    ops: &[BinOpKind],
    funcs: &[UnaryFn],
    specials: &[f64],
    recur: bool,
    expr_base: bool,
    binet: bool,
    sum: bool,
) -> Node {
    if !funcs.is_empty() && rng.random() < 0.5 {
        return Node::UnOp(*rng.choice(funcs), Box::new(tree.clone()));
    }
    let op = *rng.choice(ops);
    if op == BinOpKind::Pow {
        let r = rng.random();
        if r < 0.4 {
            return Node::binop(op, tree.clone(), rand_exp(rng));
        }
        if r < 0.8 {
            return Node::binop(op, rand_base(rng), tree.clone());
        }
        return Node::binop(op, tree.clone(), Node::Var);
    }
    let other = random_tree(rng, 2, true, ops, funcs, specials, recur, expr_base, binet, sum);
    if rng.random() < 0.5 {
        Node::binop(op, tree.clone(), other)
    } else {
        Node::binop(op, other, tree.clone())
    }
}

/// π or e for the picker token, `None` for anything else.
#[must_use]
pub fn special_value(token: &str) -> Option<f64> {
    match token {
        "pi" => Some(PI),
        "e" => Some(E),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ops_all() -> Vec<BinOpKind> {
        BINARY_OPS.iter().copied().chain(CMP_OPS).collect()
    }

    #[test]
    fn random_trees_respect_pow_legality() {
        let mut rng = StdRng::new(1);
        let ops = ops_all();
        for i in 0..2000 {
            let tree = random_tree(
                &mut rng,
                2 + i % 5,
                i % 2 == 0,
                &ops,
                &[],
                &[],
                false,
                false,
                false,
                false,
            );
            check_pow(&tree);
        }
    }

    fn check_pow(node: &Node) {
        match node {
            Node::BinOp(BinOpKind::Pow, left, right) => assert!(pow_legal(left, right)),
            Node::BinOp(_, left, right) => {
                check_pow(left);
                check_pow(right);
            }
            Node::If(c, t, o) => {
                assert!(matches!(**c, Node::BinOp(op, _, _) if CMP_OPS.contains(&op)));
                check_pow(c);
                check_pow(t);
                check_pow(o);
            }
            Node::Neg(c) | Node::UnOp(_, c) => check_pow(c),
            _ => {}
        }
    }

    #[test]
    fn prev_is_drawn_only_with_recurrence() {
        let mut rng = StdRng::new(7);
        let mut seen = false;
        for _ in 0..2000 {
            let tree =
                random_tree(&mut rng, 4, true, &BINARY_OPS, &[], &[], true, false, false, false);
            seen |= tree.contains_prev();
        }
        assert!(seen, "recurrence never drew prev");
        let mut rng = StdRng::new(7);
        for _ in 0..2000 {
            let tree =
                random_tree(&mut rng, 4, true, &BINARY_OPS, &[], &[], false, false, false, false);
            assert!(!tree.contains_prev());
        }
        // A disabled feature is repaired, not kept.
        let with_prev = Node::binop(BinOpKind::Add, Node::Prev, Node::Var);
        assert!(
            !ensure_grammar(&with_prev, &mut rng, &BINARY_OPS, &[], false, false, false)
                .contains_prev()
        );
        assert!(
            ensure_grammar(&with_prev, &mut rng, &BINARY_OPS, &[], true, false, false)
                .contains_prev()
        );
    }

    #[test]
    #[allow(clippy::many_single_char_names)] // a, b, x, y are the pair's parts
    fn conjugate_pairs_appear_only_with_the_chip() {
        fn two_terms(l: &Node, r: &Node) -> bool {
            match (l, r) {
                (Node::BinOp(BinOpKind::Pow, a, ea), Node::BinOp(BinOpKind::Pow, b, eb)) => {
                    matches!(**ea, Node::Var)
                        && matches!(**eb, Node::Var)
                        && matches!(
                            (&**a, &**b),
                            (Node::BinOp(BinOpKind::Add, x, y), Node::BinOp(BinOpKind::Sub, x2, y2))
                                if x == x2 && y == y2
                        )
                }
                _ => false,
            }
        }
        fn count(node: &Node) -> usize {
            match node {
                Node::BinOp(BinOpKind::Add, l, r) if two_terms(l, r) => 1,
                Node::BinOp(BinOpKind::Div, num, den) => {
                    let pair = matches!(&**num, Node::BinOp(BinOpKind::Sub, l, r) if two_terms(l, r))
                        && matches!(&**den, Node::UnOp(UnaryFn::Sqrt, _));
                    if pair {
                        return 1;
                    }
                    count(num) + count(den)
                }
                Node::BinOp(_, l, r) => count(l) + count(r),
                Node::If(c, t, o) => count(c) + count(t) + count(o),
                Node::Neg(c) | Node::UnOp(_, c) => count(c),
                _ => 0,
            }
        }
        let funcs = [UnaryFn::Sqrt];
        let mut rng = StdRng::new(17);
        let mut pairs = 0;
        for _ in 0..2000 {
            pairs += count(&random_tree(
                &mut rng,
                5,
                true,
                &BINARY_OPS,
                &funcs,
                &[],
                false,
                false,
                true,
                false,
            ));
        }
        assert!(pairs > 0, "the conjugate chip never drew a pair");
        let mut rng = StdRng::new(17);
        for _ in 0..2000 {
            let tree = random_tree(
                &mut rng,
                5,
                true,
                &BINARY_OPS,
                &funcs,
                &[],
                false,
                false,
                false,
                false,
            );
            assert_eq!(count(&tree), 0);
        }
    }

    #[test]
    fn expr_base_allows_compound_constant_sides() {
        fn walk(node: &Node, compound: &mut usize) {
            match node {
                Node::BinOp(BinOpKind::Pow, left, right) => {
                    assert!(pow_legal_opt(left, right, true));
                    if (left.is_const_expr() && !matches!(**left, Node::Const(_)))
                        || (right.is_const_expr() && !matches!(**right, Node::Const(_)))
                    {
                        *compound += 1;
                    }
                    walk(left, compound);
                    walk(right, compound);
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
        let ops =
            vec![BinOpKind::Add, BinOpKind::Sub, BinOpKind::Mul, BinOpKind::Div, BinOpKind::Pow];
        let funcs = vec![UnaryFn::Sqrt];
        let mut rng = StdRng::new(11);
        let mut compound = 0;
        for i in 0..2000 {
            let tree = random_tree(
                &mut rng,
                3 + i % 4,
                true,
                &ops,
                &funcs,
                &[],
                false,
                true,
                false,
                false,
            );
            walk(&tree, &mut compound);
        }
        assert!(compound > 0, "the (expr)^k option never drew a compound constant");
        // Off is the old rule, and the old rule rejects compound exponents.
        let monster = Node::binop(
            BinOpKind::Pow,
            Node::binop(BinOpKind::Add, Node::Var, Node::Const(1.0)),
            Node::binop(BinOpKind::Add, Node::Const(2.0), Node::Const(1.0)),
        );
        assert!(matches!(&monster, Node::BinOp(_, left, right)
            if !pow_legal(left, right) && pow_legal_opt(left, right, true)));
        let mut rng = StdRng::new(3);
        let repaired = ensure_grammar(&monster, &mut rng, &ops, &funcs, false, false, false);
        assert!(
            matches!(&repaired, Node::BinOp(_, _, right) if matches!(**right, Node::Const(_))),
            "off: the exponent is repaired to a constant"
        );
        let kept = ensure_grammar(&monster, &mut rng, &ops, &funcs, false, true, false);
        assert_eq!(kept, monster, "on: a compound constant exponent is kept");
    }

    #[test]
    fn random_path_finds_every_node() {
        // path -> subtree round trip for every node index
        let tree = random_tree(
            &mut StdRng::new(3),
            5,
            false,
            &BINARY_OPS,
            &[],
            &[],
            false,
            false,
            false,
            false,
        );
        let mut rng = StdRng::new(5);
        for _ in 0..200 {
            let path = random_path(&mut rng, &tree);
            let sub = subtree_at(&tree, &path);
            assert_eq!(replace_subtree(&tree, &path, sub.clone()), tree);
            assert!(sub.size() >= 1);
        }
    }

    #[test]
    fn simplify_combines_like_python() {
        // Verified against CPython 3.13 (engine.nodes.simplify):
        // "n + 0" stays "n + 0" (the sum builder keeps a zero constant),
        // "n * 1" -> "n", "n + n" -> "2 * n", "n * 0.5 * n" -> "0.5 * n ^ 2".
        use crate::nodes::simplify;
        assert_eq!(
            simplify(&Node::binop(BinOpKind::Add, Node::Var, Node::Const(0.0)), &BINARY_OPS),
            Node::binop(BinOpKind::Add, Node::Var, Node::Const(0.0))
        );
        assert_eq!(
            simplify(&Node::binop(BinOpKind::Mul, Node::Var, Node::Const(1.0)), &BINARY_OPS),
            Node::Var
        );
        let two_n = Node::binop(BinOpKind::Mul, Node::Const(2.0), Node::Var);
        assert_eq!(
            simplify(&Node::binop(BinOpKind::Add, Node::Var, Node::Var), &BINARY_OPS),
            two_n
        );
        let sq = Node::binop(
            BinOpKind::Mul,
            Node::Const(0.5),
            Node::binop(BinOpKind::Pow, Node::Var, Node::Const(2.0)),
        );
        let nested = Node::binop(
            BinOpKind::Mul,
            Node::Var,
            Node::binop(BinOpKind::Mul, Node::Const(0.5), Node::Var),
        );
        assert_eq!(simplify(&nested, &BINARY_OPS), sq);
    }

    #[test]
    fn py_rng_matches_python() {
        // Values from CPython 3.13: r = random.Random(7); r.random(),
        // r.randint(1, 20), r.choice(["a","b","c"]), r.random().
        let mut rng = PyRng::new(7);
        assert_eq!(rng.random(), 0.323_832_764_833_162_37);
        assert_eq!(rng.randint(1, 20), 5);
        assert_eq!(*rng.choice(&["a", "b", "c"]), "b");
    }

    #[test]
    fn specials_by_token() {
        assert_eq!(special_value("pi"), Some(PI));
        assert_eq!(special_value("e"), Some(E));
        assert_eq!(special_value("nope"), None);
    }

    #[test]
    fn std_rng_is_deterministic_and_in_range() {
        // same seed -> same stream; different seeds -> different values
        let mut a = StdRng::new(42);
        let mut b = StdRng::new(42);
        let mut c = StdRng::new(43);
        let mut differs = false;
        for _ in 0..1000 {
            let x = a.random();
            assert_eq!(x, b.random());
            assert!((0.0..1.0).contains(&x));
            let ya = a.randbelow(7);
            let yb = b.randbelow(7);
            assert_eq!(ya, yb);
            assert!(ya < 7);
            differs |= a.randbelow(1_000_000) != c.randbelow(1_000_000);
            let _ = b.randbelow(1_000_000); // keep b in step with a
        }
        assert!(differs);
    }

    #[test]
    fn sums_are_drawn_only_with_the_chip() {
        let mut rng = StdRng::new(5);
        let mut with = 0;
        for i in 0..200 {
            let tree = random_tree(
                &mut rng,
                5,
                i % 2 == 0,
                &BINARY_OPS,
                &[],
                &[],
                false,
                false,
                false,
                true,
            );
            if matches!(tree, Node::Sum(_)) {
                with += 1;
            }
        }
        assert!(with > 0, "the sum chip never drew a sum");
        let mut rng = StdRng::new(5);
        for i in 0..200 {
            let tree = random_tree(
                &mut rng,
                5,
                i % 2 == 0,
                &BINARY_OPS,
                &[],
                &[],
                false,
                false,
                false,
                false,
            );
            assert!(!matches!(tree, Node::Sum(_)), "sum appeared without the chip");
        }
        // ensure_grammar strips a sum when the chip is off and keeps it on.
        let mut rng = StdRng::new(1);
        let tree = Node::Sum(Box::new(Node::Var));
        assert!(matches!(
            ensure_grammar(&tree, &mut rng, &BINARY_OPS, &[], false, false, true),
            Node::Sum(_)
        ));
        assert!(matches!(
            ensure_grammar(&tree, &mut rng, &BINARY_OPS, &[], false, false, false),
            Node::Var
        ));
    }
}
