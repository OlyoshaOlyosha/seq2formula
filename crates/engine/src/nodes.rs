//! Formula AST: node types, size metrics and JSON serialization.
//!
//! Ported from `engine/nodes.py`. The AST is the single currency of the
//! system: the GP engine breeds trees, the evaluator scores them, and the
//! same JSON form crosses the WebSocket so the page can render formulas
//! with `KaTeX`. Trees are immutable (owned `Box` nodes), which keeps clones
//! cheap to reason about for the diversity/dedupe logic.
//!
//! [`Node`] is the formula tree type.

use serde::{Deserialize, Serialize};
use std::fmt::Write as _;

/// Serialization depth cap: `from_json` is fed WebSocket/JSON data, so a
/// hostile or corrupt payload must not blow the stack.
pub const MAX_JSON_DEPTH: usize = 64;
/// Most fractional digits one constant can be charged for.
pub const MAX_FRACTION_PENALTY: usize = 8;

/// Math constants, mirroring `math.pi` / `math.e` in Python.
pub const PI: f64 = std::f64::consts::PI;
pub const E: f64 = std::f64::consts::E;

/// Grammar v2 unary functions (`UnOp` nodes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UnaryFn {
    Sqrt,
    Cbrt,
    Fact,
    Abs,
    Floor,
    Sin,
    Cos,
    Tan,
    Ln,
    Ceil,
    Atan,
    Asin,
    Acos,
    Exp,
}

impl UnaryFn {
    /// Every variant, in the same order as Python's `UNARY_FUNCS` (`ceil`,
    /// `atan`, `asin`, `acos`, `exp` are appended last so the order of the
    /// older draws does not change).
    pub const ALL: [Self; 14] = [
        Self::Sqrt,
        Self::Cbrt,
        Self::Fact,
        Self::Abs,
        Self::Floor,
        Self::Sin,
        Self::Cos,
        Self::Tan,
        Self::Ln,
        Self::Ceil,
        Self::Atan,
        Self::Asin,
        Self::Acos,
        Self::Exp,
    ];

    /// The token used in JSON and text, e.g. `"sqrt"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sqrt => "sqrt",
            Self::Cbrt => "cbrt",
            Self::Fact => "fact",
            Self::Abs => "abs",
            Self::Floor => "floor",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tan => "tan",
            Self::Ln => "ln",
            Self::Ceil => "ceil",
            Self::Atan => "atan",
            Self::Asin => "asin",
            Self::Acos => "acos",
            Self::Exp => "exp",
        }
    }

    /// Parse from the token; `None` for an unknown name.
    #[must_use]
    pub fn from_str_opt(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|f| f.as_str() == s)
    }
}

/// Binary operators: arithmetic plus the comparison ops (grammar v3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BinOpKind {
    #[serde(rename = "+")]
    Add,
    #[serde(rename = "-")]
    Sub,
    #[serde(rename = "*")]
    Mul,
    #[serde(rename = "/")]
    Div,
    #[serde(rename = "mod")]
    Mod,
    #[serde(rename = "^")]
    Pow,
    /// Comparison `<`, evaluates to 1.0 / 0.0.
    #[serde(rename = "<")]
    Lt,
    /// Comparison `>`, evaluates to 1.0 / 0.0.
    #[serde(rename = ">")]
    Gt,
}

impl BinOpKind {
    /// The token used in JSON and text, e.g. `"+"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Mod => "mod",
            Self::Pow => "^",
            Self::Lt => "<",
            Self::Gt => ">",
        }
    }

    /// Parse from the token; `None` for an unknown operator.
    #[must_use]
    pub fn from_str_opt(s: &str) -> Option<Self> {
        [Self::Add, Self::Sub, Self::Mul, Self::Div, Self::Mod, Self::Pow, Self::Lt, Self::Gt]
            .into_iter()
            .find(|op| op.as_str() == s)
    }

    /// Rendering precedence, mirroring Python's `_PREC`.
    #[must_use]
    const fn prec(self) -> i32 {
        match self {
            Self::Add | Self::Sub | Self::Mod => 1,
            Self::Mul | Self::Div => 2,
            Self::Pow => 4,
            Self::Lt | Self::Gt => 0,
        }
    }
}

/// Formula tree.
#[derive(Debug, Clone, PartialEq)]
pub enum Node {
    Const(f64),
    Var,
    /// The previous term's value (grammar v3 recurrence, opt-in).
    Prev,
    Neg(Box<Node>),
    UnOp(UnaryFn, Box<Node>),
    BinOp(BinOpKind, Box<Node>, Box<Node>),
    If(Box<Node>, Box<Node>, Box<Node>),
    /// Sum over k = 1..n of the body evaluated with the variable set to k
    /// (the `Σ` chip).
    Sum(Box<Node>),
}

impl Node {
    /// Convenience constructor for a binary node.
    #[must_use]
    pub fn binop(op: BinOpKind, left: Node, right: Node) -> Self {
        Self::BinOp(op, Box::new(left), Box::new(right))
    }

    /// Number of nodes in the tree (the parsimony measure).
    #[must_use]
    pub fn size(&self) -> usize {
        match self {
            Self::Const(_) | Self::Var | Self::Prev => 1,
            Self::Neg(child) | Self::UnOp(_, child) | Self::Sum(child) => 1 + child.size(),
            Self::BinOp(_, left, right) => 1 + left.size() + right.size(),
            Self::If(cond, then, otherwise) => 1 + cond.size() + then.size() + otherwise.size(),
        }
    }

    /// Tree depth (a leaf is 1).
    #[must_use]
    pub fn depth(&self) -> usize {
        match self {
            Self::Const(_) | Self::Var | Self::Prev => 1,
            Self::Neg(child) | Self::UnOp(_, child) | Self::Sum(child) => 1 + child.depth(),
            Self::BinOp(_, left, right) => 1 + left.depth().max(right.depth()),
            Self::If(cond, then, otherwise) => {
                1 + cond.depth().max(then.depth()).max(otherwise.depth())
            }
        }
    }

    /// Whether the tree refers to the previous term (needs a recurrence).
    #[must_use]
    pub fn contains_prev(&self) -> bool {
        match self {
            Self::Prev => true,
            Self::Const(_) | Self::Var => false,
            Self::Neg(child) | Self::UnOp(_, child) | Self::Sum(child) => child.contains_prev(),
            Self::BinOp(_, left, right) => left.contains_prev() || right.contains_prev(),
            Self::If(cond, then, otherwise) => {
                cond.contains_prev() || then.contains_prev() || otherwise.contains_prev()
            }
        }
    }

    /// Whether the tree is a constant expression: no variable and no
    /// previous term. Used by the `(expr)^k` option to count a compound
    /// constant as the constant side of `^`.
    #[must_use]
    pub fn is_const_expr(&self) -> bool {
        match self {
            Self::Const(_) => true,
            Self::Var | Self::Prev => false,
            Self::Neg(child) | Self::UnOp(_, child) | Self::Sum(child) => child.is_const_expr(),
            Self::BinOp(_, left, right) => left.is_const_expr() && right.is_const_expr(),
            Self::If(cond, then, otherwise) => {
                cond.is_const_expr() && then.is_const_expr() && otherwise.is_const_expr()
            }
        }
    }

    /// Complexity of a tree: basic arithmetic is cheap, exotic ops and
    /// large constants are expensive. Used for parsimony so the search
    /// prefers `2*n+1` over `(n mod 4)!` or `1000*n/500` even when both
    /// are exact.
    #[must_use]
    pub fn weighted_size(&self) -> f64 {
        match self {
            Self::BinOp(op, left, right) => {
                // Exponentiation is as fundamental as multiplication;
                // modulo is a "patch" operation.
                let weight = if *op == BinOpKind::Mod { 2.0 } else { 1.0 };
                weight + left.weighted_size() + right.weighted_size()
            }
            // A fork is structural overhead like a function call (2.0)
            // and pays for its three subtrees, so degenerate if-branches
            // lose to the bare branch on parsimony.
            Self::If(cond, then, otherwise) => {
                2.0 + cond.weighted_size() + then.weighted_size() + otherwise.weighted_size()
            }
            Self::UnOp(_, child) | Self::Sum(child) => 2.0 + child.weighted_size(),
            Self::Neg(child) => 1.0 + child.weighted_size(),
            Self::Const(value) => const_weight(*value),
            Self::Var | Self::Prev => 1.0,
        }
    }

    /// Extra parsimony for long decimal constants: the digits after the
    /// first decimal one, capped per constant. Specials (π, e) are free
    /// and so are halves - they are primitives, not accidents of folding.
    #[must_use]
    pub fn fraction_penalty(&self) -> f64 {
        match self {
            Self::BinOp(_, left, right) => left.fraction_penalty() + right.fraction_penalty(),
            Self::If(cond, then, otherwise) => {
                cond.fraction_penalty() + then.fraction_penalty() + otherwise.fraction_penalty()
            }
            Self::UnOp(_, child) | Self::Neg(child) | Self::Sum(child) => child.fraction_penalty(),
            Self::Const(value) => {
                if (*value - PI).abs() < 1e-12 || (*value - E).abs() < 1e-12 {
                    return 0.0;
                }
                let text = format!("{value}");
                let digits = text.split_once('.').map_or(0, |(_, frac)| frac.len());
                (digits.saturating_sub(1)).min(MAX_FRACTION_PENALTY) as f64
            }
            Self::Var | Self::Prev => 0.0,
        }
    }

    /// Infix text with minimal parentheses, by precedence. Mirrors
    /// Python's `to_text`.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        self.fmt_into(&mut out, 0);
        out
    }

    fn fmt_into(&self, out: &mut String, parent_prec: i32) {
        match self {
            Self::Const(value) => out.push_str(&num_text(*value)),
            Self::Var => out.push('n'),
            Self::Prev => out.push_str("prev"),
            Self::Sum(child) => {
                let mut text = String::from("sum(k=1..n, ");
                child.fmt_into(&mut text, 0);
                text.push(')');
                if parent_prec > 0 {
                    let _ = write!(out, "({text})");
                } else {
                    out.push_str(&text);
                }
            }
            // Unary minus binds looser than ^ and tighter than * /.
            Self::Neg(child) => {
                out.push('-');
                child.fmt_into(out, NEG_PREC);
            }
            Self::If(cond, then, otherwise) => {
                // Bind loosest: only the root renders without parens,
                // anything combined with an operator wraps the whole fork.
                let mut text = String::new();
                text.push_str("if ");
                cond.fmt_into(&mut text, 0);
                text.push_str(" then ");
                then.fmt_into(&mut text, 1);
                text.push_str(" else ");
                otherwise.fmt_into(&mut text, 1);
                if parent_prec > 0 {
                    let _ = write!(out, "({text})");
                } else {
                    out.push_str(&text);
                }
            }
            Self::UnOp(f, child) => {
                if *f == UnaryFn::Fact {
                    fact_text(child, out);
                    out.push('!');
                } else {
                    let _ = write!(out, "{}(", f.as_str());
                    child.fmt_into(out, 0);
                    out.push(')');
                }
            }
            Self::BinOp(op, left, right) => {
                let mut text = String::new();
                left.fmt_into(&mut text, op.prec());
                // Fold a negative constant into the operator (n + -3 -> n-3).
                let neg_value = if matches!(op, BinOpKind::Add | BinOpKind::Sub) {
                    neg_const(right)
                } else {
                    None
                };
                if let Some(v) = neg_value {
                    text.push_str(if *op == BinOpKind::Add { " - " } else { " + " });
                    text.push_str(&num_text(v.abs()));
                } else {
                    text.push(' ');
                    text.push_str(op.as_str());
                    text.push(' ');
                    right.fmt_into(&mut text, op.prec() + 1);
                }
                if op.prec() < parent_prec {
                    let _ = write!(out, "({text})");
                } else {
                    out.push_str(&text);
                }
            }
        }
    }

    /// Compact JSON form: `c`=const, `n`=var, `~`=neg, `f`=unary
    /// function, binary op letter / `mod`, `if`=ternary fork.
    #[must_use]
    pub fn to_json(&self) -> serde_json::Value {
        use serde_json::json;
        match self {
            Self::Const(value) => json!({"t": "c", "v": value}),
            Self::Var => json!({"t": "n"}),
            Self::Prev => json!({"t": "p"}),
            Self::Sum(child) => json!({"t": "sum", "x": child.to_json()}),
            Self::Neg(child) => json!({"t": "~", "x": child.to_json()}),
            Self::UnOp(f, child) => json!({"t": "f", "n": f.as_str(), "x": child.to_json()}),
            Self::If(cond, then, otherwise) => json!({
                "t": "if",
                "c": cond.to_json(),
                "a": then.to_json(),
                "b": otherwise.to_json(),
            }),
            Self::BinOp(op, left, right) => {
                json!({"t": op.as_str(), "l": left.to_json(), "r": right.to_json()})
            }
        }
    }

    /// Rebuild from the compact JSON form. Mirrors Python's `from_dict`,
    /// including its validation and the depth cap.
    pub fn from_json(value: &serde_json::Value) -> Result<Self, String> {
        Self::from_json_at(value, 0)
    }

    fn from_json_at(value: &serde_json::Value, depth: usize) -> Result<Self, String> {
        if depth > MAX_JSON_DEPTH {
            return Err("formula AST too deep".to_string());
        }
        let obj = value
            .as_object()
            .filter(|o| o.contains_key("t"))
            .ok_or_else(|| "bad AST node: expected dict with 't'".to_string())?;
        let kind = obj["t"].as_str().unwrap_or_default();
        match kind {
            "c" => {
                let v = obj
                    .get("v")
                    .and_then(serde_json::Value::as_f64)
                    .ok_or_else(|| "bad constant value".to_string())?;
                Ok(Self::Const(v))
            }
            "n" => Ok(Self::Var),
            "p" => Ok(Self::Prev),
            "sum" => Ok(Self::Sum(Box::new(Self::from_json_at(&obj["x"], depth + 1)?))),
            "~" => Ok(Self::Neg(Box::new(Self::from_json_at(&obj["x"], depth + 1)?))),
            "f" => {
                let name = obj["n"].as_str().unwrap_or_default();
                let f = UnaryFn::from_str_opt(name)
                    .ok_or_else(|| format!("unknown function: {name:?}"))?;
                Ok(Self::UnOp(f, Box::new(Self::from_json_at(&obj["x"], depth + 1)?)))
            }
            "if" => {
                for key in ["c", "a", "b"] {
                    if !obj.contains_key(key) {
                        return Err("bad if-node: missing branch".to_string());
                    }
                }
                Ok(Self::If(
                    Box::new(Self::from_json_at(&obj["c"], depth + 1)?),
                    Box::new(Self::from_json_at(&obj["a"], depth + 1)?),
                    Box::new(Self::from_json_at(&obj["b"], depth + 1)?),
                ))
            }
            _ => match BinOpKind::from_str_opt(kind) {
                Some(op) => Ok(Self::BinOp(
                    op,
                    Box::new(Self::from_json_at(&obj["l"], depth + 1)?),
                    Box::new(Self::from_json_at(&obj["r"], depth + 1)?),
                )),
                None => Err(format!("unknown AST node type: {kind:?}")),
            },
        }
    }
}

const NEG_PREC: i32 = 3;

/// Parsimony cost of a constant. Small ints and halves are atomic
/// primitives (they ARE the answer to many puzzles); 1000 is a compound
/// value that just happens to have short notation. Cost grows with the
/// digit count.
#[must_use]
pub fn const_weight(value: f64) -> f64 {
    if value.abs() < 1.0 {
        return 1.0; // halves are primitives (0.5, 1.5 build rational puzzles)
    }
    // Python: len(str(int(abs(value)))). Format the truncated value in
    // full decimal - an i128 cast would saturate for huge constants
    // (1.6e60 has 61 digits) and undercount the parsimony.
    format!("{:.0}", value.abs().trunc()).len() as f64
}

/// Human-readable number, mirroring Python's `_num_text`: π/e by value,
/// integers without a decimal part, otherwise 6 significant digits.
#[must_use]
pub fn num_text(value: f64) -> String {
    if (value - PI).abs() < 1e-12 {
        return "π".to_string();
    }
    if (value - E).abs() < 1e-12 {
        return "e".to_string();
    }
    if (value - value.trunc()).abs() < f64::EPSILON && value.abs() < 1e15 {
        return format!("{}", value as i64);
    }
    format_six_sig(value)
}

/// Python's `f"{value:.6g}"`: 6 significant digits, scientific notation
/// when the exponent is < -4 or >= 6, otherwise fixed, trailing zeros
/// stripped. Hand-rolled because Rust's `{:g}` is not a thing.
fn format_six_sig(value: f64) -> String {
    const SIG: i32 = 6;
    if value == 0.0 {
        return "0".to_string();
    }
    let exp = value.abs().log10().floor() as i32;
    // Fixed notation for exponents in -4..SIG, like Python's %g.
    if (-4..SIG).contains(&exp) {
        let decimals = (SIG - 1 - exp).max(0) as usize;
        let text = format!("{value:.decimals$}");
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            text
        }
    } else {
        // "0.123457e-6" style: mantissa then the exponent.
        let mantissa: f64 = value / 10f64.powi(exp);
        let rounded: f64 = (mantissa * 10f64.powi(SIG - 1)).round() / 10f64.powi(SIG - 1);
        // %g strips trailing zeros from the mantissa: 8e-06, not 8.0e-06.
        let text = format!("{rounded}");
        let text = if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.')
        } else {
            &text
        };
        format!("{text}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

/// `!` binds tightest: only a bare variable, a non-negative constant or
/// an already-parenthesized non-`!` function call goes without parens
/// (mirrors Python's `_fact_text`; `n!!` would be ambiguous to read).
fn fact_text(child: &Node, out: &mut String) {
    match child {
        Node::Var => child.fmt_into(out, 0),
        Node::Const(v) if *v >= 0.0 => child.fmt_into(out, 0),
        Node::UnOp(f, _) if *f != UnaryFn::Fact => child.fmt_into(out, 0),
        _ => {
            out.push('(');
            child.fmt_into(out, 0);
            out.push(')');
        }
    }
}

/// A negative constant stored as `Const(-3)` or `Neg(Const(3))`.
fn neg_const(node: &Node) -> Option<f64> {
    match node {
        Node::Const(v) if *v < 0.0 => Some(*v),
        Node::Neg(child) => match &**child {
            Node::Const(v) => Some(-v),
            _ => None,
        },
        _ => None,
    }
}

/// Flatten a multiplication chain into its factors.
fn extract_factors(node: &Node) -> Vec<Node> {
    match node {
        Node::BinOp(BinOpKind::Mul, left, right) => {
            let mut out = extract_factors(left);
            out.extend(extract_factors(right));
            out
        }
        other => vec![other.clone()],
    }
}

/// Flatten a +/- chain into (coefficient, term) pairs, folding `Neg`.
fn extract_terms(node: &Node, sign: f64) -> Vec<(f64, Node)> {
    match node {
        Node::BinOp(BinOpKind::Add, left, right) => {
            let mut out = extract_terms(left, sign);
            out.extend(extract_terms(right, sign));
            out
        }
        Node::BinOp(BinOpKind::Sub, left, right) => {
            let mut out = extract_terms(left, sign);
            out.extend(extract_terms(right, -sign));
            out
        }
        Node::Neg(child) => extract_terms(child, -sign),
        Node::BinOp(BinOpKind::Mul, left, right) => match (&**left, &**right) {
            (Node::Const(v), _) => vec![(sign * v, (**right).clone())],
            (_, Node::Const(v)) => vec![(sign * v, (**left).clone())],
            _ => vec![(sign, node.clone())],
        },
        other => vec![(sign, other.clone())],
    }
}

/// Terms of a combined sum, sorted: positive first, then non-constants
/// before constants - so "7 - n" is not rewritten as "-n + 7".
fn sort_terms(terms: &mut [(Node, f64)]) {
    // stable sort, like Python's sorted() with the same key
    terms.sort_by_key(|(term, coeff)| (*coeff < 0.0, matches!(term, Node::Const(_))));
}

/// Algebraic simplification: x + x -> 2 * x, x * 1 -> x, constant folding.
/// Makes formulas shorter, prettier, and faster to evaluate. Mirrors
/// Python's `simplify` including its quirks (the term-combining dict keeps
/// the FIRST occurrence order of a key, rounded coefficients, etc.).
#[must_use]
#[allow(clippy::float_cmp)] // exact float comparisons mirror the Python source
pub fn simplify(node: &Node, ops: &[BinOpKind]) -> Node {
    let has = |op: BinOpKind| ops.contains(&op);
    match node {
        Node::Sum(child) => Node::Sum(Box::new(simplify(child, ops))),
        Node::If(cond, then, otherwise) => {
            let cond = simplify(cond, ops);
            let then = simplify(then, ops);
            let otherwise = simplify(otherwise, ops);
            if let Node::Const(v) = cond {
                return if v == 0.0 { otherwise } else { then };
            }
            if then == otherwise {
                return then;
            }
            Node::If(Box::new(cond), Box::new(then), Box::new(otherwise))
        }
        Node::BinOp(op, left, right) => {
            let left = simplify(left, ops);
            let right = simplify(right, ops);
            let op = *op;

            // 1. Flatten and combine +/- terms
            if matches!(op, BinOpKind::Add | BinOpKind::Sub) {
                let terms = extract_terms(&Node::binop(op, left, right), 1.0);
                // insertion-ordered map: Vec of (key, coeff), Python dict order
                let mut combined: Vec<(Node, f64)> = Vec::new();
                for (coeff, term) in terms {
                    // Python: combined[term] = round(combined.get(term, 0.0) + coeff, 6)
                    let rounded = match combined.iter().find(|(k, _)| *k == term) {
                        Some((_, c)) => round6(*c + coeff),
                        None => round6(coeff),
                    };
                    match combined.iter_mut().find(|(k, _)| *k == term) {
                        Some((_, c)) => *c = rounded,
                        None => combined.push((term, rounded)),
                    }
                }
                combined.retain(|(_, c)| c.abs() > 1e-9);
                if combined.is_empty() {
                    return Node::Const(0.0);
                }
                sort_terms(&mut combined);
                let mut result: Option<Node> = None;
                for (term, coeff) in combined {
                    let mut sign = 1.0;
                    let mut coeff = coeff;
                    if coeff < 0.0 {
                        sign = -1.0;
                        coeff = coeff.abs();
                    }
                    let term_node = if let Node::Const(v) = term {
                        let val = sign * coeff * v;
                        if val < 0.0 {
                            sign = -1.0;
                            Node::Const(-val)
                        } else {
                            sign = 1.0;
                            Node::Const(val)
                        }
                    } else if (coeff - 1.0).abs() < 1e-9 {
                        term
                    } else {
                        Node::binop(BinOpKind::Mul, Node::Const(coeff), term)
                    };
                    result = Some(match result {
                        None => {
                            if sign == 1.0 || matches!(term_node, Node::Const(_)) {
                                term_node
                            } else {
                                Node::Neg(Box::new(term_node))
                            }
                        }
                        Some(acc) => {
                            if sign == -1.0 {
                                if has(BinOpKind::Sub) {
                                    Node::binop(BinOpKind::Sub, acc, term_node)
                                } else {
                                    Node::binop(BinOpKind::Add, acc, Node::Neg(Box::new(term_node)))
                                }
                            } else {
                                Node::binop(BinOpKind::Add, acc, term_node)
                            }
                        }
                    });
                }
                return result.unwrap_or(Node::Const(0.0));
            }

            // 2. Constant folding
            if let (Node::Const(l), Node::Const(r)) = (&left, &right) {
                let folded = match op {
                    BinOpKind::Mul => Some(l * r),
                    BinOpKind::Div if *r != 0.0 => Some(l / r),
                    // Python's % (sign of the divisor), not Rust's remainder
                    BinOpKind::Mod if *r != 0.0 => {
                        let rem = l % r;
                        Some(if rem != 0.0 && (rem < 0.0) != r.is_sign_negative() {
                            rem + r
                        } else {
                            rem
                        })
                    }
                    BinOpKind::Lt => Some(if l < r { 1.0 } else { 0.0 }),
                    BinOpKind::Gt => Some(if l > r { 1.0 } else { 0.0 }),
                    BinOpKind::Pow => {
                        let val = l.powf(*r);
                        if val.is_finite() { Some(val) } else { None }
                    }
                    _ => None,
                };
                if let Some(v) = folded {
                    return Node::Const(v);
                }
            }

            // 3. Pull division out of multiplication: (a / b) * c -> (a * c) / b
            if let Node::BinOp(BinOpKind::Div, a, b) = &left {
                return simplify(
                    &Node::binop(
                        BinOpKind::Div,
                        Node::binop(BinOpKind::Mul, (**a).clone(), right),
                        (**b).clone(),
                    ),
                    ops,
                );
            }
            if let Node::BinOp(BinOpKind::Div, a, b) = &right {
                return simplify(
                    &Node::binop(
                        BinOpKind::Div,
                        Node::binop(BinOpKind::Mul, left, (**a).clone()),
                        (**b).clone(),
                    ),
                    ops,
                );
            }

            // 4. Flatten and combine multiplications (n * 0.5 * n -> 0.5 * n^2)
            if op == BinOpKind::Mul {
                let factors = extract_factors(&Node::binop(BinOpKind::Mul, left, right));
                let mut const_val = 1.0;
                let mut term_counts: Vec<(Node, usize)> = Vec::new();
                for f in factors {
                    if let Node::Const(v) = f {
                        const_val *= v;
                    } else {
                        match term_counts.iter_mut().find(|(k, _)| *k == f) {
                            Some((_, c)) => *c += 1,
                            None => term_counts.push((f, 1)),
                        }
                    }
                }
                if const_val.abs() < 1e-9 {
                    return Node::Const(0.0);
                }
                let mut res_factors: Vec<Node> = Vec::new();
                if (const_val - 1.0).abs() > 1e-9 || term_counts.is_empty() {
                    res_factors.push(Node::Const(const_val));
                }
                for (term, count) in term_counts {
                    if count == 1 {
                        res_factors.push(term);
                    } else if has(BinOpKind::Pow) {
                        res_factors.push(Node::binop(
                            BinOpKind::Pow,
                            term,
                            Node::Const(count as f64),
                        ));
                    } else {
                        for _ in 0..count {
                            res_factors.push(term.clone());
                        }
                    }
                }
                let mut iter = res_factors.into_iter();
                let mut res = iter.next().unwrap_or(Node::Const(1.0));
                for f in iter {
                    res = Node::binop(BinOpKind::Mul, res, f);
                }
                return res;
            }
            if op == BinOpKind::Div {
                if let Node::Const(v) = &right {
                    if *v == 1.0 {
                        return left;
                    }
                }
            }
            if op == BinOpKind::Pow {
                if let Node::Const(v) = &right {
                    if *v == 1.0 {
                        return left;
                    }
                    if *v == 0.0 {
                        return Node::Const(1.0);
                    }
                }
            }
            Node::binop(op, left, right)
        }
        Node::UnOp(name, child) => {
            let child = simplify(child, ops);
            if *name == UnaryFn::Abs {
                if let Node::Const(v) = child {
                    return Node::Const(v.abs());
                }
            }
            Node::UnOp(*name, Box::new(child))
        }
        Node::Neg(child) => {
            let child = simplify(child, ops);
            match child {
                Node::Const(v) => Node::Const(-v),
                Node::Neg(inner) => *inner,
                // Fold -1 * x into Neg(x) for cleaner rendering
                Node::BinOp(BinOpKind::Mul, left, right) => match (*left, *right) {
                    (Node::Const(v), r) => Node::binop(BinOpKind::Mul, Node::Const(-v), r),
                    (l, Node::Const(v)) => Node::binop(BinOpKind::Mul, Node::Const(-v), l),
                    (l, r) => Node::Neg(Box::new(Node::binop(BinOpKind::Mul, l, r))),
                },
                other => Node::Neg(Box::new(other)),
            }
        }
        other => other.clone(),
    }
}

/// Python's `round(x, 6)` used by simplify (round-half-to-even).
#[allow(clippy::float_cmp)]
fn round6(value: f64) -> f64 {
    // Python rounds the exact binary value to 6 decimals, half-to-even;
    // `{:.6}` formatting does the same, and parsing it back is exact for
    // these short decimals.
    format!("{value:.6}").parse().unwrap_or(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(v: f64) -> Node {
        Node::Const(v)
    }

    #[test]
    fn fraction_penalty_charges_long_decimals_only() {
        assert_eq!(c(2.0).fraction_penalty(), 0.0); // integer
        assert_eq!(c(0.5).fraction_penalty(), 0.0); // half: a primitive
        assert_eq!(c(PI).fraction_penalty(), 0.0); // special: free
        assert_eq!(c(1.234_234).fraction_penalty(), 5.0); // 6 digits - 1
        let monster = Node::binop(BinOpKind::Sub, c(1.234_234_235_423_42), c(0.432_423_423));
        assert!(monster.fraction_penalty() > c(2.0).fraction_penalty());
    }

    #[test]
    fn size_and_depth() {
        let tree =
            Node::binop(BinOpKind::Add, Node::binop(BinOpKind::Mul, c(2.0), Node::Var), c(1.0));
        assert_eq!(tree.size(), 5);
        assert_eq!(tree.depth(), 3);
    }

    #[test]
    fn weighted_size_prefers_short() {
        let simple =
            Node::binop(BinOpKind::Add, Node::binop(BinOpKind::Mul, c(2.0), Node::Var), c(1.0));
        let monster =
            Node::UnOp(UnaryFn::Fact, Box::new(Node::binop(BinOpKind::Mod, Node::Var, c(4.0))));
        assert!(simple.weighted_size() < monster.weighted_size());
    }

    #[test]
    fn text_rendering_matches_python_shape() {
        let tree = Node::binop(BinOpKind::Add, Node::Var, c(-3.0));
        assert_eq!(tree.to_text(), "n - 3");
        let pow = Node::binop(BinOpKind::Pow, c(2.0), Node::Var);
        assert_eq!(pow.to_text(), "2 ^ n");
        let neg_pow = Node::Neg(Box::new(pow));
        assert_eq!(neg_pow.to_text(), "-2 ^ n");
    }

    #[test]
    fn json_round_trip() {
        let tree = Node::If(
            Box::new(Node::binop(BinOpKind::Gt, Node::Var, c(0.0))),
            Box::new(Node::UnOp(UnaryFn::Sqrt, Box::new(Node::Var))),
            Box::new(c(-0.5)),
        );
        let json = tree.to_json();
        let parsed = Node::from_json(&json);
        assert!(parsed.is_ok());
        assert_eq!(parsed.ok(), Some(tree));
    }

    #[test]
    fn json_rejects_bad_input() {
        assert!(Node::from_json(&serde_json::json!({"x": 1})).is_err());
        assert!(
            Node::from_json(&serde_json::json!({"t": "f", "n": "nope", "x": {"t": "n"}})).is_err()
        );
        assert!(
            Node::from_json(&serde_json::json!({"t": "?", "l": {"t": "n"}, "r": {"t": "n"}}))
                .is_err()
        );
    }

    #[test]
    fn num_text_formats_like_python() {
        assert_eq!(num_text(3.0), "3");
        assert_eq!(num_text(-2.5), "-2.5");
        assert_eq!(num_text(PI), "π");
        assert_eq!(num_text(2.0 / 3.0), "0.666667");
    }
}
