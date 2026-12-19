//! Numeric evaluation of formula trees on n = 1..len(seq).
//!
//! Ported from `engine/evaluator.py`. Guards are part of the contract:
//! division by zero, overflow, complex results and NaN never panic - the
//! offender evaluates to +inf, which the fitness layer maps to the worst
//! possible score. Without this a single bad candidate would kill a whole
//! generation.

use crate::nodes::{BinOpKind, Node, UnaryFn};

/// Anything beyond this magnitude counts as overflow: it already dwarfs
/// every sane sequence target and keeps the fitness math in safe ranges.
pub const BIG: f64 = 1e100;

/// Result of an evaluation step: a number, or "invalid" (empty).
type EvalResult = Option<f64>;

/// Real cube root: `x.powf(1/3)` goes NaN for x < 0, Python's math does not.
fn cbrt(x: f64) -> f64 {
    x.abs().powf(1.0 / 3.0).copysign(x)
}

/// Factorial of an exact non-negative integer up to 170, else `None`.
///
/// Uses a table of Python's own `float(math.factorial(k))` values: a
/// running product accumulates rounding error at every step and drifts
/// from Python at large k (parity caught it at 100!).
fn fact(x: f64) -> Option<f64> {
    // NaN/inf first: every comparison below is false for NaN, and Python
    // raises on int(nan) - the candidate must be invalid, not 0!.
    if !x.is_finite() {
        return None;
    }
    let k = x.round();
    if (x - k).abs() > 1e-9 || k < 0.0 || k > 170.0 {
        return None;
    }
    FACTORIALS.get(k as usize).copied()
}

/// `float(math.factorial(k))` for k = 0..=170, generated from Python.
/// Values are copied verbatim, so no digit separators are added.
#[allow(clippy::unreadable_literal)]
#[rustfmt::skip]
const FACTORIALS: [f64; 171] = [
    1.0, 1.0, 2.0,
    6.0, 24.0, 120.0,
    720.0, 5040.0, 40320.0,
    362880.0, 3628800.0, 39916800.0,
    479001600.0, 6227020800.0, 87178291200.0,
    1307674368000.0, 20922789888000.0, 355687428096000.0,
    6402373705728000.0, 1.21645100408832e+17, 2.43290200817664e+18,
    5.109094217170944e+19, 1.1240007277776077e+21, 2.585201673888498e+22,
    6.204484017332394e+23, 1.5511210043330986e+25, 4.0329146112660565e+26,
    1.0888869450418352e+28, 3.0488834461171387e+29, 8.841761993739702e+30,
    2.6525285981219107e+32, 8.222838654177922e+33, 2.631308369336935e+35,
    8.683317618811886e+36, 2.9523279903960416e+38, 1.0333147966386145e+40,
    3.7199332678990125e+41, 1.3763753091226346e+43, 5.230226174666011e+44,
    2.0397882081197444e+46, 8.159152832478977e+47, 3.345252661316381e+49,
    1.40500611775288e+51, 6.041526306337383e+52, 2.658271574788449e+54,
    1.1962222086548019e+56, 5.502622159812089e+57, 2.5862324151116818e+59,
    1.2413915592536073e+61, 6.082818640342675e+62, 3.0414093201713376e+64,
    1.5511187532873822e+66, 8.065817517094388e+67, 4.2748832840600255e+69,
    2.308436973392414e+71, 1.2696403353658276e+73, 7.109985878048635e+74,
    4.0526919504877214e+76, 2.3505613312828785e+78, 1.3868311854568984e+80,
    8.32098711274139e+81, 5.075802138772248e+83, 3.146997326038794e+85,
    1.98260831540444e+87, 1.2688693218588417e+89, 8.247650592082472e+90,
    5.443449390774431e+92, 3.647111091818868e+94, 2.4800355424368305e+96,
    1.711224524281413e+98, 1.1978571669969892e+100, 8.504785885678623e+101,
    6.1234458376886085e+103, 4.4701154615126844e+105, 3.307885441519386e+107,
    2.48091408113954e+109, 1.8854947016660504e+111, 1.4518309202828587e+113,
    1.1324281178206297e+115, 8.946182130782976e+116, 7.156945704626381e+118,
    5.797126020747368e+120, 4.753643337012842e+122, 3.945523969720659e+124,
    3.314240134565353e+126, 2.81710411438055e+128, 2.4227095383672734e+130,
    2.107757298379528e+132, 1.8548264225739844e+134, 1.650795516090846e+136,
    1.4857159644817615e+138, 1.352001527678403e+140, 1.2438414054641308e+142,
    1.1567725070816416e+144, 1.087366156656743e+146, 1.032997848823906e+148,
    9.916779348709496e+149, 9.619275968248212e+151, 9.426890448883248e+153,
    9.332621544394415e+155, 9.332621544394415e+157, 9.42594775983836e+159,
    9.614466715035127e+161, 9.90290071648618e+163, 1.0299016745145628e+166,
    1.081396758240291e+168, 1.1462805637347084e+170, 1.226520203196138e+172,
    1.324641819451829e+174, 1.4438595832024937e+176, 1.588245541522743e+178,
    1.7629525510902446e+180, 1.974506857221074e+182, 2.2311927486598138e+184,
    2.5435597334721877e+186, 2.925093693493016e+188, 3.393108684451898e+190,
    3.969937160808721e+192, 4.684525849754291e+194, 5.574585761207606e+196,
    6.689502913449127e+198, 8.094298525273444e+200, 9.875044200833601e+202,
    1.214630436702533e+205, 1.506141741511141e+207, 1.882677176888926e+209,
    2.372173242880047e+211, 3.0126600184576594e+213, 3.856204823625804e+215,
    4.974504222477287e+217, 6.466855489220474e+219, 8.47158069087882e+221,
    1.1182486511960043e+224, 1.4872707060906857e+226, 1.9929427461615188e+228,
    2.6904727073180504e+230, 3.659042881952549e+232, 5.012888748274992e+234,
    6.917786472619489e+236, 9.615723196941089e+238, 1.3462012475717526e+241,
    1.898143759076171e+243, 2.695364137888163e+245, 3.854370717180073e+247,
    5.5502938327393044e+249, 8.047926057471992e+251, 1.1749972043909107e+254,
    1.727245890454639e+256, 2.5563239178728654e+258, 3.80892263763057e+260,
    5.713383956445855e+262, 8.62720977423324e+264, 1.3113358856834524e+267,
    2.0063439050956823e+269, 3.0897696138473508e+271, 4.789142901463394e+273,
    7.471062926282894e+275, 1.1729568794264145e+278, 1.853271869493735e+280,
    2.9467022724950384e+282, 4.7147236359920616e+284, 7.590705053947219e+286,
    1.2296942187394494e+289, 2.0044015765453026e+291, 3.287218585534296e+293,
    5.423910666131589e+295, 9.003691705778438e+297, 1.503616514864999e+300,
    2.5260757449731984e+302, 4.269068009004705e+304, 7.257415615307999e+306,
];

fn unary(f: UnaryFn, x: f64) -> EvalResult {
    let v = match f {
        UnaryFn::Sqrt => {
            if x < 0.0 {
                return None;
            }
            x.sqrt()
        }
        UnaryFn::Cbrt => cbrt(x),
        UnaryFn::Fact => fact(x)?,
        UnaryFn::Abs => x.abs(),
        UnaryFn::Floor => x.floor(),
        UnaryFn::Ceil => x.ceil(),
        UnaryFn::Sin => libm::sin(x),
        UnaryFn::Cos => libm::cos(x),
        UnaryFn::Tan => libm::tan(x),
        UnaryFn::Atan => libm::atan(x),
        UnaryFn::Asin => libm::asin(x),
        UnaryFn::Acos => libm::acos(x),
        UnaryFn::Exp => libm::exp(x),
        UnaryFn::Ln => {
            if x <= 0.0 {
                return None;
            }
            x.ln()
        }
    };
    Some(v)
}

/// Python's float `%`: the result has the sign of the divisor.
fn py_mod(a: f64, b: f64) -> f64 {
    let r = a % b;
    if r != 0.0 && (r < 0.0) != b.is_sign_negative() { r + b } else { r }
}

fn binop(op: BinOpKind, left: f64, right: f64) -> EvalResult {
    let v = match op {
        BinOpKind::Add => left + right,
        BinOpKind::Sub => left - right,
        BinOpKind::Mul => left * right,
        BinOpKind::Div => {
            if right == 0.0 {
                return None;
            }
            left / right
        }
        BinOpKind::Mod => {
            if right == 0.0 {
                return None;
            }
            py_mod(left, right)
        }
        BinOpKind::Lt => {
            return Some(if left < right { 1.0 } else { 0.0 });
        }
        BinOpKind::Gt => {
            return Some(if left > right { 1.0 } else { 0.0 });
        }
        BinOpKind::Pow => {
            // 0 ** negative raises ZeroDivisionError in Python.
            if left == 0.0 && right < 0.0 {
                return None;
            }
            let v = left.powf(right);
            // A fractional power of a negative base is complex in Python
            // (never a valid candidate); f64 gives NaN here. Reject it
            // now instead of letting NaN leak into comparisons/functions.
            if v.is_nan() {
                return None;
            }
            // Python raises OverflowError when ** overflows (Rust returns
            // inf): the candidate is invalid, not merely huge.
            if v.is_infinite() && left.is_finite() && right.is_finite() {
                return None;
            }
            v
        }
    };
    Some(v)
}

/// Recursive evaluation, mirroring Python's `_eval`: no guards here.
/// `prev` is the previous term's value; it matters only for `Prev`.
fn eval(node: &Node, n: f64, prev: f64) -> EvalResult {
    match node {
        Node::Const(value) => Some(*value),
        Node::Var => Some(n),
        Node::Prev => Some(prev),
        Node::Neg(child) => eval(child, n, prev).map(|v| -v),
        Node::UnOp(f, child) => unary(*f, eval(child, n, prev)?),
        // NaN cond compares != 0 as true and takes the then branch -
        // garbage in, garbage out; the BIG guard on the result is the
        // real filter.
        Node::If(cond, then, otherwise) => {
            // NaN compares != 0 as true in Python and takes the then
            // branch; keep that exact semantics (a float_cmp lint is
            // silenced on purpose).
            #[allow(clippy::float_cmp)]
            let take_then = eval(cond, n, prev)? != 0.0;
            if take_then { eval(then, n, prev) } else { eval(otherwise, n, prev) }
        }
        Node::BinOp(op, left, right) => binop(*op, eval(left, n, prev)?, eval(right, n, prev)?),
        // Sum over k = 1..n (integer terms): the body sees k as the
        // variable. A non-finite running sum turns the whole candidate
        // invalid, like every other overflow.
        Node::Sum(child) => {
            let mut total = 0.0;
            for k in 1..=n.max(0.0) as u64 {
                total += eval(child, k as f64, prev)?;
                if !total.is_finite() {
                    return None;
                }
            }
            Some(total)
        }
    }
}

/// One term of a recurrence chain: term(n) with term(0) = 1 (the
/// multiplicative identity seeds `prev`), each term feeding the next.
/// `prev` is defined per integer term; a fractional `n` truncates
/// (shortcut: terms are only ever requested at integers).
fn eval_recurrent(node: &Node, n: f64) -> EvalResult {
    let mut prev = 1.0;
    let mut term = 1.0;
    for i in 1..=n.max(0.0) as u64 {
        term = eval(node, i as f64, prev)?;
        prev = term;
    }
    Some(term)
}

/// Evaluate one formula at `n`; `inf` marks an invalid value.
#[must_use]
pub fn evaluate(node: &Node, n: f64) -> f64 {
    let value = if node.contains_prev() { eval_recurrent(node, n) } else { eval(node, n, 0.0) };
    match value {
        // Not finite or beyond BIG counts as overflow.
        Some(v) if v.is_finite() && v.abs() <= BIG => v,
        _ => f64::INFINITY,
    }
}

/// Values for n = 1..=length, or `None` if the candidate blows up
/// anywhere - the caller treats `None` as an invalid formula.
#[must_use]
pub fn evaluate_all(node: &Node, length: usize) -> Option<Vec<f64>> {
    if node.contains_prev() {
        // A recurrence is sequential: each term depends on the previous.
        let mut prev = 1.0;
        let mut values = Vec::with_capacity(length);
        for i in 1..=length {
            let v = eval(node, i as f64, prev)?;
            if !v.is_finite() || v.abs() > BIG {
                return None;
            }
            prev = v;
            values.push(v);
        }
        return Some(values);
    }
    let mut values = Vec::with_capacity(length);
    for i in 1..=length {
        let v = eval(node, i as f64, 0.0)?;
        if !v.is_finite() || v.abs() > BIG {
            return None;
        }
        values.push(v);
    }
    Some(values)
}

/// Value at an arbitrary `n` (functional mode), or `None` if invalid.
/// `prev` gets the identity 1.0 as its previous term - functional runs
/// never enable it.
#[must_use]
pub fn evaluate_at(node: &Node, n: f64) -> Option<f64> {
    let v = eval(node, n, 1.0)?;
    (v.is_finite() && v.abs() <= BIG).then_some(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes::Node;

    fn c(v: f64) -> Node {
        Node::Const(v)
    }

    #[test]
    fn ceil_rounds_up_toward_positive() {
        let up = Node::UnOp(UnaryFn::Ceil, Box::new(c(2.3)));
        let down = Node::UnOp(UnaryFn::Ceil, Box::new(c(-2.3)));
        assert_eq!(evaluate(&up, 1.0), 3.0);
        assert_eq!(evaluate(&down, 1.0), -2.0);
        assert_eq!(evaluate(&Node::UnOp(UnaryFn::Ceil, Box::new(c(4.0))), 1.0), 4.0);
    }

    #[test]
    fn atan_is_the_inverse_tangent() {
        // Leibniz' geometric identity: 4 * atan(1) = π.
        let four_atan_one =
            Node::binop(BinOpKind::Mul, c(4.0), Node::UnOp(UnaryFn::Atan, Box::new(c(1.0))));
        let pi = evaluate(&four_atan_one, 1.0);
        assert!((pi - std::f64::consts::PI).abs() < 1e-15);
        assert_eq!(evaluate(&Node::UnOp(UnaryFn::Atan, Box::new(c(0.0))), 1.0), 0.0);
    }

    #[test]
    fn inverse_trig_and_exp() {
        let one = || Box::new(c(1.0));
        let asin_one = evaluate(&Node::UnOp(UnaryFn::Asin, one()), 1.0);
        assert!((asin_one - std::f64::consts::FRAC_PI_2).abs() < 1e-15);
        let acos_one = evaluate(&Node::UnOp(UnaryFn::Acos, one()), 1.0);
        assert!(acos_one.abs() < 1e-15);
        // asin is undefined outside [-1, 1].
        assert_eq!(evaluate_at(&Node::UnOp(UnaryFn::Asin, Box::new(c(2.0))), 1.0), None);
        let e = evaluate(&Node::UnOp(UnaryFn::Exp, one()), 1.0);
        assert!((e - std::f64::consts::E).abs() < 1e-15);
        let ln_e =
            evaluate(&Node::UnOp(UnaryFn::Ln, Box::new(Node::UnOp(UnaryFn::Exp, one()))), 1.0);
        assert!((ln_e - 1.0).abs() < 1e-15);
    }

    #[test]
    fn two_pow_n() {
        let tree = Node::binop(BinOpKind::Pow, c(2.0), Node::Var);
        assert_eq!(evaluate_all(&tree, 5), Some(vec![2.0, 4.0, 8.0, 16.0, 32.0]));
    }

    #[test]
    fn arithmetic_ops() {
        assert_eq!(evaluate(&Node::binop(BinOpKind::Add, Node::Var, c(3.0)), 4.0), 7.0);
        assert_eq!(evaluate(&Node::binop(BinOpKind::Sub, Node::Var, c(3.0)), 4.0), 1.0);
        assert_eq!(evaluate(&Node::binop(BinOpKind::Mul, c(2.0), Node::Var), 4.0), 8.0);
        let half =
            Node::binop(BinOpKind::Div, Node::binop(BinOpKind::Add, Node::Var, c(3.0)), c(2.0));
        assert_eq!(evaluate(&half, 1.0), 2.0);
    }

    #[test]
    fn unary_minus() {
        let tree = Node::Neg(Box::new(Node::binop(BinOpKind::Mul, c(2.0), Node::Var)));
        assert_eq!(evaluate(&tree, 3.0), -6.0);
    }

    #[test]
    fn division_by_zero_is_inf_not_panic() {
        let tree =
            Node::binop(BinOpKind::Div, c(1.0), Node::binop(BinOpKind::Sub, Node::Var, Node::Var));
        assert_eq!(evaluate(&tree, 5.0), f64::INFINITY);
    }

    #[test]
    fn overflow_is_inf_not_panic() {
        let tree = Node::binop(BinOpKind::Pow, c(10.0), c(400.0));
        assert_eq!(evaluate(&tree, 1.0), f64::INFINITY);
    }

    #[test]
    fn nan_power_is_inf_not_panic() {
        // (-3) ^ (-1/2) is NaN in f64 (complex in Python) - must be invalid.
        let tree =
            Node::binop(BinOpKind::Pow, c(-3.0), Node::binop(BinOpKind::Div, c(-1.0), c(2.0)));
        assert_eq!(evaluate(&tree, 1.0), f64::INFINITY);
    }

    #[test]
    fn evaluate_all_none_when_any_term_invalid() {
        // 1/(n-3) explodes at n = 3.
        let tree =
            Node::binop(BinOpKind::Div, c(1.0), Node::binop(BinOpKind::Sub, Node::Var, c(3.0)));
        assert_eq!(evaluate_all(&tree, 5), None);
    }

    #[test]
    fn evaluate_all_ok() {
        let tree = Node::binop(BinOpKind::Mul, c(2.0), Node::Var);
        assert_eq!(evaluate_all(&tree, 3), Some(vec![2.0, 4.0, 6.0]));
    }

    #[test]
    fn prev_chains_terms() {
        // prev * n is the factorial chain (term 0 = 1).
        let factn = Node::binop(BinOpKind::Mul, Node::Prev, Node::Var);
        assert_eq!(evaluate_all(&factn, 5), Some(vec![1.0, 2.0, 6.0, 24.0, 120.0]));
        // prev^2 + 1 from prev(1) = 1: 2, 5, 26, 677, 458330.
        let chain =
            Node::binop(BinOpKind::Add, Node::binop(BinOpKind::Pow, Node::Prev, c(2.0)), c(1.0));
        assert_eq!(evaluate_all(&chain, 5), Some(vec![2.0, 5.0, 26.0, 677.0, 458_330.0]));
        assert_eq!(evaluate(&chain, 4.0), 677.0);
        // prev alone is constant 1 - it must not loop forever.
        assert_eq!(evaluate_all(&Node::Prev, 3), Some(vec![1.0, 1.0, 1.0]));
    }

    #[test]
    fn sum_accumulates_the_body_over_k() {
        // sum(k=1..n, k) = n(n+1)/2; at n = 4 -> 10.
        let tri = Node::Sum(Box::new(Node::Var));
        assert_eq!(evaluate_all(&tri, 4), Some(vec![1.0, 3.0, 6.0, 10.0]));
        // sum(k=1..n, 1) = n.
        let count = Node::Sum(Box::new(c(1.0)));
        assert_eq!(evaluate(&count, 5.0), 5.0);
        // A sum of k^2 stays finite, an exploding body becomes invalid.
        let pow = Node::Sum(Box::new(Node::binop(BinOpKind::Pow, Node::Var, c(2.0))));
        assert_eq!(evaluate(&pow, 3.0), 14.0);
        let boom = Node::Sum(Box::new(Node::binop(
            BinOpKind::Pow,
            c(10.0),
            Node::binop(BinOpKind::Mul, Node::Var, c(20.0)),
        )));
        assert_eq!(evaluate_all(&boom, 10), None);
    }

    #[test]
    fn prev_overflow_is_invalid() {
        // prev^2 + 1 explodes past BIG after ten terms.
        let chain =
            Node::binop(BinOpKind::Add, Node::binop(BinOpKind::Pow, Node::Prev, c(2.0)), c(1.0));
        assert_eq!(evaluate_all(&chain, 10), None);
    }

    #[test]
    fn factorial_matches_python_table() {
        assert_eq!(fact(5.0), Some(120.0));
        assert_eq!(fact(0.0), Some(1.0));
        assert_eq!(fact(2.5), None);
        assert_eq!(fact(-1.0), None);
        assert_eq!(fact(171.0), None);
    }

    #[test]
    fn mod_follows_python_sign() {
        assert_eq!(py_mod(-7.0, 3.0), 2.0);
        assert_eq!(py_mod(7.0, -3.0), -2.0);
        assert_eq!(py_mod(7.0, 3.0), 1.0);
    }

    #[test]
    #[allow(clippy::unreadable_literal)]
    fn trig_is_portable_libm() {
        // Pinned libm values: std's sin/cos/tan come from the platform libm
        // and differ across OSes at large arguments; these must not.
        assert_eq!(libm::sin(1.0), 0.8414709848078965);
        assert_eq!(libm::cos(1.0), 0.5403023058681398);
        assert_eq!(libm::tan(1.0), 1.5574077246549023);
        assert_eq!(libm::sin(700.0), 0.5439705233633756);
        assert_eq!(libm::cos(700.0), -0.8391043258807425);
        assert_eq!(libm::tan(700.0), -0.6482751984294828);
        let tree = Node::UnOp(UnaryFn::Tan, Box::new(Node::Var));
        assert_eq!(evaluate(&tree, 700.0), -0.6482751984294828);
    }
}
