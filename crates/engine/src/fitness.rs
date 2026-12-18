//! Fitness: continuous closeness reward plus a parsimony penalty.
//!
//! Ported from `engine/fitness.py`. The user's formulation, kept exactly:
//! the candidate is applied to n = 1..len(seq); the closer the values to
//! the target, the higher the reward - continuous, never binary. Error is
//! relative per term, capped at 1, so exponential sequences don't crush
//! linear ones. Parsimony: fitness loses `parsimony * tree_size`, so among
//! equally correct formulas the shorter one always wins. Correctness is
//! judged by values only, never by formula text.

use crate::evaluator::{evaluate_all, evaluate_at};
use crate::nodes::Node;

/// A per-term error below this counts as an exact hit.
pub const EPS: f64 = 1e-9;

/// Invalid candidates (division by zero, overflow) must not win
/// selection; the exact value only has to sit below every scorable
/// fitness.
pub const INVALID_FITNESS: f64 = -1.0;

/// The sum the built-in `sum()` computes for floats in Python 3.12+: it
/// uses Neumaier compensated summation, so a naive fold drifts in the
/// last bit. Mirrored here because fitness values feed selection.
#[must_use]
pub fn py_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut total = 0.0_f64;
    let mut compensation = 0.0_f64;
    for value in values {
        let t = total + value;
        if total.abs() >= value.abs() {
            compensation += (total - t) + value;
        } else {
            compensation += (value - t) + total;
        }
        total = t;
    }
    if compensation != 0.0 && compensation.is_finite() {
        total += compensation;
    }
    total
}

/// Relative error of one term, capped at 1.
#[must_use]
pub fn term_error(got: f64, target: f64) -> f64 {
    (1.0_f64).min((got - target).abs() / (1.0_f64).max(target.abs()))
}

/// The score of one candidate, mirroring Python's `Score` dataclass.
#[derive(Debug, Clone, PartialEq)]
pub struct Score {
    pub fitness: f64,
    pub error: f64, // mean per-term error; inf for invalid candidates
    pub exact: bool,
    pub values: Option<Vec<f64>>,
    pub errors: Option<Vec<f64>>,
    pub size: usize,
}

/// Score a candidate against `seq`. Mirrors Python's `score_candidate`.
#[must_use]
pub fn score_candidate(node: &Node, seq: &[f64], parsimony: f64) -> Score {
    let tree_size = node.weighted_size().trunc() as usize;
    let Some(values) = evaluate_all(node, seq.len()) else {
        return invalid_score(tree_size);
    };
    score_values(tree_size, values, seq, parsimony)
}

/// Score a candidate against a target function sampled at `xs`
/// (functional mode). Same error and parsimony rules as
/// [`score_candidate`]; a candidate invalid anywhere on the range loses.
#[must_use]
pub fn score_function(node: &Node, xs: &[f64], ys: &[f64], parsimony: f64) -> Score {
    let tree_size = node.weighted_size().trunc() as usize;
    let mut values = Vec::with_capacity(xs.len());
    for x in xs {
        match evaluate_at(node, *x) {
            Some(v) => values.push(v),
            None => return invalid_score(tree_size),
        }
    }
    score_values(tree_size, values, ys, parsimony)
}

fn invalid_score(tree_size: usize) -> Score {
    Score {
        fitness: INVALID_FITNESS,
        error: f64::INFINITY,
        exact: false,
        values: None,
        errors: None,
        size: tree_size,
    }
}

fn score_values(tree_size: usize, values: Vec<f64>, targets: &[f64], parsimony: f64) -> Score {
    let errors: Vec<f64> =
        values.iter().zip(targets).map(|(got, target)| term_error(*got, *target)).collect();
    let error = py_sum(errors.iter().copied()) / errors.len() as f64;
    let exact = errors.iter().all(|e| *e < EPS);
    let fitness = (1.0 - error) - parsimony * tree_size as f64;
    Score { fitness, error, exact, values: Some(values), errors: Some(errors), size: tree_size }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes::{BinOpKind, Node};

    fn c(v: f64) -> Node {
        Node::Const(v)
    }

    #[test]
    fn exact_hit_is_perfect() {
        let tree = Node::binop(BinOpKind::Pow, c(2.0), Node::Var);
        let seq = [2.0, 4.0, 8.0, 16.0, 32.0];
        let score = score_candidate(&tree, &seq, 0.02);
        assert!(score.exact);
        assert_eq!(score.error, 0.0);
        assert!((score.fitness - (1.0 - 0.02 * score.size as f64)).abs() < 1e-12);
    }

    #[test]
    fn invalid_candidate_gets_invalid_fitness() {
        // 1/(n-3) explodes at n = 3.
        let tree =
            Node::binop(BinOpKind::Div, c(1.0), Node::binop(BinOpKind::Sub, Node::Var, c(3.0)));
        let score = score_candidate(&tree, &[1.0, 2.0, 3.0], 0.02);
        assert_eq!(score.fitness, INVALID_FITNESS);
        assert!(score.error.is_infinite());
        assert!(!score.exact);
        assert!(score.values.is_none());
    }

    #[test]
    fn parsimony_breaks_ties_between_equal_values() {
        // n*6 and (n*3)*2 give the same values; the longer tree must lose.
        let short = Node::binop(BinOpKind::Mul, Node::Var, c(6.0));
        let long =
            Node::binop(BinOpKind::Mul, Node::binop(BinOpKind::Mul, Node::Var, c(3.0)), c(2.0));
        let seq = [6.0, 12.0, 18.0];
        let a = score_candidate(&short, &seq, 0.02);
        let b = score_candidate(&long, &seq, 0.02);
        assert!(a.exact && b.exact);
        assert!(a.size < b.size);
        assert!(a.fitness > b.fitness);
    }

    #[test]
    fn term_error_is_capped() {
        assert_eq!(term_error(10.0, 1.0), 1.0);
        assert_eq!(term_error(2.0, 1.0), 1.0);
        assert!((term_error(1.5, 2.0) - 0.25).abs() < 1e-12);
    }

    #[test]
    fn a_constant_target_rejects_n_and_accepts_constants() {
        // One number is searched as a constant target: the formula must give
        // the same value at every n.
        let xs: Vec<f64> = (1..=5).map(f64::from).collect();
        let pi = std::f64::consts::PI;
        let pi_ys = vec![pi; xs.len()];
        assert!(score_function(&c(pi), &xs, &pi_ys, 0.003).exact);
        assert!(!score_function(&Node::Var, &xs, &pi_ys, 0.003).exact);

        let five = vec![5.0; xs.len()];
        assert!(score_function(&c(5.0), &xs, &five, 0.003).exact);
        assert!(!score_function(&Node::Var, &xs, &five, 0.003).exact);
    }
}
