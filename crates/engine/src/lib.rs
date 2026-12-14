//! seq2formula engine, ported from Python stage by stage.
//!
//! Reference implementation: `engine/` in the repository root until the
//! cut-over (2.0.0). See `MIGRATION.md` for the porting plan.

pub mod curve;
pub mod evaluator;
pub mod fitness;
pub mod gp;
pub mod grammar;
pub mod neuro;
pub mod nodes;

pub use curve::{
    CurveConfig, CurveGP, CurveResult, CurveScore, CurveTarget, batch_errors, genome_size,
    roughness, score_genome,
};
pub use evaluator::{evaluate, evaluate_all};
pub use fitness::{Score, score_candidate};
pub use gp::{Best, GPConfig, GPEngine, GenerationResult, Portfolio};
pub use grammar::{PyRng, Rng, StdRng, special_value};
pub use neuro::{NeuroConfig, NeuroEngine};
pub use nodes::{BinOpKind, Node, UnaryFn};

/// Version of the migration scaffold, not of the product.
pub const SCAFFOLD_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ported_pipeline_scores_a_sequence() {
        // 2^n solves [2, 4, 8] exactly.
        let tree = Node::binop(BinOpKind::Pow, Node::Const(2.0), Node::Var);
        let score = score_candidate(&tree, &[2.0, 4.0, 8.0], 0.02);
        assert!(score.exact);
        assert_eq!(score.values, Some(vec![2.0, 4.0, 8.0]));
    }
}
