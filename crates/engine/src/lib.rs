//! seq2formula engine, ported from Python stage by stage.
//!
//! Reference implementation: `engine/` in the repository root until the
//! cut-over (2.0.0). See `MIGRATION.md` for the porting plan.

/// Version of the migration scaffold, not of the product.
pub const SCAFFOLD_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Sanity check that the workspace builds and tests run.
#[must_use]
pub fn scaffold_ready() -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaffold_is_ready() {
        assert!(scaffold_ready());
        assert_eq!(SCAFFOLD_VERSION, "0.1.0");
    }
}
