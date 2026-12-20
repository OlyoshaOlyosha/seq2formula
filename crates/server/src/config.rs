//! Shared run configuration for seq2formula.
//!
//! Every engine takes a [`CommonConfig`] slice of the server settings; the
//! per-mode engines add their own knobs on top (see the `engine` crate).

use serde::{Deserialize, Serialize};

/// Knobs shared by the sequence, curve and neuro engines.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CommonConfig {
    /// Deterministic replay seed; the server always fills it in.
    pub seed: u64,
    /// Population size.
    pub population: usize,
    /// Generation budget.
    pub max_generations: u64,
    /// Tournament size.
    pub tournament: usize,
    /// Crossover probability.
    pub p_crossover: f64,
    /// Mutation probability.
    pub p_mutate: f64,
    /// Elites kept each generation.
    pub elitism: usize,
    /// Binary operators to allow; `None` = the full set.
    pub allowed_ops: Option<Vec<String>>,
    /// Unary functions to allow; `None` = the full set.
    pub allowed_funcs: Option<Vec<String>>,
    /// Special constants (`"pi"`, `"e"`) to allow; `None` = both.
    pub allowed_consts: Option<Vec<String>>,
}

/// Dashboard-adjustable settings, persisted in `data/settings.json`.
///
/// Mirrors Python's `DEFAULT_SETTINGS`; an unknown stored key is dropped, a
/// missing one keeps its default.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Settings {
    /// Population size for a run that does not carry its own.
    pub population: usize,
    /// Generation budget for a run that does not carry its own.
    pub max_generations: u64,
    /// Upper bound of the dashboard speed slider (generations per second).
    pub speed_max: f64,
    /// Speed the slider starts at (generations per second).
    #[serde(default = "limit_speed")]
    pub speed: f64,
    /// Parsimony penalty of the sequence engine.
    pub parsimony: f64,
    /// Maximum tree depth of the sequence engine.
    pub max_depth: usize,
    /// Tournament size.
    pub tournament: usize,
    /// Crossover probability.
    pub p_crossover: f64,
    /// Mutation probability.
    pub p_mutate: f64,
    /// Elites kept each generation.
    pub elitism: usize,
    /// Populations evolved in lockstep (the portfolio search).
    #[serde(default = "one_population")]
    pub portfolio: usize,
    /// Smallest allowed formula size (0 = no lower bound).
    #[serde(default)]
    pub min_size: usize,
    /// Largest allowed formula size (0 = no upper bound).
    #[serde(default)]
    pub max_size: usize,
    /// Generations the shrink phase lasts (0 = off).
    pub shrink_generations: u64,
    /// Parsimony penalty during the shrink phase.
    pub shrink_parsimony: f64,
    /// Generations per autopilot item.
    pub autopilot_gens: u64,
    /// Flash the window when a run finishes.
    pub notify_flash: bool,
    /// Play a sound when a run finishes.
    pub notify_sound: bool,
    /// Sound volume, 0..1.
    pub notify_volume: f64,
}

/// Serde default of the portfolio size: one population, the old behavior.
fn one_population() -> usize {
    1
}

/// Serde default of the startup speed (the slider's initial position).
fn limit_speed() -> f64 {
    1000.0
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            population: 500,
            max_generations: 10_000,
            speed_max: 1000.0,
            speed: 1000.0,
            parsimony: 0.003,
            max_depth: 6,
            tournament: 3,
            p_crossover: 1.0,
            p_mutate: 0.25,
            elitism: 2,
            portfolio: 1,
            min_size: 0,
            max_size: 0,
            shrink_generations: 0,
            shrink_parsimony: 0.02,
            autopilot_gens: 500,
            notify_flash: true,
            notify_sound: true,
            notify_volume: 0.1,
        }
    }
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::Settings;

    #[test]
    fn unknown_keys_are_dropped_and_missing_ones_defaulted() {
        let partial = r#"{"population": 300, "nonsense": true}"#;
        let merged: Settings = {
            let stored: serde_json::Value = serde_json::from_str(partial).expect("valid json");
            let mut base = serde_json::to_value(Settings::default()).expect("serializes");
            if let (serde_json::Value::Object(base), serde_json::Value::Object(stored)) =
                (&mut base, stored)
            {
                for (k, v) in stored {
                    if base.contains_key(&k) {
                        base.insert(k, v);
                    }
                }
            }
            serde_json::from_value(base).expect("merged settings")
        };
        assert_eq!(merged.population, 300);
        assert_eq!(merged.max_generations, 10_000);
    }
}
