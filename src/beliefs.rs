//! Belief systems and Bayesian updating.

use crate::types::{Prob, TypeId, TypeSpace};

/// A belief system: for each player, the probability distribution over opponent types
/// conditional on their own type.
#[derive(Clone, Debug)]
pub struct BeliefSystem {
    /// beliefs[player][own_type][opponent_type] = probability
    pub beliefs: Vec<Vec<Vec<Prob>>>,
}

impl BeliefSystem {
    /// Create beliefs from a common prior (independent types).
    pub fn from_common_prior(type_spaces: &[TypeSpace]) -> Self {
        let n_players = type_spaces.len();
        let mut beliefs = Vec::new();

        for player in 0..n_players {
            let opp = 1 - player;
            let n_own = type_spaces[player].n_types;
            let _n_opp = type_spaces[opp].n_types;

            let mut player_beliefs = Vec::new();
            for _own_t in 0..n_own {
                // With independent types, beliefs = marginal of prior
                player_beliefs.push(type_spaces[opp].probabilities.clone());
            }
            beliefs.push(player_beliefs);
        }

        Self { beliefs }
    }

    /// Create beliefs with correlation (conditional probabilities given own type).
    pub fn with_correlation(
        conditional_probs: Vec<Vec<Vec<Prob>>>,
    ) -> Self {
        Self { beliefs: conditional_probs }
    }

    /// Get the probability a player assigns to an opponent's type.
    pub fn belief(&self, player: usize, own_type: TypeId, opp_type: TypeId) -> Prob {
        self.beliefs[player][own_type][opp_type]
    }

    /// Update beliefs using Bayes' rule.
    ///
    /// Given a prior belief P(opp_type) and a signal likelihood P(signal|opp_type),
    /// compute P(opp_type|signal) ∝ P(signal|opp_type) × P(opp_type).
    pub fn bayesian_update(
        prior: &[Prob],
        likelihood: &[Prob],
    ) -> Vec<Prob> {
        let n = prior.len();
        let mut posterior = vec![0.0; n];
        let mut total = 0.0;

        for i in 0..n {
            posterior[i] = likelihood[i] * prior[i];
            total += posterior[i];
        }

        if total > 1e-15 {
            for p in &mut posterior {
                *p /= total;
            }
        }

        posterior
    }

    /// Check if beliefs are consistent (probabilities sum to 1).
    pub fn is_consistent(&self) -> bool {
        for player_beliefs in &self.beliefs {
            for type_beliefs in player_beliefs {
                let sum: Prob = type_beliefs.iter().sum();
                if (sum - 1.0).abs() > 1e-8 {
                    return false;
                }
            }
        }
        true
    }
}

/// A signal that a player can observe.
#[derive(Clone, Debug)]
pub struct Signal {
    /// Signal name.
    pub name: String,
    /// Likelihood of this signal for each opponent type.
    pub likelihood: Vec<Prob>,
}

impl Signal {
    /// Create a perfect signal (fully reveals the type).
    pub fn perfect_revelation(n_types: usize, revealed_type: TypeId) -> Self {
        let mut likelihood = vec![0.0; n_types];
        likelihood[revealed_type] = 1.0;
        Self {
            name: format!("PerfectSignal_{}", revealed_type),
            likelihood,
        }
    }

    /// Create a noisy signal.
    pub fn noisy(n_types: usize, true_type: TypeId, accuracy: Prob) -> Self {
        let mut likelihood = vec![(1.0 - accuracy) / (n_types - 1).max(1) as f64; n_types];
        likelihood[true_type] = accuracy;
        Self {
            name: format!("NoisySignal_{}", true_type),
            likelihood,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_beliefs_from_prior() {
        let ts0 = TypeSpace::uniform(2);
        let ts1 = TypeSpace::uniform(2);
        let beliefs = BeliefSystem::from_common_prior(&[ts0, ts1]);
        assert!(beliefs.is_consistent());
        assert!((beliefs.belief(0, 0, 0) - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_bayesian_update() {
        let prior = vec![0.5, 0.5];
        let likelihood = vec![0.9, 0.1]; // Signal much more likely for type 0
        let posterior = BeliefSystem::bayesian_update(&prior, &likelihood);
        assert!(posterior[0] > 0.8); // Should heavily favor type 0
        let sum: Prob = posterior.iter().sum();
        assert!((sum - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_perfect_signal() {
        let sig = Signal::perfect_revelation(3, 1);
        assert_eq!(sig.likelihood, vec![0.0, 1.0, 0.0]);
    }

    #[test]
    fn test_noisy_signal() {
        let sig = Signal::noisy(2, 0, 0.8);
        assert!((sig.likelihood[0] - 0.8).abs() < 1e-10);
        assert!((sig.likelihood[1] - 0.2).abs() < 1e-10);
    }

    #[test]
    fn test_update_with_perfect_signal() {
        let prior = vec![0.3, 0.7];
        let sig = Signal::perfect_revelation(2, 0);
        let posterior = BeliefSystem::bayesian_update(&prior, &sig.likelihood);
        assert!((posterior[0] - 1.0).abs() < 1e-10);
        assert!((posterior[1] - 0.0).abs() < 1e-10);
    }
}
