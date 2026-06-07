//! Type spaces and common prior distributions.

/// A type identifier for a player.
pub type TypeId = usize;

/// A probability value.
pub type Prob = f64;

/// A payoff value.
pub type Payoff = f64;

/// A player's type space: the set of possible types and their probabilities.
#[derive(Clone, Debug)]
pub struct TypeSpace {
    /// Number of possible types for this player.
    pub n_types: usize,
    /// Probability of each type (must sum to 1.0).
    pub probabilities: Vec<Prob>,
    /// Labels for each type.
    pub labels: Vec<String>,
}

impl TypeSpace {
    /// Create a uniform type space.
    pub fn uniform(n_types: usize) -> Self {
        Self {
            n_types,
            probabilities: vec![1.0 / n_types as f64; n_types],
            labels: (0..n_types).map(|i| format!("Type{}", i)).collect(),
        }
    }

    /// Create a type space with given probabilities.
    pub fn with_probs(probabilities: Vec<Prob>) -> Self {
        let n = probabilities.len();
        Self {
            n_types: n,
            probabilities,
            labels: (0..n).map(|i| format!("Type{}", i)).collect(),
        }
    }

    /// Get the probability of a type.
    pub fn prob(&self, t: TypeId) -> Prob {
        self.probabilities[t]
    }

    /// Check if the type space is valid (probabilities sum to 1).
    pub fn is_valid(&self) -> bool {
        let sum: Prob = self.probabilities.iter().sum();
        (sum - 1.0).abs() < 1e-8
    }
}

/// A 2-player Bayesian game specification.
#[derive(Clone, Debug)]
pub struct BayesianGame {
    /// Number of players (always 2).
    pub n_players: usize,
    /// Type space for each player.
    pub type_spaces: Vec<TypeSpace>,
    /// Number of actions available to each player.
    pub n_actions: Vec<usize>,
    /// Payoff function stored as payoff[player][type0][type1][action0][action1]
    pub payoffs: Vec<Vec<Vec<Vec<Vec<Payoff>>>>>,
}

impl BayesianGame {
    /// Create a 2-player Bayesian game with types and actions.
    pub fn new_2player(
        type_space_0: TypeSpace,
        type_space_1: TypeSpace,
        n_actions_0: usize,
        n_actions_1: usize,
    ) -> Self {
        let nt0 = type_space_0.n_types;
        let nt1 = type_space_1.n_types;

        // Initialize payoffs to zero: payoffs[player][t0][t1][a0][a1]
        let mut payoffs = Vec::new();
        for _p in 0..2 {
            let mut by_t0 = Vec::new();
            for _t0 in 0..nt0 {
                let mut by_t1 = Vec::new();
                for _t1 in 0..nt1 {
                    let mut by_a0 = Vec::new();
                    for _a0 in 0..n_actions_0 {
                        let row = vec![0.0_f64; n_actions_1];
                        by_a0.push(row);
                    }
                    by_t1.push(by_a0);
                }
                by_t0.push(by_t1);
            }
            payoffs.push(by_t0);
        }

        Self {
            n_players: 2,
            type_spaces: vec![type_space_0, type_space_1],
            n_actions: vec![n_actions_0, n_actions_1],
            payoffs,
        }
    }

    /// Set a payoff for a specific type and action profile.
    pub fn set_payoff(
        &mut self,
        player: usize,
        t0: TypeId,
        t1: TypeId,
        a0: usize,
        a1: usize,
        payoff: Payoff,
    ) {
        self.payoffs[player][t0][t1][a0][a1] = payoff;
    }

    /// Get a payoff.
    pub fn get_payoff(
        &self,
        player: usize,
        t0: TypeId,
        t1: TypeId,
        a0: usize,
        a1: usize,
    ) -> Payoff {
        self.payoffs[player][t0][t1][a0][a1]
    }

    /// Get the joint probability of a type profile.
    pub fn type_profile_prob(&self, t0: TypeId, t1: TypeId) -> Prob {
        self.type_spaces[0].prob(t0) * self.type_spaces[1].prob(t1)
    }

    /// Number of types for a player.
    pub fn num_types(&self, player: usize) -> usize {
        self.type_spaces[player].n_types
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_uniform_type_space() {
        let ts = TypeSpace::uniform(3);
        assert_eq!(ts.n_types, 3);
        assert!(ts.is_valid());
        assert!((ts.prob(0) - 1.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_type_space_validity() {
        let ts = TypeSpace::with_probs(vec![0.3, 0.7]);
        assert!(ts.is_valid());
        let bad = TypeSpace::with_probs(vec![0.3, 0.3]);
        assert!(!bad.is_valid());
    }

    #[test]
    fn test_bayesian_game_creation() {
        let ts0 = TypeSpace::uniform(2);
        let ts1 = TypeSpace::uniform(2);
        let game = BayesianGame::new_2player(ts0, ts1, 2, 2);
        assert_eq!(game.n_players, 2);
        assert_eq!(game.n_actions, vec![2, 2]);
    }

    #[test]
    fn test_set_get_payoff() {
        let ts0 = TypeSpace::uniform(2);
        let ts1 = TypeSpace::uniform(2);
        let mut game = BayesianGame::new_2player(ts0, ts1, 2, 2);
        game.set_payoff(0, 0, 0, 1, 0, 5.0);
        assert!((game.get_payoff(0, 0, 0, 1, 0) - 5.0).abs() < 1e-10);
    }

    #[test]
    fn test_type_profile_prob() {
        let ts0 = TypeSpace::with_probs(vec![0.6, 0.4]);
        let ts1 = TypeSpace::with_probs(vec![0.3, 0.7]);
        let game = BayesianGame::new_2player(ts0, ts1, 2, 2);
        assert!((game.type_profile_prob(0, 1) - 0.42).abs() < 1e-10);
    }
}
