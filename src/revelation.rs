//! Revelation principle and direct mechanisms.

use crate::types::{BayesianGame, Payoff, Prob, TypeId};
use crate::beliefs::BeliefSystem;
use crate::equilibrium::Strategy;

/// A direct revelation mechanism: agents report their types, mechanism chooses allocation.
#[derive(Clone, Debug)]
pub struct DirectMechanism {
    /// Number of players.
    pub n_players: usize,
    /// Number of types per player.
    pub n_types: Vec<usize>,
    /// Number of outcomes.
    pub n_outcomes: usize,
    /// Allocation rule: outcome[type_profile_index] = outcome_index.
    pub allocation: Vec<usize>,
    /// Transfer rule: transfers[player][type_profile_index] = payment.
    pub transfers: Vec<Vec<Payoff>>,
}

impl DirectMechanism {
    /// Create a new direct mechanism.
    pub fn new(n_players: usize, n_types: Vec<usize>, n_outcomes: usize) -> Self {
        let n_profiles: usize = n_types.iter().product();
        Self {
            n_players,
            n_types,
            n_outcomes,
            allocation: vec![0; n_profiles],
            transfers: vec![vec![0.0; n_profiles]; n_players],
        }
    }

    /// Get the type profile index.
    fn type_profile_index(&self, types: &[TypeId]) -> usize {
        let mut idx = 0;
        for (p, &t) in types.iter().enumerate() {
            idx = idx * self.n_types[p] + t;
        }
        idx
    }

    /// Set the outcome for a type profile.
    pub fn set_outcome(&mut self, types: &[TypeId], outcome: usize, transfers: &[Payoff]) {
        let idx = self.type_profile_index(types);
        self.allocation[idx] = outcome;
        for (p, &tr) in transfers.iter().enumerate() {
            self.transfers[p][idx] = tr;
        }
    }

    /// Get the outcome for a type profile.
    pub fn get_outcome(&self, types: &[TypeId]) -> (usize, Vec<Payoff>) {
        let idx = self.type_profile_index(types);
        let transfers: Vec<Payoff> = (0..self.n_players).map(|p| self.transfers[p][idx]).collect();
        (self.allocation[idx], transfers)
    }
}

/// Check if a direct mechanism is incentive compatible (truthful reporting is optimal).
pub fn is_incentive_compatible(
    game: &BayesianGame,
    beliefs: &BeliefSystem,
    mechanism: &DirectMechanism,
    payoff_fn: &dyn Fn(usize, usize, &[Payoff]) -> Payoff,
) -> bool {
    for player in 0..game.n_players {
        let n_types = game.num_types(player);

        for true_type in 0..n_types {
            let truthful_utility = expected_mechanism_utility(
                game, beliefs, mechanism, player, true_type, true_type, payoff_fn,
            );

            for fake_type in 0..n_types {
                if fake_type == true_type {
                    continue;
                }
                let misreport_utility = expected_mechanism_utility(
                    game, beliefs, mechanism, player, true_type, fake_type, payoff_fn,
                );
                if misreport_utility > truthful_utility + 1e-10 {
                    return false;
                }
            }
        }
    }
    true
}

fn expected_mechanism_utility(
    game: &BayesianGame,
    beliefs: &BeliefSystem,
    mechanism: &DirectMechanism,
    player: usize,
    true_type: TypeId,
    report_type: TypeId,
    payoff_fn: &dyn Fn(usize, usize, &[Payoff]) -> Payoff,
) -> Payoff {
    let opp = 1 - player;
    let n_opp_types = game.num_types(opp);
    let mut expected = 0.0;

    for opp_t in 0..n_opp_types {
        let prob = beliefs.belief(player, true_type, opp_t);
        let types = if player == 0 {
            vec![report_type, opp_t]
        } else {
            vec![opp_t, report_type]
        };
        let (outcome, transfers) = mechanism.get_outcome(&types);
        let utility = payoff_fn(player, outcome, &transfers);
        expected += prob * utility;
    }

    expected
}

/// The Revelation Principle: any Bayesian game equilibrium can be represented
/// as a truthful direct mechanism.
pub fn apply_revelation_principle(
    game: &BayesianGame,
    equilibrium_strategies: &[Strategy],
) -> DirectMechanism {
    let n_players = game.n_players;
    let n_types: Vec<usize> = (0..n_players).map(|p| game.num_types(p)).collect();
    let n_outcomes = game.n_actions.iter().product();

    let mut mechanism = DirectMechanism::new(n_players, n_types.clone(), n_outcomes);
    let zero_transfers = vec![0.0; n_players];

    for t0 in 0..n_types[0] {
        for t1 in 0..n_types[1] {
            let a0 = equilibrium_strategies[0][t0];
            let a1 = equilibrium_strategies[1][t1];
            let outcome_idx = a0 * game.n_actions[1] + a1;
            mechanism.set_outcome(&[t0, t1], outcome_idx, &zero_transfers);
        }
    }

    mechanism
}

/// Model adverse selection: when one party has private information.
pub fn adverse_selection_model(
    n_quality_types: usize,
    quality_probs: Vec<Prob>,
    buyer_values: Vec<Payoff>,
    seller_costs: Vec<Payoff>,
) -> AdverseSelectionResult {
    let mut trade_occurs = vec![false; n_quality_types];
    let mut expected_buyer_value = 0.0;
    let mut total_prob = 0.0;

    for t in 0..n_quality_types {
        expected_buyer_value += quality_probs[t] * buyer_values[t];
        total_prob += quality_probs[t];
    }
    expected_buyer_value /= total_prob;

    for t in 0..n_quality_types {
        trade_occurs[t] = seller_costs[t] <= expected_buyer_value;
    }

    AdverseSelectionResult {
        buyer_offer: expected_buyer_value,
        trade_occurs,
        n_quality_types,
    }
}

/// Result of adverse selection analysis.
#[derive(Clone, Debug)]
pub struct AdverseSelectionResult {
    /// The price the buyer is willing to offer.
    pub buyer_offer: Payoff,
    /// Whether trade occurs for each quality type.
    pub trade_occurs: Vec<bool>,
    /// Number of quality types.
    pub n_quality_types: usize,
}

/// Check if the market unravels (adverse selection drives out high quality).
pub fn market_unravels(result: &AdverseSelectionResult) -> bool {
    if result.n_quality_types == 0 {
        return false;
    }
    let highest_trading = result.trade_occurs.iter().rposition(|&t| t);
    highest_trading == Some(0) || highest_trading.is_none()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{TypeSpace, BayesianGame};
    use crate::beliefs::BeliefSystem;

    #[test]
    fn test_direct_mechanism_creation() {
        let mech = DirectMechanism::new(2, vec![2, 2], 4);
        assert_eq!(mech.allocation.len(), 4);
    }

    #[test]
    fn test_set_get_outcome() {
        let mut mech = DirectMechanism::new(2, vec![2, 2], 4);
        mech.set_outcome(&[0, 1], 3, &[1.0, 2.0]);
        let (outcome, transfers) = mech.get_outcome(&[0, 1]);
        assert_eq!(outcome, 3);
        assert!((transfers[0] - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_revelation_principle() {
        let ts0 = TypeSpace::uniform(2);
        let ts1 = TypeSpace::uniform(1);
        let game = BayesianGame::new_2player(ts0, ts1, 2, 2);
        let _beliefs = BeliefSystem::from_common_prior(&game.type_spaces);
        let strategies = vec![vec![1, 1], vec![0]];
        let _mech = apply_revelation_principle(&game, &strategies);
    }

    #[test]
    fn test_adverse_selection_lemons() {
        let result = adverse_selection_model(
            2,
            vec![0.5, 0.5],
            vec![3.0, 8.0],
            vec![2.0, 5.0],
        );
        assert!((result.buyer_offer - 5.5).abs() < 1e-10);
        assert!(result.trade_occurs[0]);
        assert!(result.trade_occurs[1]);
    }

    #[test]
    fn test_market_no_unravel() {
        let result = adverse_selection_model(
            3,
            vec![0.33, 0.33, 0.34],
            vec![2.0, 5.0, 10.0],
            vec![1.0, 4.0, 9.0],
        );
        assert!(!market_unravels(&result));
    }

    #[test]
    fn test_incentive_compatible_mechanism() {
        let ts0 = TypeSpace::uniform(2);
        let ts1 = TypeSpace::uniform(2);
        let game = BayesianGame::new_2player(ts0, ts1, 2, 2);
        let beliefs = BeliefSystem::from_common_prior(&game.type_spaces);
        let mut mech = DirectMechanism::new(2, vec![2, 2], 4);
        let zero = [0.0, 0.0];
        for t0 in 0..2 {
            for t1 in 0..2 {
                mech.set_outcome(&[t0, t1], 0, &zero);
            }
        }
        let payoff_fn = |_player: usize, _outcome: usize, _transfers: &[Payoff]| 0.0;
        assert!(is_incentive_compatible(&game, &beliefs, &mech, &payoff_fn));
    }
}
