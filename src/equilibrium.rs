//! Bayes-Nash equilibrium computation.

use crate::types::{BayesianGame, Payoff, TypeId};
use crate::beliefs::BeliefSystem;

/// A pure strategy for a player in a Bayesian game: maps type → action.
pub type Strategy = Vec<usize>;

/// A Bayes-Nash equilibrium: one strategy per player.
#[derive(Clone, Debug)]
pub struct BayesNashEquilibrium {
    /// Strategy for each player: strategy[player] maps type → action.
    pub strategies: Vec<Strategy>,
    /// Expected payoff for each player.
    pub expected_payoffs: Vec<Payoff>,
}

/// Find all pure-strategy Bayes-Nash equilibria by enumeration.
///
/// For small games, enumerates all possible type-to-action mappings and
/// checks for mutual best responses.
#[allow(clippy::needless_range_loop)]
pub fn find_pure_bne(game: &BayesianGame, beliefs: &BeliefSystem) -> Vec<BayesNashEquilibrium> {
    let mut equilibria = Vec::new();

    // Enumerate all possible pure strategies for each player
    let strats_0 = all_pure_strategies(game.num_types(0), game.n_actions[0]);
    let strats_1 = all_pure_strategies(game.num_types(1), game.n_actions[1]);

    for s0 in &strats_0 {
        for s1 in &strats_1 {
            if is_bne(game, beliefs, s0, s1) {
                let ep = expected_payoffs(game, beliefs, s0, s1);
                equilibria.push(BayesNashEquilibrium {
                    strategies: vec![s0.clone(), s1.clone()],
                    expected_payoffs: ep,
                });
            }
        }
    }

    equilibria
}

/// Generate all pure strategies (all possible type → action mappings).
fn all_pure_strategies(n_types: usize, n_actions: usize) -> Vec<Strategy> {
    if n_types == 0 {
        return vec![vec![]];
    }
    let mut strategies = vec![vec![0; n_types]];
    for t in 0..n_types {
        let mut new_strats = Vec::new();
        for s in &strategies {
            for a in 0..n_actions {
                let mut ns = s.clone();
                ns[t] = a;
                new_strats.push(ns);
            }
        }
        strategies = new_strats;
    }
    strategies
}

/// Check if (s0, s1) is a Bayes-Nash equilibrium.
#[allow(clippy::needless_range_loop)]
fn is_bne(
    game: &BayesianGame,
    beliefs: &BeliefSystem,
    s0: &Strategy,
    s1: &Strategy,
) -> bool {
    let nt0 = game.num_types(0);
    let nt1 = game.num_types(1);
    let na0 = game.n_actions[0];
    let na1 = game.n_actions[1];

    // Check player 0: for each type, is their prescribed action optimal?
    for t0 in 0..nt0 {
        let current_payoff = expected_payoff_for_type(game, beliefs, 0, t0, s0[t0], s1);
        for alt_a in 0..na0 {
            if alt_a == s0[t0] {
                continue;
            }
            let alt_payoff = expected_payoff_for_type(game, beliefs, 0, t0, alt_a, s1);
            if alt_payoff > current_payoff + 1e-10 {
                return false;
            }
        }
    }

    // Check player 1
    for t1 in 0..nt1 {
        let current_payoff = expected_payoff_for_type(game, beliefs, 1, t1, s1[t1], s0);
        for alt_a in 0..na1 {
            if alt_a == s1[t1] {
                continue;
            }
            let alt_payoff = expected_payoff_for_type(game, beliefs, 1, t1, alt_a, s0);
            if alt_payoff > current_payoff + 1e-10 {
                return false;
            }
        }
    }

    true
}

/// Expected payoff for a player of a given type taking a given action,
/// given the opponent's strategy.
#[allow(clippy::needless_range_loop)]
fn expected_payoff_for_type(
    game: &BayesianGame,
    beliefs: &BeliefSystem,
    player: usize,
    own_type: TypeId,
    own_action: usize,
    opp_strategy: &Strategy,
) -> Payoff {
    let opp = 1 - player;
    let n_opp_types = game.num_types(opp);
    let mut expected = 0.0;

    for opp_t in 0..n_opp_types {
        let prob = beliefs.belief(player, own_type, opp_t);
        let opp_action = opp_strategy[opp_t];

        let payoff = if player == 0 {
            game.get_payoff(player, own_type, opp_t, own_action, opp_action)
        } else {
            game.get_payoff(player, opp_t, own_type, opp_action, own_action)
        };
        expected += prob * payoff;
    }

    expected
}

/// Compute expected payoffs for both players under given strategies.
#[allow(clippy::needless_range_loop)]
fn expected_payoffs(
    game: &BayesianGame,
    _beliefs: &BeliefSystem,
    s0: &Strategy,
    s1: &Strategy,
) -> Vec<Payoff> {
    let nt0 = game.num_types(0);
    let nt1 = game.num_types(1);
    let mut ep = vec![0.0; 2];

    for t0 in 0..nt0 {
        for t1 in 0..nt1 {
            let prob = game.type_profile_prob(t0, t1);
            ep[0] += prob * game.get_payoff(0, t0, t1, s0[t0], s1[t1]);
            ep[1] += prob * game.get_payoff(1, t0, t1, s0[t0], s1[t1]);
        }
    }

    ep
}

/// Find the best response for a player of a given type.
pub fn best_response(
    game: &BayesianGame,
    beliefs: &BeliefSystem,
    player: usize,
    own_type: TypeId,
    opp_strategy: &Strategy,
) -> Vec<usize> {
    let n_actions = game.n_actions[player];
    let mut best = Vec::new();
    let mut best_val = f64::NEG_INFINITY;

    for a in 0..n_actions {
        let val = expected_payoff_for_type(game, beliefs, player, own_type, a, opp_strategy);
        if val > best_val + 1e-10 {
            best_val = val;
            best.clear();
            best.push(a);
        } else if (val - best_val).abs() < 1e-10 {
            best.push(a);
        }
    }

    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{TypeSpace, BayesianGame};
    use crate::beliefs::BeliefSystem;

    fn simple_bayesian_pd() -> (BayesianGame, BeliefSystem) {
        // Two-type Prisoner's Dilemma variant
        let ts0 = TypeSpace::with_probs(vec![0.5, 0.5]); // Tough / Normal
        let ts1 = TypeSpace::uniform(1); // Single type
        let mut game = BayesianGame::new_2player(ts0.clone(), ts1.clone(), 2, 2);

        // Tough type: higher temptation to defect
        // (CC, CD, DC, DD) = (-1, -4, 1, -2) but note: a0=player0 action, a1=player1 action
        game.set_payoff(0, 0, 0, 0, 0, -1.0); // both cooperate
        game.set_payoff(0, 0, 0, 0, 1, -4.0); // P0 cooperate, P1 defect
        game.set_payoff(0, 0, 0, 1, 0, 1.0);  // P0 defect, P1 cooperate
        game.set_payoff(0, 0, 0, 1, 1, -2.0); // both defect

        // Normal type: standard PD
        game.set_payoff(0, 1, 0, 0, 0, -1.0);
        game.set_payoff(0, 1, 0, 0, 1, -3.0);
        game.set_payoff(0, 1, 0, 1, 0, 0.0);
        game.set_payoff(0, 1, 0, 1, 1, -2.0);

        // Player 1 payoffs (same for both P0 types)
        for t0 in 0..2 {
            game.set_payoff(1, t0, 0, 0, 0, -1.0); // both cooperate
            game.set_payoff(1, t0, 0, 0, 1, 1.0);  // P0 cooperate, P1 defect
            game.set_payoff(1, t0, 0, 1, 0, -3.0); // P0 defect, P1 cooperate
            game.set_payoff(1, t0, 0, 1, 1, -2.0); // both defect
        }

        let beliefs = BeliefSystem::from_common_prior(&[ts0, ts1]);
        (game, beliefs)
    }

    #[test]
    fn test_find_bne() {
        let (game, beliefs) = simple_bayesian_pd();
        let bne = find_pure_bne(&game, &beliefs);
        // Should find at least one BNE (both defect)
        assert!(!bne.is_empty());
    }

    #[test]
    fn test_bne_both_defect() {
        let (game, beliefs) = simple_bayesian_pd();
        let bne = find_pure_bne(&game, &beliefs);
        // At least one BNE where P1 always defects
        let has_defect = bne.iter().any(|eq| eq.strategies[1][0] == 1);
        assert!(has_defect);
    }

    #[test]
    fn test_best_response() {
        let (game, beliefs) = simple_bayesian_pd();
        let s1 = vec![1]; // P1 always defects
        // Check payoff: for P0 type 0, action D vs opponent D
        let payoff_d = game.get_payoff(0, 0, 0, 1, 1); // type0, opponent type 0, both defect
        let payoff_c = game.get_payoff(0, 0, 0, 0, 1); // type0, opponent type 0, cooperate vs defect
        assert!(payoff_d > payoff_c, "D={} C={}", payoff_d, payoff_c);
        let br = best_response(&game, &beliefs, 0, 0, &s1);
        assert!(br.contains(&1), "BR = {:?}", br);
    }

    #[test]
    fn test_all_strategies_enumerated() {
        let strats = all_pure_strategies(2, 3);
        assert_eq!(strats.len(), 9); // 3^2
    }
}
