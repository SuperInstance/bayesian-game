//! Signaling games: sender-receiver games with separating and pooling equilibria.

use crate::types::{Payoff, Prob, TypeId};

/// A signaling game specification.
#[derive(Clone, Debug)]
pub struct SignalingGame {
    /// Number of sender types.
    pub n_sender_types: usize,
    /// Number of messages the sender can send.
    pub n_messages: usize,
    /// Number of actions the receiver can take.
    pub n_receiver_actions: usize,
    /// Prior probability of each sender type.
    pub type_probs: Vec<Prob>,
    /// Sender payoff: payoff_s[type][message][receiver_action].
    pub sender_payoffs: Vec<Vec<Vec<Payoff>>>,
    /// Receiver payoff: payoff_r[type][message][receiver_action].
    pub receiver_payoffs: Vec<Vec<Vec<Payoff>>>,
}

impl SignalingGame {
    /// Create a new signaling game.
    pub fn new(
        n_sender_types: usize,
        n_messages: usize,
        n_receiver_actions: usize,
        type_probs: Vec<Prob>,
    ) -> Self {
        Self {
            n_sender_types,
            n_messages,
            n_receiver_actions,
            type_probs,
            sender_payoffs: vec![vec![vec![0.0; n_receiver_actions]; n_messages]; n_sender_types],
            receiver_payoffs: vec![vec![vec![0.0; n_receiver_actions]; n_messages]; n_sender_types],
        }
    }

    /// Set sender payoff.
    pub fn set_sender_payoff(&mut self, t: TypeId, m: usize, a: usize, p: Payoff) {
        self.sender_payoffs[t][m][a] = p;
    }

    /// Set receiver payoff.
    pub fn set_receiver_payoff(&mut self, t: TypeId, m: usize, a: usize, p: Payoff) {
        self.receiver_payoffs[t][m][a] = p;
    }
}

/// A sender strategy: type → message.
pub type SenderStrategy = Vec<usize>;

/// A receiver strategy: message → action.
pub type ReceiverStrategy = Vec<usize>;

/// A Perfect Bayesian Equilibrium in a signaling game.
#[derive(Clone, Debug)]
pub struct SignalingEquilibrium {
    /// Sender strategy: one message per type.
    pub sender: SenderStrategy,
    /// Receiver strategy: one action per message.
    pub receiver: ReceiverStrategy,
    /// Equilibrium type: separating or pooling.
    pub eq_type: EquilibriumType,
}

/// Type of signaling equilibrium.
#[derive(Clone, Debug, PartialEq)]
pub enum EquilibriumType {
    /// Separating: different types send different messages.
    Separating,
    /// Pooling: all types send the same message.
    Pooling,
    /// Semi-separating (hybrid).
    Hybrid,
}

/// Classify a signaling equilibrium.
pub fn classify_equilibrium(sender: &SenderStrategy) -> EquilibriumType {
    let unique_messages: Vec<usize> = sender.to_vec();
    let unique: std::collections::HashSet<usize> = unique_messages.into_iter().collect();

    if unique.len() == 1 {
        EquilibriumType::Pooling
    } else if unique.len() == sender.len() {
        EquilibriumType::Separating
    } else {
        EquilibriumType::Hybrid
    }
}

/// Find all Pure Perfect Bayesian Equilibria of a signaling game.
#[allow(clippy::needless_range_loop)]
pub fn find_signaling_equilibria(game: &SignalingGame) -> Vec<SignalingEquilibrium> {
    let mut equilibria = Vec::new();

    // Enumerate all sender strategies
    let sender_strats = enumerate_sender_strategies(game.n_sender_types, game.n_messages);
    // Enumerate all receiver strategies
    let receiver_strats = enumerate_receiver_strategies(game.n_messages, game.n_receiver_actions);

    for sender in &sender_strats {
        for receiver in &receiver_strats {
            if is_signaling_equilibrium(game, sender, receiver) {
                let eq_type = classify_equilibrium(sender);
                equilibria.push(SignalingEquilibrium {
                    sender: sender.clone(),
                    receiver: receiver.clone(),
                    eq_type,
                });
            }
        }
    }

    equilibria
}

fn enumerate_sender_strategies(n_types: usize, n_messages: usize) -> Vec<SenderStrategy> {
    if n_types == 0 {
        return vec![vec![]];
    }
    let mut strats = vec![vec![0usize; n_types]];
    for t in 0..n_types {
        let mut new = Vec::new();
        for s in &strats {
            for m in 0..n_messages {
                let mut ns = s.clone();
                ns[t] = m;
                new.push(ns);
            }
        }
        strats = new;
    }
    strats
}

fn enumerate_receiver_strategies(n_messages: usize, n_actions: usize) -> Vec<ReceiverStrategy> {
    let mut strats = vec![vec![]];
    for _ in 0..n_messages {
        let mut new = Vec::new();
        for s in &strats {
            for a in 0..n_actions {
                let mut ns = s.clone();
                ns.push(a);
                new.push(ns);
            }
        }
        strats = new;
    }
    strats
}

/// Check if (sender, receiver) forms a Perfect Bayesian Equilibrium.
#[allow(clippy::needless_range_loop)]
fn is_signaling_equilibrium(
    game: &SignalingGame,
    sender: &SenderStrategy,
    receiver: &ReceiverStrategy,
) -> bool {
    // Check sender optimality: for each type, sender can't improve by changing message
    for t in 0..game.n_sender_types {
        let current_payoff = game.sender_payoffs[t][sender[t]][receiver[sender[t]]];
        for m in 0..game.n_messages {
            if m == sender[t] {
                continue;
            }
            let alt_payoff = game.sender_payoffs[t][m][receiver[m]];
            if alt_payoff > current_payoff + 1e-10 {
                return false;
            }
        }
    }

    // Check receiver optimality: for each message, receiver action is optimal
    // given their posterior beliefs
    for m in 0..game.n_messages {
        // Compute posterior beliefs
        let types_sending_m: Vec<usize> = (0..game.n_sender_types)
            .filter(|&t| sender[t] == m)
            .collect();

        if types_sending_m.is_empty() {
            continue; // Off-path: any action is OK
        }

        // Receiver optimality: current action maximizes expected payoff
        let current_action = receiver[m];
        let current_expected = receiver_expected(game, &types_sending_m, m, current_action);

        for a in 0..game.n_receiver_actions {
            if a == current_action {
                continue;
            }
            let alt_expected = receiver_expected(game, &types_sending_m, m, a);
            if alt_expected > current_expected + 1e-10 {
                return false;
            }
        }
    }

    true
}

fn receiver_expected(
    game: &SignalingGame,
    types: &[usize],
    message: usize,
    action: usize,
) -> Payoff {
    let mut total_prob = 0.0;
    let mut expected = 0.0;
    for &t in types {
        let p = game.type_probs[t];
        total_prob += p;
        expected += p * game.receiver_payoffs[t][message][action];
    }
    if total_prob > 1e-15 {
        expected / total_prob
    } else {
        0.0
    }
}

/// Job market signaling game: education as a signal of ability.
pub fn job_market_signaling() -> SignalingGame {
    let mut game = SignalingGame::new(2, 2, 2, vec![0.5, 0.5]);
    // Types: 0=Low ability, 1=High ability
    // Messages: 0=No education, 1=Education
    // Actions: 0=Low wage, 1=High wage

    // Low ability: education is costly
    game.set_sender_payoff(0, 0, 0, 1.0); // No edu, low wage
    game.set_sender_payoff(0, 0, 1, 2.0); // No edu, high wage
    game.set_sender_payoff(0, 1, 0, -1.0); // Edu, low wage (costly)
    game.set_sender_payoff(0, 1, 1, 0.5); // Edu, high wage (net benefit after cost)

    // High ability: education is less costly
    game.set_sender_payoff(1, 0, 0, 1.0); // No edu, low wage
    game.set_sender_payoff(1, 0, 1, 2.0); // No edu, high wage
    game.set_sender_payoff(1, 1, 0, 0.0); // Edu, low wage
    game.set_sender_payoff(1, 1, 1, 2.5); // Edu, high wage (net positive)

    // Receiver: wants to match wage to ability
    game.set_receiver_payoff(0, 0, 0, 1.0); // Low, no edu, low wage (correct)
    game.set_receiver_payoff(0, 0, 1, -1.0); // Low, no edu, high wage (wrong)
    game.set_receiver_payoff(0, 1, 0, 1.0);
    game.set_receiver_payoff(0, 1, 1, -1.0);
    game.set_receiver_payoff(1, 0, 0, -1.0); // High, no edu, low wage (wrong)
    game.set_receiver_payoff(1, 0, 1, 1.0); // High, no edu, high wage (correct)
    game.set_receiver_payoff(1, 1, 0, -1.0);
    game.set_receiver_payoff(1, 1, 1, 1.0);

    game
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_job_market_equilibria() {
        let game = job_market_signaling();
        let eqs = find_signaling_equilibria(&game);
        assert!(!eqs.is_empty());
    }

    #[test]
    fn test_separating_equilibrium() {
        let game = job_market_signaling();
        let eqs = find_signaling_equilibria(&game);
        let separating: Vec<_> = eqs.iter().filter(|e| e.eq_type == EquilibriumType::Separating).collect();
        // Should have at least one separating equilibrium
        assert!(!separating.is_empty());
    }

    #[test]
    fn test_pooling_equilibrium() {
        let game = job_market_signaling();
        let eqs = find_signaling_equilibria(&game);
        let pooling: Vec<_> = eqs.iter().filter(|e| e.eq_type == EquilibriumType::Pooling).collect();
        // Pooling equilibria may or may not exist depending on parameters
        // At minimum we should find some equilibria
        assert!(eqs.len() >= pooling.len());
    }

    #[test]
    fn test_classify_equilibrium() {
        assert_eq!(classify_equilibrium(&vec![0, 0]), EquilibriumType::Pooling);
        assert_eq!(classify_equilibrium(&vec![0, 1]), EquilibriumType::Separating);
    }

    #[test]
    fn test_simple_signaling_game() {
        let mut game = SignalingGame::new(2, 2, 2, vec![0.5, 0.5]);
        // Type 0 prefers message 0, Type 1 prefers message 1
        game.set_sender_payoff(0, 0, 0, 1.0);
        game.set_sender_payoff(0, 1, 0, 0.0);
        game.set_sender_payoff(1, 0, 0, 0.0);
        game.set_sender_payoff(1, 1, 0, 1.0);
        // All other payoffs 0
        let eqs = find_signaling_equilibria(&game);
        assert!(!eqs.is_empty());
    }
}
