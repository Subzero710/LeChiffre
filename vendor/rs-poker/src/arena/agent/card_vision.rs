use async_trait::async_trait;
use rand::seq::SliceRandom;

use crate::{
    arena::{GameState, action::AgentAction},
    core::{Card, CardBitSet, Hand, Rankable},
};

use super::{Agent, EquityAgent};

/// Equity decisions with all dealt hole cards known and future board cards unknown.
#[derive(Debug, Clone)]
pub struct CardVisionAgent {
    policy: EquityAgent,
}

impl CardVisionAgent {
    pub fn new(policy: EquityAgent) -> Self {
        Self { policy }
    }

    fn estimate_equity(&self, game_state: &GameState) -> f32 {
        let hero_seat = game_state.to_act_idx();
        let mut hands = Vec::with_capacity(game_state.num_players);
        let mut hero = 0;
        for (seat, hand) in game_state.hands.iter().enumerate() {
            if seat == hero_seat
                || game_state.player_active.get(seat)
                || game_state.player_all_in.get(seat)
            {
                if seat == hero_seat {
                    hero = hands.len();
                }
                let mut hand = *hand;
                hand.extend(game_state.board.iter().copied());
                hands.push(hand);
            }
        }

        let missing = 5 - game_state.board.len();
        if missing == 0 {
            return showdown_share(&hands, hero, &[]);
        }

        let mut remaining = CardBitSet::default();
        for card in game_state
            .board
            .iter()
            .copied()
            .chain(game_state.hands.iter().flat_map(Hand::iter))
        {
            remaining.remove(card);
        }
        let mut deck: Vec<Card> = remaining.into_iter().collect();
        let mut rng = rand::rng();
        let mut total = 0.0;
        for _ in 0..self.policy.iterations() {
            let (runout, _) = deck.partial_shuffle(&mut rng, missing);
            total += f64::from(showdown_share(&hands, hero, runout));
        }
        (total / self.policy.iterations() as f64) as f32
    }
}

fn showdown_share(hands: &[Hand], hero: usize, runout: &[Card]) -> f32 {
    let mut hero_hand = hands[hero];
    hero_hand.extend(runout.iter().copied());
    let hero_rank = hero_hand.rank();
    let mut ties = 1;
    for (index, hand) in hands.iter().enumerate() {
        if index == hero {
            continue;
        }
        let mut hand = *hand;
        hand.extend(runout.iter().copied());
        match hand.rank().cmp(&hero_rank) {
            std::cmp::Ordering::Greater => return 0.0,
            std::cmp::Ordering::Equal => ties += 1,
            std::cmp::Ordering::Less => {}
        }
    }
    1.0 / ties as f32
}

#[async_trait]
impl Agent for CardVisionAgent {
    async fn act(&mut self, _id: u128, game_state: &GameState) -> AgentAction {
        let equity = self.estimate_equity(game_state);
        let action = self.policy.action_for_equity(game_state, equity);
        tracing::trace!(equity, ?action, "card_vision decision");
        action
    }

    fn name(&self) -> &str {
        self.policy.name()
    }
}
