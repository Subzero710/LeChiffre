#![cfg(all(feature = "arena", feature = "serde"))]

use rand::{SeedableRng, rngs::StdRng};
use rs_poker::{
    arena::{
        Agent, GameState, GameStateBuilder, HoldemSimulationBuilder,
        action::AgentAction,
        agent::{AgentConfig, ConfigAgentBuilder},
        comparison::ComparisonBuilder,
        game_state::Round,
    },
    core::Hand,
};
use serde_json::{Value, json};

fn state(board: &str, holes: &[&str], hero: usize) -> GameState {
    let board = Hand::new_from_str(board).unwrap();
    let mut gs = GameStateBuilder::new()
        .stacks(vec![200; holes.len()])
        .blinds(2, 1)
        .round(if board.count() == 5 {
            Round::River
        } else {
            Round::Turn
        })
        .build()
        .unwrap();
    gs.board.extend(board.iter());
    for (seat, cards) in holes.iter().enumerate() {
        gs.hands[seat] = Hand::new_from_str(cards).unwrap();
        gs.hands[seat].extend(board.iter());
    }
    gs.round_data.to_act_idx = hero;
    gs.round_data.bet = 10;
    gs.round_data.min_raise = 10;
    gs.total_pot = 100;
    gs
}

fn agent(iterations: usize) -> Box<dyn Agent> {
    ConfigAgentBuilder::from_json(
        &json!({"type":"card_vision","name":"card_vision","iterations":iterations}).to_string(),
    )
    .unwrap()
    .player_idx(0)
    .build()
}

#[tokio::test]
async fn river_decision_uses_the_actual_opponent_cards() {
    let mut bot = agent(1);
    let mut gs = state("Kc9d7h4s3c", &["AsAh", "2d2h"], 0);
    let before = gs.clone();
    let action = bot.act(1, &gs).await;
    assert_eq!(action, AgentAction::Bet(110));
    assert!(gs.validate_bet_amount(110).is_ok());
    assert_eq!(gs, before);

    gs.hands[1] = Hand::new_from_str("KsKh").unwrap();
    gs.hands[1].extend(gs.board.iter().copied());
    assert_eq!(bot.act(1, &gs).await, AgentAction::Fold);
}

#[tokio::test]
async fn folded_players_are_excluded_and_all_in_players_still_contend() {
    let mut bot = agent(1);
    let mut gs = state("Kc9d7h4s3c", &["KsKh", "AsAh", "2d2h"], 1);
    gs.player_active.disable(0);
    assert_eq!(bot.act(1, &gs).await, AgentAction::Bet(110));

    let mut gs = state("Kc9d7h4s3c", &["QsQh", "AsAh", "KsKh"], 1);
    gs.player_active.disable(0);
    gs.player_active.disable(2);
    gs.player_all_in.enable(2);
    gs.stacks[2] = 0;
    assert_eq!(bot.act(1, &gs).await, AgentAction::Fold);
}

#[tokio::test]
async fn river_ties_share_equity_including_all_in_players() {
    let mut bot = agent(1);
    let mut gs = state("AsKsQsJsTs", &["2c3c", "4d5d"], 0);
    gs.round_data.bet = 100;
    assert_eq!(bot.act(1, &gs).await, AgentAction::Call);

    let mut gs = state("AsKsQsJsTs", &["2c3c", "4d5d", "6h7h"], 0);
    gs.player_active.disable(2);
    gs.player_all_in.enable(2);
    gs.stacks[2] = 0;
    gs.total_pot = 30;
    gs.round_data.bet = 20;
    assert_eq!(bot.act(1, &gs).await, AgentAction::Fold);
}

#[tokio::test]
async fn future_board_excludes_cards_of_folded_players() {
    let mut bot = agent(1000);
    let mut gs = state(
        "2h3h9sTc",
        &["AhKh", "2c2d", "4h5h", "6h7h", "8h9h", "ThJh", "QhAs"],
        0,
    );
    for seat in 2..7 {
        gs.player_active.disable(seat);
    }
    gs.round_data.bet = 1;
    assert_eq!(bot.act(1, &gs).await, AgentAction::Fold);
}

#[test]
fn card_vision_config_uses_equity_defaults_and_validation() {
    let cfg: AgentConfig = serde_json::from_value(json!({"type":"card_vision"})).unwrap();
    cfg.validate().unwrap();
    let saved = serde_json::to_value(&cfg).unwrap();
    assert_eq!(saved["type"], "card_vision");
    assert_eq!(saved["iterations"], 1000);
    assert_eq!(
        ConfigAgentBuilder::new(cfg)
            .unwrap()
            .player_idx(2)
            .build()
            .name(),
        "card_vision-2"
    );

    for invalid in [
        json!({"iterations":0}),
        json!({"small_edge":0.5}),
        json!({"large_edge":1.1}),
        json!({"small_bet_pot":0}),
        json!({"medium_bet_pot":2}),
    ] {
        let mut value = json!({"type":"card_vision"});
        value
            .as_object_mut()
            .unwrap()
            .extend(invalid.as_object().unwrap().clone());
        assert!(ConfigAgentBuilder::from_json(&value.to_string()).is_err());
    }
}

fn profile() -> Value {
    let mut profile: Value =
        serde_json::from_str(include_str!("../../../agents/card_vision.json")).unwrap();
    profile["iterations"] = json!(16);
    profile
}

#[tokio::test]
async fn card_vision_profile_plays_a_six_player_table() {
    let configs: Vec<AgentConfig> = vec![
        profile(),
        json!({"type":"equity","iterations":16}),
        json!({"type":"calling"}),
        json!({"type":"calling"}),
        json!({"type":"random"}),
        json!({"type":"folding"}),
    ]
    .into_iter()
    .map(|value| serde_json::from_value(value).unwrap())
    .collect();
    for hand in 0..12 {
        let state = GameStateBuilder::new()
            .stacks(vec![200; 6])
            .blinds(2, 1)
            .dealer_idx(hand % 6)
            .max_raises_per_round(None)
            .build()
            .unwrap();
        let agents = configs
            .iter()
            .enumerate()
            .map(|(seat, config)| {
                ConfigAgentBuilder::new(config.clone())
                    .unwrap()
                    .player_idx(seat)
                    .build()
            })
            .collect();
        let mut sim = HoldemSimulationBuilder::default()
            .game_state(state)
            .agents(agents)
            .build_with_rng(StdRng::seed_from_u64(123 + hand as u64))
            .unwrap();
        assert_eq!(sim.agents[0].name(), "card_vision");
        sim.run().await;
        assert_eq!(sim.game_state.round, Round::Complete);
        assert_eq!(sim.game_state.stacks.iter().sum::<i64>(), 1200);
    }
}

#[tokio::test]
async fn native_comparison_accepts_card_vision() {
    let comparison = ComparisonBuilder::new()
        .num_games(1)
        .players_per_table(2)
        .big_blind(2)
        .small_blind(1)
        .min_stack_bb(10.0)
        .max_stack_bb(10.0)
        .seed(123)
        .add_agent_config(serde_json::from_value(profile()).unwrap())
        .add_agent_config(AgentConfig::Calling {
            name: Some("Calling".into()),
        })
        .build()
        .unwrap();
    let report = comparison.run().await.unwrap();
    assert_eq!(report.total_games(), 2);
    assert_eq!(
        report.get_agent_stats("card_vision").unwrap().total_games,
        2
    );
}
