use lechiffre_noregrets::{
    bridge::card_to_noregrets,
    diagnostics::{LookupStatus, MAX_EXAMPLES, write_table_report},
    rs_agent::{AgentReference, NoRegretsAgent},
    table_arena::PreparedTable,
};
use noregrets::{
    abstraction::preflop_bucket,
    cards::fresh_deck,
    cfr::make_key,
    engine::{Hand, PlayerAction},
};
use rand::{SeedableRng, rngs::SmallRng};
use rs_poker::arena::{
    Agent, GameState, GameStateBuilder,
    action::{Action, AgentAction, GameStartPayload},
};
use serde_json::json;
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let p = std::env::temp_dir().join(format!(
            "noregrets-diagnostics-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn preflop() -> GameState {
    let mut gs = GameStateBuilder::new()
        .stacks([20, 20])
        .blinds(2, 1)
        .dealer_idx(0)
        .max_raises_per_round(None)
        .build()
        .unwrap();
    for _ in 0..3 {
        gs.advance_round();
    }
    gs.do_bet(1, true).unwrap();
    gs.do_bet(2, true).unwrap();
    gs.sb_posted = true;
    gs.bb_posted = true;
    gs.hands[0] = rs_poker::core::Hand::new_with_cards(vec![0u8.into(), 1u8.into()]);
    gs.hands[1] = rs_poker::core::Hand::new_with_cards(vec![2u8.into(), 3u8.into()]);
    gs
}

async fn decide(
    r: Arc<AgentReference>,
    gs: &GameState,
    seed: u64,
) -> (AgentAction, serde_json::Value) {
    let mut agent = NoRegretsAgent::new(r, seed);
    agent
        .historian()
        .unwrap()
        .record_action(
            7,
            gs,
            &Action::GameStart(GameStartPayload {
                ante: 0,
                small_blind: 1,
                big_blind: 2,
            }),
        )
        .await
        .unwrap();
    let action = agent.try_action(7, gs).unwrap();
    let stats = serde_json::to_value(&*agent.stats().lock().unwrap()).unwrap();
    (action, stats)
}

#[tokio::test]
async fn each_lookup_reason_is_reported_without_changing_the_native_action_or_hidden_card_independence()
 {
    let gs = preflop();
    for reason in [
        LookupStatus::Known,
        LookupStatus::MissingKey,
        LookupStatus::MenuMismatch,
        LookupStatus::UnusableStrategy,
    ] {
        let mut r = AgentReference::train(1, 42, 20).unwrap();
        Arc::make_mut(&mut r.policy.blueprint).strategies.clear();
        let h = Hand::new(&r.hand_config(), 0, fresh_deck());
        let actions = r.policy.abs.abstract_actions(&h);
        let hole = [card_to_noregrets(0), card_to_noregrets(1)];
        let bucket = preflop_bucket(hole);
        let probabilities = match reason {
            LookupStatus::Known => Some(vec![1.0; actions.len()]),
            LookupStatus::MissingKey => None,
            LookupStatus::MenuMismatch => Some(vec![1.0]),
            LookupStatus::UnusableStrategy => Some(vec![0.0; actions.len()]),
        };
        if let Some(p) = probabilities {
            Arc::make_mut(&mut r.policy.blueprint)
                .strategies
                .insert(make_key(bucket, &[]).into_vec(), p);
        }
        let mut deck = fresh_deck();
        deck.swap(0, hole[0] as usize);
        let second = deck.iter().position(|&c| c == hole[1]).unwrap();
        deck.swap(1, second);
        let h = Hand::new(&r.hand_config(), 0, deck);
        let r = Arc::new(r);
        for seed in 0..12 {
            let mut rng = SmallRng::seed_from_u64(seed);
            let chosen = r.policy.act_blueprint(&h, &[], &mut rng);
            let expected = match r.policy.abs.concrete(&h, chosen) {
                PlayerAction::Fold => AgentAction::Fold,
                PlayerAction::CheckCall => AgentAction::Call,
                PlayerAction::RaiseTo(t) => AgentAction::Bet(t as i64),
            };
            let (action, stats) = decide(r.clone(), &gs, seed).await;
            assert_eq!(action, expected, "{reason:?}, seed {seed}");
            let all = &stats["diagnostics"]["by_street"][0]["all"];
            assert_eq!(all["decisions"], 1);
            assert_eq!(all["unseen"], u64::from(reason != LookupStatus::Known));
            assert_eq!(
                all["missing_key"],
                u64::from(reason == LookupStatus::MissingKey)
            );
            assert_eq!(
                all["menu_mismatch"],
                u64::from(reason == LookupStatus::MenuMismatch)
            );
            assert_eq!(
                all["unusable_strategy"],
                u64::from(reason == LookupStatus::UnusableStrategy)
            );
            let mut changed = gs.clone();
            changed.hands[1] = rs_poker::core::Hand::new_with_cards(vec![30u8.into(), 31u8.into()]);
            let (other_action, other_stats) = decide(r.clone(), &changed, seed).await;
            assert_eq!(action, other_action);
            assert_eq!(stats, other_stats);
        }
    }
}

#[tokio::test]
async fn table_counters_merge_across_hands_and_keep_examples_bounded() {
    let root = Scratch::new();
    let mut model = AgentReference::train_for_players(1, 42, 20, 3).unwrap();
    Arc::make_mut(&mut model.policy.blueprint)
        .strategies
        .clear();
    model.save(&root.0).unwrap();
    let table = PreparedTable::new(
        vec![
            json!({"type":"noregrets","reference":root.0}),
            json!({"type":"noregrets","reference":root.0}),
            json!({"type":"random"}),
        ],
        Some(20),
        None,
    )
    .unwrap();
    let report = table.run(60, 123).await.unwrap();
    for seat in &report.seats {
        let Some(stats) = &seat.noregrets else {
            continue;
        };
        assert_eq!(stats.decisions, stats.unseen);
        let rows = &stats.diagnostics.by_street;
        assert_eq!(
            rows.iter().map(|r| r.all.decisions).sum::<u64>(),
            stats.decisions
        );
        assert_eq!(
            rows.iter()
                .map(|r| r.after_off_tree_bet.decisions)
                .sum::<u64>(),
            stats.decisions_after_off_tree_bet
        );
        for row in rows {
            assert_eq!(
                row.all.decisions,
                row.without_off_tree_bet.decisions + row.after_off_tree_bet.decisions
            );
            for counts in [&row.all, &row.without_off_tree_bet, &row.after_off_tree_bet] {
                assert_eq!(
                    counts.unseen,
                    counts.missing_key + counts.menu_mismatch + counts.unusable_strategy
                );
                assert!(counts.unseen_percent().is_none_or(|p| p == 100.0));
            }
        }
        assert!(!stats.diagnostics.examples.is_empty());
        assert!(stats.diagnostics.examples.len() <= MAX_EXAMPLES);
        let mut groups = std::collections::HashSet::new();
        for e in &stats.diagnostics.examples {
            assert!(groups.insert((e.street, format!("{:?}", e.reason), e.after_off_tree_bet)));
            assert_eq!(e.hole_cards.len(), 2);
            assert!([0, 3, 4, 5].contains(&e.board.len()));
        }
    }
    write_table_report(&root.0, &report).unwrap();
    assert_eq!(
        fs::read_to_string(root.0.join("noregrets-diagnostics.csv"))
            .unwrap()
            .lines()
            .count(),
        25
    );
    let examples: serde_json::Value =
        serde_json::from_slice(&fs::read(root.0.join("noregrets-examples.json")).unwrap()).unwrap();
    assert_eq!(examples.as_array().unwrap().len(), 2);
}

#[test]
fn table_cli_exports_diagnostics_for_an_existing_model() {
    let root = Scratch::new();
    let model = root.0.join("model");
    AgentReference::train(1, 42, 20)
        .unwrap()
        .save(&model)
        .unwrap();
    let out = root.0.join("table");
    let result = Command::new(env!("CARGO_BIN_EXE_lechiffre-noregrets"))
        .args(["table", "--players", "noregrets,calling", "--reference"])
        .arg(&model)
        .args(["--hands", "24", "--out"])
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let csv = fs::read_to_string(out.join("noregrets-diagnostics.csv")).unwrap();
    assert_eq!(csv.lines().count(), 13);
    assert!(csv.contains("without_off_tree_bet"));
    assert!(out.join("noregrets-examples.json").is_file());
    let report: serde_json::Value =
        serde_json::from_slice(&fs::read(out.join("table.json")).unwrap()).unwrap();
    assert_eq!(
        report["seats"][0]["noregrets"]["diagnostics"]["by_street"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
}
