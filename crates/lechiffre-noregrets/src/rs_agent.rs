//! NoRegrets as an ordinary rs_poker Agent. Only public actions are retained.
use crate::card_categories::{self, CategoryInfo};
use crate::diagnostics::{self, Diagnostics, LookupStatus, PublicActionExample, UnknownExample};
use crate::{bridge::card_to_noregrets, reference::UPSTREAM_COMMIT};
use async_trait::async_trait;
use noregrets::{
    abstraction::{Abstraction, MenuShape},
    bot::Policy,
    cfr::{Blueprint, TrainConfig, Trainer},
    engine::{HandConfig, PlayerAction},
    table::Table,
};
use rand::{SeedableRng, rngs::SmallRng};
use rs_poker::arena::{
    Agent, GameState, Historian, HistorianError,
    action::{Action, AgentAction, PlayedActionPayload},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};

pub const FORMAT: &str = "noregrets-rs-poker-v4";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AgentMetadata {
    pub format: String,
    #[serde(default)]
    pub engine: String,
    pub source: String,
    pub iterations: u64,
    pub seed: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_threads: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bucket_sampling: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card_categories: Option<CategoryInfo>,
    #[serde(default = "heads_up")]
    pub num_players: usize,
    pub stack: u32,
    pub small_blind: u32,
    pub big_blind: u32,
    pub blueprint_sha256: String,
}

fn heads_up() -> usize {
    2
}

pub struct AgentReference {
    pub policy: Policy,
    pub metadata: AgentMetadata,
}

impl AgentReference {
    pub fn hand_config(&self) -> HandConfig {
        HandConfig {
            num_players: self.metadata.num_players,
            stack: self.metadata.stack,
            sb: self.metadata.small_blind,
            bb: self.metadata.big_blind,
        }
    }
    pub fn train(iterations: u64, seed: u64, stack: u32) -> Result<Self, String> {
        Self::train_for_players(iterations, seed, stack, 2)
    }
    pub fn train_for_players(
        iterations: u64,
        seed: u64,
        stack: u32,
        num_players: usize,
    ) -> Result<Self, String> {
        Self::train_for_players_with_threads(iterations, seed, stack, num_players, 1)
    }
    pub fn train_for_players_with_threads(
        iterations: u64,
        seed: u64,
        stack: u32,
        num_players: usize,
        threads: usize,
    ) -> Result<Self, String> {
        if iterations == 0
            || threads == 0
            || stack <= 2
            || !(2..=6).contains(&num_players)
            || u64::from(stack) * num_players as u64 > u64::from(u32::MAX)
        {
            return Err(
                "positive iterations and threads, stack > 2, 2..6 players and total chips <= u32::MAX required"
                    .into(),
            );
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| e.to_string())?;
        let training_threads = pool.current_num_threads();
        pool.install(|| {
            let abs = Arc::new(
                Abstraction::new(crate::training::abstraction_config()).with_canonical_sampling(),
            );
            let cfg = TrainConfig {
                hand: HandConfig {
                    num_players,
                    stack,
                    sb: 1,
                    bb: 2,
                },
                seed,
                ..TrainConfig::default()
            };
            let trainer = Trainer::new(abs.clone(), cfg);
            trainer.run(iterations, &|done| {
                eprintln!("NoRegrets Agent : {done}/{iterations}")
            });
            let bp = trainer.into_blueprint();
            Ok(Self {
                policy: Policy::new(bp, abs),
                metadata: AgentMetadata {
                    format: FORMAT.into(),
                    engine: "rs_poker".into(),
                    source: UPSTREAM_COMMIT.into(),
                    iterations,
                    seed,
                    training_threads: Some(training_threads),
                    bucket_sampling: Some(crate::training::BUCKET_SAMPLING.into()),
                    card_categories: None,
                    num_players,
                    stack,
                    small_blind: 1,
                    big_blind: 2,
                    blueprint_sha256: String::new(),
                },
            })
        })
    }
    pub fn save(&self, path: &Path) -> Result<(), String> {
        save_model_with(path, &self.metadata, |w| {
            self.policy.blueprint.write_into(w)
        })
    }
    pub fn load(path: &Path) -> Result<Self, String> {
        let m: AgentMetadata =
            serde_json::from_slice(&fs::read(path.join("agent-reference.json")).map_err(|e| {
                format!(
                    "NoRegrets model required at {}: run train-agent first ({e})",
                    path.display()
                )
            })?)
            .map_err(|e| e.to_string())?;
        let legacy = m.format == "noregrets-rs-poker-v3" && m.bucket_sampling.is_none();
        if (m.format != FORMAT && !legacy)
            || m.engine != "rs_poker"
            || (m.format == FORMAT
                && m.bucket_sampling.as_deref() != Some(crate::training::BUCKET_SAMPLING))
        {
            return Err("ancien modele NoRegrets : reentrainer avec rs-poker (train-agent)".into());
        }
        if hash_file(&path.join("blueprint.bin"))? != m.blueprint_sha256 {
            return Err("blueprint SHA-256 mismatch".into());
        }
        let bp = Blueprint::load(path.join("blueprint.bin").to_str().ok_or("invalid path")?)
            .map_err(|e| e.to_string())?;
        if !(2..=6).contains(&m.num_players)
            || m.source != UPSTREAM_COMMIT
            || bp.num_players != m.num_players
            || m.stack <= 2
            || m.small_blind != 1
            || m.big_blind != 2
            || bp.iterations != m.iterations
            || m.iterations == 0
            || !matches!(bp.abs_cfg.menu, MenuShape::Pluribus)
            || bp
                .strategies
                .values()
                .any(|s| s.is_empty() || s.iter().any(|p| !p.is_finite() || *p < 0.0))
        {
            return Err("incompatible native NoRegrets reference".into());
        }
        if let Some(centroids) = &bp.centroids {
            card_categories::validate_centroids(&bp.abs_cfg, centroids)?;
        } else if m.card_categories.is_some() {
            return Err("reference metadata requires learned card categories".into());
        }
        let mut abs = Abstraction::with_centroids(bp.abs_cfg.clone(), bp.centroids.clone());
        match m.bucket_sampling.as_deref() {
            Some(crate::training::BUCKET_SAMPLING) => abs = abs.with_canonical_sampling(),
            None => {}
            Some(_) => return Err("unsupported card bucket sampling".into()),
        }
        let abs = Arc::new(abs);
        Ok(Self {
            policy: Policy::new(bp, abs),
            metadata: m,
        })
    }
}

pub(crate) fn save_model_with(
    path: &Path,
    metadata: &AgentMetadata,
    write: impl FnOnce(&mut dyn std::io::Write) -> std::io::Result<()>,
) -> Result<(), String> {
    fs::create_dir_all(path).map_err(|e| e.to_string())?;
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| e.to_string())?
        .as_nanos();
    let staging = path.join(format!(".replace-{}-{nonce}", std::process::id()));
    fs::create_dir(&staging).map_err(|e| e.to_string())?;
    let names = ["blueprint.bin", "agent-reference.json"];
    let backups: Vec<PathBuf> = names
        .iter()
        .map(|name| staging.join(format!("{name}.previous")))
        .collect();
    let mut old = [false; 2];
    let mut published = [false; 2];
    let result = (|| -> Result<(), String> {
        let mut metadata = metadata.clone();
        metadata.blueprint_sha256 = write_hashed(&staging.join(names[0]), write)?;
        fs::write(
            staging.join(names[1]),
            serde_json::to_vec_pretty(&metadata).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        for name in names {
            fs::OpenOptions::new()
                .write(true)
                .open(staging.join(name))
                .and_then(|f| f.sync_all())
                .map_err(|e| e.to_string())?;
        }
        for i in 0..2 {
            if path.join(names[i]).exists() {
                if !path.join(names[i]).is_file() {
                    return Err(format!("{} is not a regular model file", names[i]));
                }
                fs::rename(path.join(names[i]), &backups[i]).map_err(|e| e.to_string())?;
                old[i] = true;
            }
        }
        for i in 0..2 {
            fs::rename(staging.join(names[i]), path.join(names[i])).map_err(|e| e.to_string())?;
            published[i] = true;
        }
        Ok(())
    })();
    if let Err(e) = result {
        let mut errors = Vec::new();
        for i in 0..2 {
            if published[i] {
                if let Err(e) = fs::remove_file(path.join(names[i])) {
                    errors.push(e.to_string());
                }
            }
            if old[i] {
                if let Err(e) = fs::rename(&backups[i], path.join(names[i])) {
                    errors.push(e.to_string());
                }
            }
        }
        if errors.is_empty() {
            let _ = fs::remove_dir_all(&staging);
        }
        return Err(format!(
            "model replacement failed: {e}; rollback errors: {errors:?}; staging: {}",
            staging.display()
        ));
    }
    fs::remove_dir_all(staging).map_err(|e| e.to_string())
}

pub(crate) fn hash_file(path: &Path) -> Result<String, String> {
    use std::io::Read;
    let mut f = fs::File::open(path).map_err(|e| e.to_string())?;
    let mut hash = Sha256::new();
    let mut buf = [0; 65536];
    loop {
        let n = f.read(&mut buf).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(format!("{:x}", hash.finalize()))
}

pub(crate) fn write_hashed(
    path: &Path,
    write: impl FnOnce(&mut dyn std::io::Write) -> std::io::Result<()>,
) -> Result<String, String> {
    use std::io::{BufWriter, Write};
    struct HashedFile {
        file: fs::File,
        hash: Sha256,
    }
    impl Write for HashedFile {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let n = self.file.write(buf)?;
            self.hash.update(&buf[..n]);
            Ok(n)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.file.flush()
        }
    }
    let mut hashed = HashedFile {
        file: fs::File::create(path).map_err(|e| e.to_string())?,
        hash: Sha256::new(),
    };
    {
        let mut writer = BufWriter::with_capacity(1024 * 1024, &mut hashed);
        write(&mut writer).map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;
    }
    hashed.file.sync_all().map_err(|e| e.to_string())?;
    Ok(format!("{:x}", hashed.hash.finalize()))
}

#[derive(Default, Clone)]
struct PublicLog {
    id: Option<u128>,
    actions: Vec<PlayedActionPayload>,
}
struct PublicHistorian(Arc<Mutex<PublicLog>>);
#[async_trait]
impl Historian for PublicHistorian {
    async fn record_action(
        &mut self,
        id: u128,
        _: &GameState,
        action: &Action,
    ) -> Result<(), HistorianError> {
        let mut log = self
            .0
            .lock()
            .map_err(|_| HistorianError::UnableToRecordAction)?;
        if matches!(action, Action::GameStart(_)) || log.id != Some(id) {
            log.id = Some(id);
            log.actions.clear();
        }
        match action {
            Action::PlayedAction(p) => log.actions.push(p.clone()),
            Action::FailedAction(p) => log.actions.push(p.result.clone()),
            _ => {}
        }
        Ok(())
    }
}

#[derive(Default, Debug, Clone, Serialize)]
pub struct AgentStats {
    pub decisions: u64,
    pub unseen: u64,
    pub decisions_after_off_tree_bet: u64,
    pub errors: Vec<String>,
    pub diagnostics: Diagnostics,
}

pub struct NoRegretsAgent {
    reference: Arc<AgentReference>,
    name: String,
    rng: SmallRng,
    log: Arc<Mutex<PublicLog>>,
    stats: Arc<Mutex<AgentStats>>,
    last_id: Option<u128>,
    choices: HashMap<usize, noregrets::abstraction::AbsAction>,
}

impl NoRegretsAgent {
    pub fn new(reference: Arc<AgentReference>, seed: u64) -> Self {
        Self::with_stats(reference, seed, AgentStats::default())
    }
    pub(crate) fn with_stats(reference: Arc<AgentReference>, seed: u64, stats: AgentStats) -> Self {
        Self {
            reference,
            name: "NoRegrets".into(),
            rng: SmallRng::seed_from_u64(seed),
            log: Arc::new(Mutex::new(PublicLog::default())),
            stats: Arc::new(Mutex::new(stats)),
            last_id: None,
            choices: HashMap::new(),
        }
    }
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }
    pub fn stats(&self) -> Arc<Mutex<AgentStats>> {
        self.stats.clone()
    }
    /// Fallible API for callers that want to handle setup/replay errors.
    /// Agent::act stops explicitly instead of silently playing a passive bot.
    pub fn try_action(&mut self, id: u128, gs: &GameState) -> Result<AgentAction, String> {
        let m = &self.reference.metadata;
        if gs.num_players != m.num_players
            || gs.starting_stacks.iter().any(|&s| s != m.stack as i64)
            || gs.big_blind != m.big_blind as i64
            || gs.small_blind != m.small_blind as i64
            || gs.ante != 0
            || gs.max_raises_per_round.is_some()
            || gs.rake.rate.numerator() != 0
        {
            return Err("NoRegrets reference needs matching player count, stacks/blinds, no rake and unlimited raises".into());
        }
        let log = self
            .log
            .lock()
            .map_err(|_| "public history lock poisoned")?
            .clone();
        if log.id != Some(id) {
            return Err("missing public history: use HoldemSimulationBuilder (registers Agent::historian automatically)".into());
        }
        if self.last_id != Some(id) {
            self.last_id = Some(id);
            self.choices.clear();
        }
        let action_count = log.actions.len();
        let hero = gs.to_act_idx();
        let seat = |p: usize| (p + gs.num_players - gs.dealer_idx) % gs.num_players;
        let mut deck = [u8::MAX; 52];
        let mut used = [false; 52];
        let hole: Vec<u8> = gs.hands[hero]
            .iter()
            .filter(|c| !gs.board.contains(c))
            .map(|c| card_to_noregrets(u8::from(c)))
            .collect();
        if hole.len() != 2 {
            return Err("expected exactly two private cards".into());
        }
        for (i, c) in hole.into_iter().enumerate() {
            deck[2 * seat(hero) + i] = c;
            used[c as usize] = true;
        }
        for (i, c) in gs.board.iter().enumerate() {
            let c = card_to_noregrets(u8::from(*c));
            deck[2 * gs.num_players + i] = c;
            used[c as usize] = true;
        }
        // Unknown opponent cards and future board are dummy unseen cards.
        // They affect no blueprint query, which only reads hero + public board.
        let mut rest = (0..52u8).filter(|c| !used[*c as usize]);
        for c in &mut deck {
            if *c == u8::MAX {
                *c = rest.next().ok_or("deck reconstruction failed")?;
            }
        }
        let abs = &self.reference.policy.abs;
        let mut table = Table::new(&self.reference.hand_config(), 0, deck);
        let mut off_tree = false;
        for (index, event) in log.actions.iter().enumerate() {
            if table.real.is_terminal() || table.real.to_act() != seat(event.idx) {
                return Err("public action replay diverged".into());
            }
            let action = if event.action == AgentAction::Fold {
                PlayerAction::Fold
            } else if event.final_bet > event.starting_bet {
                PlayerAction::RaiseTo(
                    u32::try_from(event.final_player_bet).map_err(|_| "bet out of range")?,
                )
            } else {
                PlayerAction::CheckCall
            };
            if let PlayerAction::RaiseTo(t) = action {
                let mapped = table.map_concrete(action, abs);
                if table.shadow.raise_bounds().is_some() {
                    off_tree |= abs.concrete(&table.shadow, mapped) != PlayerAction::RaiseTo(t);
                }
            }
            if let Some(&chosen) = self.choices.get(&index).filter(|_| event.idx == hero) {
                let actual = table.apply_abs(chosen, abs);
                if actual != action {
                    return Err("own action replay mismatch".into());
                }
            } else {
                table.apply_concrete(action, abs);
            }
        }
        if table.real.is_terminal()
            || table.real.to_act() != seat(hero)
            || table.real.pot() as i64 != gs.total_pot
            || table.real.current_bet() as i64 != gs.current_round_bet()
            || table.real.board()
                != gs
                    .board
                    .iter()
                    .map(|c| card_to_noregrets(u8::from(*c)))
                    .collect::<Vec<_>>()
        {
            return Err("rs_poker and NoRegrets public states diverged".into());
        }
        for p in 0..gs.num_players {
            if table.real.stack(seat(p)) as i64 != gs.stacks[p]
                || table.real.hand_commit(seat(p)) as i64 != gs.player_bet[p]
            {
                return Err("money replay diverged".into());
            }
        }
        let (actions, probs) =
            self.reference
                .policy
                .blueprint_dist(&table.shadow, &table.hist, &mut self.rng);
        let bucket = abs.bucket(
            table.shadow.hole(table.shadow.to_act()),
            table.shadow.board(),
            &mut self.rng,
        );
        let stored = self.reference.policy.blueprint.get(bucket, &table.hist);
        let lookup = diagnostics::classify(stored, actions.len());
        let chosen = actions[noregrets::cfr::sample_index(&probs, &mut self.rng)];
        let raising = matches!(
            chosen,
            noregrets::abstraction::AbsAction::Bet(_)
                | noregrets::abstraction::AbsAction::AllIn
                | noregrets::abstraction::AbsAction::MinRaise
        );
        let concrete = if raising && table.real.raise_bounds().is_none() {
            PlayerAction::CheckCall
        } else {
            abs.concrete(&table.real, chosen)
        };
        let result = match concrete {
            PlayerAction::Fold => AgentAction::Fold,
            PlayerAction::CheckCall => AgentAction::Call,
            PlayerAction::RaiseTo(t) => AgentAction::Bet(t as i64),
        };
        if let AgentAction::Bet(t) = result {
            gs.validate_bet_amount(t)
                .map_err(|e| format!("invalid NoRegrets bet: {e:?}"))?;
        }
        self.choices.insert(action_count, chosen);
        let mut stats = self.stats.lock().map_err(|_| "statistics lock poisoned")?;
        stats.decisions += 1;
        stats.unseen += u64::from(lookup != LookupStatus::Known);
        stats.decisions_after_off_tree_bet += u64::from(off_tree);
        let street = table.real.street() as usize;
        stats
            .diagnostics
            .record(street, off_tree, lookup, || UnknownExample {
                hand_id: format!("{id:032x}"),
                street: ["preflop", "flop", "turn", "river"][street],
                reason: lookup,
                after_off_tree_bet: off_tree,
                hero_seat: hero + 1,
                hole_cards: gs.hands[hero]
                    .iter()
                    .filter(|c| !gs.board.contains(c))
                    .map(|c| c.to_string())
                    .collect(),
                board: gs.board.iter().map(|c| c.to_string()).collect(),
                bucket,
                history_tokens: table.hist.clone(),
                public_actions: log
                    .actions
                    .iter()
                    .map(|event| PublicActionExample {
                        seat: event.idx + 1,
                        action: format!("{:?}", event.action),
                        final_player_bet: event.final_player_bet,
                    })
                    .collect(),
                legal_actions: actions.iter().map(|action| format!("{action:?}")).collect(),
                stored_action_count: stored.map(Vec::len),
                stored_probability_sum: stored.map(|s| s.iter().map(|&p| p as f64).sum()),
                real_to_call: table.real.to_call(),
                shadow_to_call: table.shadow.to_call(),
                chosen_action: format!("{result:?}"),
            });
        Ok(result)
    }
}

#[async_trait]
impl Agent for NoRegretsAgent {
    async fn act(&mut self, id: u128, gs: &GameState) -> AgentAction {
        match self.try_action(id, gs) {
            Ok(a) => a,
            Err(e) => {
                self.stats
                    .lock()
                    .expect("stats poisoned")
                    .errors
                    .push(e.clone());
                panic!("NoRegrets Agent: {e}")
            }
        }
    }
    fn name(&self) -> &str {
        &self.name
    }
    fn historian(&self) -> Option<Box<dyn Historian>> {
        Some(Box::new(PublicHistorian(self.log.clone())))
    }
}
