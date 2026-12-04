use serde::Serialize;
use std::{fs, path::Path};

const STREETS: [&str; 4] = ["preflop", "flop", "turn", "river"];
pub const MAX_EXAMPLES: usize = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LookupStatus {
    Known,
    MissingKey,
    MenuMismatch,
    UnusableStrategy,
}

pub(crate) fn classify(strategy: Option<&Vec<f32>>, actions: usize) -> LookupStatus {
    match strategy {
        None => LookupStatus::MissingKey,
        Some(s) if s.len() != actions => LookupStatus::MenuMismatch,
        Some(s) if s.iter().map(|&p| p as f64).sum::<f64>() > 0.0 => LookupStatus::Known,
        Some(_) => LookupStatus::UnusableStrategy,
    }
}

#[derive(Default, Debug, Clone, Serialize)]
pub struct DecisionCounts {
    pub decisions: u64,
    pub unseen: u64,
    pub missing_key: u64,
    pub menu_mismatch: u64,
    pub unusable_strategy: u64,
}

impl DecisionCounts {
    fn record(&mut self, status: LookupStatus) -> u64 {
        self.decisions += 1;
        let count = match status {
            LookupStatus::Known => return 0,
            LookupStatus::MissingKey => &mut self.missing_key,
            LookupStatus::MenuMismatch => &mut self.menu_mismatch,
            LookupStatus::UnusableStrategy => &mut self.unusable_strategy,
        };
        *count += 1;
        self.unseen += 1;
        *count
    }

    pub fn unseen_percent(&self) -> Option<f64> {
        (self.decisions > 0).then(|| self.unseen as f64 * 100.0 / self.decisions as f64)
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct StreetDiagnostics {
    pub street: &'static str,
    pub all: DecisionCounts,
    pub without_off_tree_bet: DecisionCounts,
    pub after_off_tree_bet: DecisionCounts,
}

#[derive(Debug, Clone, Serialize)]
pub struct PublicActionExample {
    pub seat: usize,
    pub action: String,
    pub final_player_bet: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct UnknownExample {
    pub hand_id: String,
    pub street: &'static str,
    pub reason: LookupStatus,
    pub after_off_tree_bet: bool,
    pub hero_seat: usize,
    pub hole_cards: Vec<String>,
    pub board: Vec<String>,
    pub bucket: u16,
    pub history_tokens: Vec<u8>,
    pub public_actions: Vec<PublicActionExample>,
    pub legal_actions: Vec<String>,
    pub stored_action_count: Option<usize>,
    pub stored_probability_sum: Option<f64>,
    pub real_to_call: u32,
    pub shadow_to_call: u32,
    pub chosen_action: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Diagnostics {
    pub by_street: [StreetDiagnostics; 4],
    pub examples: Vec<UnknownExample>,
}

impl Default for Diagnostics {
    fn default() -> Self {
        Self {
            by_street: std::array::from_fn(|i| StreetDiagnostics {
                street: STREETS[i],
                all: DecisionCounts::default(),
                without_off_tree_bet: DecisionCounts::default(),
                after_off_tree_bet: DecisionCounts::default(),
            }),
            examples: Vec::new(),
        }
    }
}

impl Diagnostics {
    pub(crate) fn record(
        &mut self,
        street: usize,
        off_tree: bool,
        status: LookupStatus,
        example: impl FnOnce() -> UnknownExample,
    ) {
        let row = &mut self.by_street[street];
        row.all.record(status);
        let counts = if off_tree {
            &mut row.after_off_tree_bet
        } else {
            &mut row.without_off_tree_bet
        };
        // One example per street, reason and off-tree context; never a per-decision log.
        if counts.record(status) == 1 && self.examples.len() < MAX_EXAMPLES {
            self.examples.push(example());
        }
    }
}

pub fn write_table_report(
    out: &Path,
    report: &crate::table_arena::TableReport,
) -> Result<(), String> {
    if report.seats.iter().all(|s| s.noregrets.is_none()) {
        return Ok(());
    }
    let mut csv = String::from(
        "seat,agent,hands,seed,street,context,decisions,unseen,unseen_percent,missing_key,menu_mismatch,unusable_strategy\n",
    );
    let mut examples = Vec::new();
    for seat in &report.seats {
        let Some(stats) = &seat.noregrets else {
            continue;
        };
        for row in &stats.diagnostics.by_street {
            for (context, counts) in [
                ("all", &row.all),
                ("without_off_tree_bet", &row.without_off_tree_bet),
                ("after_off_tree_bet", &row.after_off_tree_bet),
            ] {
                let percent = counts
                    .unseen_percent()
                    .map(|p| format!("{p:.3}"))
                    .unwrap_or_default();
                csv.push_str(&format!(
                    "{},\"{}\",{},{},{},{},{},{},{},{},{},{}\n",
                    seat.seat,
                    seat.agent.replace('"', "\"\""),
                    report.hands,
                    report.seed,
                    row.street,
                    context,
                    counts.decisions,
                    counts.unseen,
                    percent,
                    counts.missing_key,
                    counts.menu_mismatch,
                    counts.unusable_strategy
                ));
            }
        }
        examples.push(serde_json::json!({"seat": seat.seat, "agent": seat.agent, "examples": stats.diagnostics.examples}));
    }
    fs::write(out.join("noregrets-diagnostics.csv"), csv).map_err(|e| e.to_string())?;
    fs::write(
        out.join("noregrets-examples.json"),
        serde_json::to_vec_pretty(&examples).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())
}
