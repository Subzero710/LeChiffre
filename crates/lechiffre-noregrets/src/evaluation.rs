use crate::{
    arena_config::load_profile_files,
    diagnostics::{self, DecisionCounts},
    rs_agent::{AgentMetadata, AgentStats},
    table_arena::PreparedTable,
};
use rand::{SeedableRng, rngs::SmallRng, seq::SliceRandom};
use rayon::prelude::*;
use serde::Serialize;
use std::{
    collections::HashSet,
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
    time::Instant,
};

#[derive(Debug, Serialize)]
pub struct EvaluationRequest {
    pub references: Vec<PathBuf>,
    pub agents: Vec<PathBuf>,
    pub seeds: Vec<u64>,
    pub hands: u64,
    pub permutations: Option<usize>,
    pub permutation_seed: u64,
    pub threads: usize,
    pub stack: Option<u32>,
    pub out: PathBuf,
}

#[derive(Debug, Serialize)]
pub struct ModelInfo {
    pub model: usize,
    pub reference: PathBuf,
    pub metadata: AgentMetadata,
}

#[derive(Debug, Serialize)]
pub struct EvaluationBlock {
    pub model: usize,
    pub seed: u64,
    pub permutation: usize,
    pub hero_seat: usize,
    pub hands: u64,
    pub total_bb: f64,
    pub bb_per_100: f64,
    pub seconds: f64,
    pub stats: AgentStats,
}

#[derive(Debug, Serialize)]
pub struct SeedScore {
    pub seed: u64,
    pub bb_per_100: f64,
    pub gain_vs_baseline: f64,
}

#[derive(Debug, Serialize)]
pub struct ModelScore {
    pub model: usize,
    pub hands: u64,
    pub bb_per_100: f64,
    pub min_seed_bb_per_100: f64,
    pub max_seed_bb_per_100: f64,
    pub gain_vs_baseline: f64,
    pub min_seed_gain: f64,
    pub max_seed_gain: f64,
    pub seed_scores: Vec<SeedScore>,
    pub stats: AgentStats,
}

#[derive(Debug, Serialize)]
pub struct EvaluationSummary {
    pub models: Vec<ModelInfo>,
    pub scores: Vec<ModelScore>,
    pub seat_orders: Vec<Vec<usize>>,
    pub same_training_budget: bool,
    pub cfr_internal_rng: bool,
}

fn orders(players: usize, hero: usize, count: usize, seed: u64) -> Result<Vec<Vec<usize>>, String> {
    let maximum: usize = (1..=players).product();
    if count < players || count % players != 0 || count > maximum {
        return Err(format!(
            "--permutations must be a multiple of {players}, between {players} and {maximum}"
        ));
    }
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut used = HashSet::new();
    let mut result = Vec::new();
    for i in 0..count {
        loop {
            let mut order: Vec<_> = (0..players).filter(|&p| p != hero).collect();
            if i > 0 {
                order.shuffle(&mut rng);
            }
            order.insert(i % players, hero);
            if used.insert(order.clone()) {
                result.push(order);
                break;
            }
        }
    }
    Ok(result)
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<(), String> {
    let file = fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut writer = std::io::BufWriter::new(file);
    serde_json::to_writer_pretty(&mut writer, value).map_err(|e| e.to_string())?;
    writer.flush().map_err(|e| e.to_string())
}

fn add_counts(to: &mut DecisionCounts, from: &DecisionCounts) {
    to.decisions += from.decisions;
    to.unseen += from.unseen;
    to.missing_key += from.missing_key;
    to.menu_mismatch += from.menu_mismatch;
    to.unusable_strategy += from.unusable_strategy;
}

fn add_stats(to: &mut AgentStats, from: &AgentStats) {
    to.decisions += from.decisions;
    to.unseen += from.unseen;
    to.decisions_after_off_tree_bet += from.decisions_after_off_tree_bet;
    to.errors.extend(from.errors.iter().cloned());
    for (a, b) in to
        .diagnostics
        .by_street
        .iter_mut()
        .zip(&from.diagnostics.by_street)
    {
        add_counts(&mut a.all, &b.all);
        add_counts(&mut a.without_off_tree_bet, &b.without_off_tree_bet);
        add_counts(&mut a.after_off_tree_bet, &b.after_off_tree_bet);
    }
    for e in &from.diagnostics.examples {
        if to.diagnostics.examples.len() < diagnostics::MAX_EXAMPLES
            && !to.diagnostics.examples.iter().any(|a| {
                a.street == e.street
                    && a.reason == e.reason
                    && a.after_off_tree_bet == e.after_off_tree_bet
            })
        {
            to.diagnostics.examples.push(e.clone());
        }
    }
}

fn summarize(blocks: &[EvaluationBlock], seeds: &[u64], models: usize) -> Vec<ModelScore> {
    let mut baseline = Vec::new();
    (1..=models)
        .map(|model| {
            let own: Vec<_> = blocks.iter().filter(|b| b.model == model).collect();
            let hands = own.iter().map(|b| b.hands).sum();
            let mut stats = AgentStats::default();
            for b in &own {
                add_stats(&mut stats, &b.stats);
            }
            let seed_scores: Vec<_> = seeds
                .iter()
                .enumerate()
                .map(|(i, &seed)| {
                    let rows: Vec<_> = own.iter().filter(|b| b.seed == seed).collect();
                    let total: f64 = rows.iter().map(|b| b.total_bb).sum();
                    let n: u64 = rows.iter().map(|b| b.hands).sum();
                    let bb_per_100 = total * 100.0 / n as f64;
                    if model == 1 {
                        baseline.push(bb_per_100);
                    }
                    SeedScore {
                        seed,
                        bb_per_100,
                        gain_vs_baseline: bb_per_100 - baseline[i],
                    }
                })
                .collect();
            let n = seed_scores.len() as f64;
            ModelScore {
                model,
                hands,
                bb_per_100: seed_scores.iter().map(|s| s.bb_per_100).sum::<f64>() / n,
                min_seed_bb_per_100: seed_scores
                    .iter()
                    .map(|s| s.bb_per_100)
                    .fold(f64::INFINITY, f64::min),
                max_seed_bb_per_100: seed_scores
                    .iter()
                    .map(|s| s.bb_per_100)
                    .fold(f64::NEG_INFINITY, f64::max),
                gain_vs_baseline: seed_scores.iter().map(|s| s.gain_vs_baseline).sum::<f64>() / n,
                min_seed_gain: seed_scores
                    .iter()
                    .map(|s| s.gain_vs_baseline)
                    .fold(f64::INFINITY, f64::min),
                max_seed_gain: seed_scores
                    .iter()
                    .map(|s| s.gain_vs_baseline)
                    .fold(f64::NEG_INFINITY, f64::max),
                seed_scores,
                stats,
            }
        })
        .collect()
}

pub fn evaluate(request: EvaluationRequest) -> Result<EvaluationSummary, String> {
    if request.out.exists() {
        return Err("output directory already exists".into());
    }
    let profiles = load_profile_files(&request.agents)?;
    let players = profiles.len();
    if !(2..=6).contains(&players)
        || request.references.is_empty()
        || request.seeds.is_empty()
        || request.threads == 0
    {
        return Err(
            "2..6 agents, at least one model and seed, and positive threads required".into(),
        );
    }
    let heroes: Vec<_> = profiles
        .iter()
        .enumerate()
        .filter(|(_, p)| p["type"] == "noregrets")
        .map(|(i, _)| i)
        .collect();
    if heroes.len() != 1 {
        return Err("provide exactly one NoRegrets profile in --agents".into());
    }
    let hero = heroes[0];
    if request.hands < 2 * players as u64 || request.hands % players as u64 != 0 {
        return Err(format!(
            "--hands must be a multiple of {players}, at least {}",
            2 * players
        ));
    }
    if request.seeds.iter().collect::<HashSet<_>>().len() != request.seeds.len() {
        return Err("evaluation seeds must be distinct".into());
    }
    let mut seen = HashSet::new();
    let models: Vec<_> = request
        .references
        .iter()
        .enumerate()
        .map(|(i, path)| {
            let canonical =
                fs::canonicalize(path).map_err(|e| format!("{}: {e}", path.display()))?;
            if !seen.insert(canonical) {
                return Err("model paths must be distinct".into());
            }
            let metadata: AgentMetadata = serde_json::from_slice(
                &fs::read(path.join("agent-reference.json")).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
            Ok(ModelInfo {
                model: i + 1,
                reference: path.clone(),
                metadata,
            })
        })
        .collect::<Result<_, String>>()?;
    let stack = request.stack.unwrap_or(models[0].metadata.stack);
    if models.iter().any(|m| {
        m.metadata.num_players != players
            || m.metadata.stack != stack
            || m.metadata.small_blind != 1
            || m.metadata.big_blind != 2
    }) {
        return Err("all models must match the player count, stack and blinds".into());
    }
    let maximum: usize = (1..=players).product();
    let count = request.permutations.unwrap_or((2 * players).min(maximum));
    let seat_orders = orders(players, hero, count, request.permutation_seed)?;
    let total_tables = request
        .seeds
        .len()
        .checked_mul(count)
        .and_then(|n| n.checked_mul(models.len()))
        .ok_or("evaluation size overflow")?;
    let total_hands = (total_tables as u64)
        .checked_mul(request.hands)
        .ok_or("evaluation hand count overflow")?;
    let jobs: Vec<_> = request
        .seeds
        .iter()
        .flat_map(|&seed| (0..count).map(move |order| (seed, order)))
        .collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(request.threads)
        .build()
        .map_err(|e| e.to_string())?;
    if let Some(parent) = request.out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    fs::create_dir(&request.out).map_err(|e| e.to_string())?;
    let cfr_internal_rng = profiles
        .iter()
        .any(|p| p["type"].as_str().is_some_and(|s| s.starts_with("cfr")));
    let same_training_budget = models
        .iter()
        .all(|m| m.metadata.iterations == models[0].metadata.iterations);
    let configuration = serde_json::json!({"request": request, "models": models, "input_profiles": profiles, "seat_orders": seat_orders, "profile_indices_are_zero_based": true,
        "same_training_budget": same_training_budget, "cfr_internal_rng": cfr_internal_rng, "completed": false});
    write_json(&request.out.join("configuration.json"), &configuration)?;
    eprintln!(
        "Evaluation : {} modele(s), {} graine(s), {count} ordres, {total_tables} tables, {total_hands} mains ; {} thread(s).",
        models.len(),
        request.seeds.len(),
        pool.current_num_threads()
    );
    let mut blocks = Vec::new();
    for model in &models {
        // Keep only one model loaded; all of its worker tables share the blueprint.
        let mut values = profiles.clone();
        values[hero]["reference"] = serde_json::json!(model.reference);
        let prepared = PreparedTable::new(values, Some(stack), None)?;
        if let crate::table_arena::Bot::NoRegrets(loaded) = &prepared.seats[hero].bot {
            if serde_json::to_value(&loaded.metadata).map_err(|e| e.to_string())?
                != serde_json::to_value(&model.metadata).map_err(|e| e.to_string())?
            {
                return Err(format!(
                    "model {} changed during evaluation; use a stable model directory",
                    model.model
                ));
            }
        }
        let completed = AtomicUsize::new(0);
        let stride = jobs.len().div_ceil(10);
        let rows = pool.install(|| {
            jobs.par_iter()
                .map(|&(seed, order)| -> Result<EvaluationBlock, String> {
                    let table = PreparedTable {
                        seats: seat_orders[order]
                            .iter()
                            .map(|&i| prepared.seats[i].clone())
                            .collect(),
                        stack,
                    };
                    let runtime = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .map_err(|e| e.to_string())?;
                    let start = Instant::now();
                    let report = runtime.block_on(table.run(request.hands, seed))?;
                    let seconds = start.elapsed().as_secs_f64();
                    let index = seat_orders[order].iter().position(|&i| i == hero).unwrap();
                    let seat = &report.seats[index];
                    let dir = request.out.join(format!(
                        "model-{:03}/seed-{seed}/permutation-{:03}",
                        model.model,
                        order + 1
                    ));
                    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
                    write_json(&dir.join("table.json"), &report)?;
                    diagnostics::write_table_report(&dir, &report)?;
                    let row = EvaluationBlock {
                        model: model.model,
                        seed,
                        permutation: order + 1,
                        hero_seat: index + 1,
                        hands: report.hands,
                        total_bb: seat.total_bb,
                        bb_per_100: seat.bb_per_100,
                        seconds,
                        stats: seat.noregrets.as_ref().unwrap().clone(),
                    };
                    let done = completed.fetch_add(1, Ordering::Relaxed) + 1;
                    if done % stride == 0 || done == jobs.len() {
                        eprintln!("Modele {} : {done}/{} tables", model.model, jobs.len());
                    }
                    Ok(row)
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        blocks.extend(rows);
    }
    let scores = summarize(&blocks, &request.seeds, models.len());
    let summary = EvaluationSummary {
        models,
        scores,
        seat_orders,
        same_training_budget,
        cfr_internal_rng,
    };
    write_json(&request.out.join("summary.json"), &summary)?;
    let mut csv = String::from(
        "model,seed,permutation,hero_seat,hands,total_bb,bb_per_100,decisions,unseen,seconds\n",
    );
    for b in &blocks {
        csv.push_str(&format!(
            "{},{},{},{},{},{:.6},{:.6},{},{},{:.6}\n",
            b.model,
            b.seed,
            b.permutation,
            b.hero_seat,
            b.hands,
            b.total_bb,
            b.bb_per_100,
            b.stats.decisions,
            b.stats.unseen,
            b.seconds
        ));
    }
    fs::write(request.out.join("results.csv"), csv).map_err(|e| e.to_string())?;
    let mut paired = String::from("model,seed,bb_per_100,baseline_bb_per_100,gain_vs_baseline\n");
    for score in &summary.scores {
        for (i, s) in score.seed_scores.iter().enumerate() {
            paired.push_str(&format!(
                "{},{},{:.6},{:.6},{:.6}\n",
                score.model,
                s.seed,
                s.bb_per_100,
                summary.scores[0].seed_scores[i].bb_per_100,
                s.gain_vs_baseline
            ));
        }
    }
    fs::write(request.out.join("paired.csv"), paired).map_err(|e| e.to_string())?;
    let mut diagnostic_csv = String::from(
        "model,street,context,decisions,unseen,unseen_percent,missing_key,menu_mismatch,unusable_strategy\n",
    );
    for score in &summary.scores {
        for row in &score.stats.diagnostics.by_street {
            for (context, c) in [
                ("all", &row.all),
                ("without_off_tree_bet", &row.without_off_tree_bet),
                ("after_off_tree_bet", &row.after_off_tree_bet),
            ] {
                let percent = c
                    .unseen_percent()
                    .map(|p| format!("{p:.3}"))
                    .unwrap_or_default();
                diagnostic_csv.push_str(&format!(
                    "{},{},{},{},{},{},{},{},{}\n",
                    score.model,
                    row.street,
                    context,
                    c.decisions,
                    c.unseen,
                    percent,
                    c.missing_key,
                    c.menu_mismatch,
                    c.unusable_strategy
                ));
            }
        }
    }
    fs::write(request.out.join("diagnostics-summary.csv"), diagnostic_csv)
        .map_err(|e| e.to_string())?;
    let mut ranking: Vec<_> = summary.scores.iter().collect();
    ranking.sort_by(|a, b| b.bb_per_100.total_cmp(&a.bb_per_100));
    let mut csv = String::from(
        "rank,model,reference,training_iterations,hands,mean_bb_per_100,min_seed_bb_per_100,max_seed_bb_per_100,mean_gain_vs_baseline,min_seed_gain,max_seed_gain,unseen_percent\n",
    );
    for (i, s) in ranking.iter().enumerate() {
        let m = &summary.models[s.model - 1];
        let unseen = if s.stats.decisions == 0 {
            0.0
        } else {
            100.0 * s.stats.unseen as f64 / s.stats.decisions as f64
        };
        csv.push_str(&format!(
            "{},{},\"{}\",{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.3}\n",
            i + 1,
            s.model,
            m.reference.display().to_string().replace('"', "\"\""),
            m.metadata.iterations,
            s.hands,
            s.bb_per_100,
            s.min_seed_bb_per_100,
            s.max_seed_bb_per_100,
            s.gain_vs_baseline,
            s.min_seed_gain,
            s.max_seed_gain,
            unseen
        ));
    }
    fs::write(request.out.join("ranking.csv"), csv).map_err(|e| e.to_string())?;
    let mut complete = configuration;
    complete["completed"] = true.into();
    write_json(&request.out.join("configuration.json"), &complete)?;
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::orders;
    use std::collections::HashSet;

    #[test]
    fn sampled_orders_are_unique_reproducible_and_balance_the_hero() {
        for n in 2..=6 {
            let count = (2 * n).min((1..=n).product());
            let rows = orders(n, n - 1, count, 42).unwrap();
            assert_eq!(rows, orders(n, n - 1, count, 42).unwrap());
            assert_eq!(rows.iter().collect::<HashSet<_>>().len(), count);
            for position in 0..n {
                assert_eq!(
                    rows.iter().filter(|r| r[position] == n - 1).count(),
                    count / n
                );
            }
            for row in rows {
                assert_eq!(row.into_iter().collect::<HashSet<_>>(), (0..n).collect());
            }
        }
        assert!(orders(6, 0, 7, 42).is_err());
        assert!(orders(3, 0, 9, 42).is_err());
    }
}
