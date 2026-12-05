use clap::{Parser, Subcommand, ValueEnum};
use lechiffre_noregrets::{
    rs_agent::AgentReference,
    rs_arena,
    table_arena::PreparedTable,
    training::{self, TrainRequest},
};
use std::{
    fs,
    num::{NonZeroU64, NonZeroUsize},
    path::PathBuf,
};

#[derive(Clone, Copy, ValueEnum)]
enum CardStreets {
    Flop,
    Turn,
    Both,
}

fn thread_count(threads: Option<NonZeroUsize>) -> usize {
    threads
        .map(NonZeroUsize::get)
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, NonZeroUsize::get))
}

#[derive(Parser)]
#[command(about = "NoRegrets : Agent rs_poker, matchs contre agents existants")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Entrainer un NoRegrets compatible Agent rs_poker, 2 a 6 joueurs.
    TrainAgent {
        /// Total vise, parcours du checkpoint compris.
        #[arg(long, default_value_t = 10000)]
        iterations: u64,
        /// Graine : 42 par defaut, ou celle du checkpoint.
        #[arg(long)]
        seed: Option<u64>,
        /// Jetons : 20 par defaut, ou ceux du checkpoint.
        #[arg(long)]
        stack: Option<u32>,
        /// Joueurs : 6 par defaut, ou ceux du checkpoint.
        #[arg(long)]
        players: Option<usize>,
        /// Threads d'entrainement ; par defaut, parallelisme disponible.
        #[arg(long)]
        threads: Option<NonZeroUsize>,
        /// Reprendre les regrets et sommes de strategies sauvegardes.
        #[arg(long)]
        resume: Option<PathBuf>,
        #[arg(long)]
        checkpoint_dir: Option<PathBuf>,
        /// Parcours entre checkpoints ; 100000 avec --checkpoint-dir/--resume.
        #[arg(long)]
        checkpoint_every: Option<NonZeroU64>,
        #[arg(long)]
        bucket_table: Option<PathBuf>,
        /// Categories apprises par learn-cards ; heritees lors d'une reprise.
        #[arg(long)]
        card_categories: Option<PathBuf>,
        #[arg(long, default_value = "runs/noregrets")]
        out: PathBuf,
    },
    /// Precalcul reutilisable des categories de cartes flop/turn.
    PrecomputeCards {
        #[arg(long, value_enum, default_value = "both")]
        streets: CardStreets,
        #[arg(long)]
        threads: Option<NonZeroUsize>,
        #[arg(long)]
        card_categories: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Apprendre 12 categories flop/turn a partir du potentiel des mains.
    LearnCards {
        /// Situations echantillonnees par tour de mise.
        #[arg(long, default_value_t = 20000)]
        samples: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        threads: Option<NonZeroUsize>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Evaluer des blueprints existants sur les memes graines et ordres de sieges.
    Evaluate {
        #[arg(long, required = true, num_args = 1..)]
        references: Vec<PathBuf>,
        #[arg(long, required = true, num_args = 2..)]
        agents: Vec<PathBuf>,
        #[arg(long, num_args = 1.., value_delimiter = ',', default_value = "123,125,127,129")]
        seeds: Vec<u64>,
        /// Mains par graine et ordre de sieges, pour chaque modele.
        #[arg(long, default_value_t = 600)]
        hands: u64,
        #[arg(long)]
        permutations: Option<NonZeroUsize>,
        #[arg(long, default_value_t = 42)]
        permutation_seed: u64,
        /// Tables independantes executees en parallele.
        #[arg(long)]
        threads: Option<NonZeroUsize>,
        #[arg(long)]
        stack: Option<u32>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Choisir chaque siege d'une table de 2 a 6 joueurs.
    Table {
        #[arg(long, required_unless_present_any = ["table_config", "agents"], conflicts_with_all = ["table_config", "agents"])]
        players: Option<String>,
        #[arg(long, conflicts_with_all = ["players", "agents"])]
        table_config: Option<PathBuf>,
        #[arg(long, num_args=2.., value_delimiter=',', conflicts_with_all=["players", "table_config"])]
        agents: Vec<PathBuf>,
        #[arg(long)]
        reference: Option<PathBuf>,
        #[arg(long)]
        stack: Option<u32>,
        #[arg(long, default_value_t = 6000)]
        hands: u64,
        #[arg(long, default_value_t = 123)]
        seed: u64,
        #[arg(long)]
        out: PathBuf,
    },
    /// NoRegrets contre les agents deja implementes dans rs_poker.
    MatchAgents {
        #[arg(long)]
        reference: PathBuf,
        #[arg(long, default_value = "random")]
        opponent: String,
        #[arg(long)]
        opponent_config: Option<PathBuf>,
        #[arg(long, default_value_t = 1000)]
        hands: u64,
        #[arg(long, default_value_t = 123)]
        seed: u64,
        #[arg(long)]
        out: PathBuf,
    },
    /// Verifier la provenance et les regles d'une reference sauvegardee.
    Inspect {
        #[arg(long)]
        reference: PathBuf,
    },
}

async fn run() -> Result<(), String> {
    match Cli::parse().command {
        Command::TrainAgent {
            iterations,
            seed,
            stack,
            players,
            threads,
            resume,
            checkpoint_dir,
            checkpoint_every,
            bucket_table,
            card_categories,
            out,
        } => {
            let r = training::train_to_directory(TrainRequest {
                iterations,
                seed,
                stack,
                players,
                threads: thread_count(threads),
                resume,
                checkpoint_dir,
                checkpoint_every: checkpoint_every.map(NonZeroU64::get),
                bucket_table,
                card_categories,
                out: out.clone(),
            })?;
            println!(
                "NoRegrets Agent sauvegarde : {} ; {} joueurs, {} BB, relances libres",
                out.display(),
                r.num_players,
                r.stack as f64 / 2.0
            );
        }
        Command::PrecomputeCards {
            streets,
            threads,
            card_categories,
            out,
        } => {
            let streets: &[usize] = match streets {
                CardStreets::Flop => &[3],
                CardStreets::Turn => &[4],
                CardStreets::Both => &[3, 4],
            };
            let count = training::precompute_cards_with_categories(
                &out,
                streets,
                thread_count(threads),
                card_categories.as_deref(),
            )?;
            println!("Categories sauvegardees : {count} dans {}", out.display());
        }
        Command::LearnCards {
            samples,
            seed,
            threads,
            out,
        } => {
            lechiffre_noregrets::card_categories::learn(
                &out,
                samples,
                seed,
                thread_count(threads),
            )?;
            println!("Categories apprises sauvegardees dans {}", out.display());
        }
        Command::Evaluate {
            references,
            agents,
            seeds,
            hands,
            permutations,
            permutation_seed,
            threads,
            stack,
            out,
        } => {
            let summary = lechiffre_noregrets::evaluation::evaluate(
                lechiffre_noregrets::evaluation::EvaluationRequest {
                    references,
                    agents,
                    seeds,
                    hands,
                    permutations: permutations.map(NonZeroUsize::get),
                    permutation_seed,
                    threads: thread_count(threads),
                    stack,
                    out: out.clone(),
                },
            )?;
            for score in &summary.scores {
                println!(
                    "Modele {} | {} | {:+.3} bb/100 | graines [{:+.3}, {:+.3}] | gain moyen vs modele 1 {:+.3} bb/100",
                    score.model,
                    summary.models[score.model - 1].reference.display(),
                    score.bb_per_100,
                    score.min_seed_bb_per_100,
                    score.max_seed_bb_per_100,
                    score.gain_vs_baseline
                );
            }
            if !summary.same_training_budget {
                println!("Budgets d'entrainement differents : details dans configuration.json.");
            }
            if summary.cfr_internal_rng {
                println!(
                    "Les agents CFR utilisent aussi leur RNG interne : une graine ne garantit pas une repetition identique."
                );
            }
            println!("Resultats : {}", out.display());
        }
        Command::Table {
            players,
            table_config,
            agents,
            reference,
            stack,
            hands,
            seed,
            out,
        } => {
            if out.exists() {
                return Err("output directory already exists".into());
            }
            let (values, stack) = if !agents.is_empty() {
                (
                    lechiffre_noregrets::arena_config::load_profile_files(&agents)?,
                    stack,
                )
            } else if let Some(path) = table_config {
                #[derive(serde::Deserialize)]
                struct Config {
                    players: Vec<serde_json::Value>,
                    stack: Option<u32>,
                }
                let c: Config = serde_json::from_slice(&fs::read(path).map_err(|e| e.to_string())?)
                    .map_err(|e| e.to_string())?;
                (c.players, stack.or(c.stack))
            } else {
                let names = players.ok_or("provide --players or --table-config")?;
                (
                    names
                        .split(',')
                        .map(|n| serde_json::json!({"type":n.trim()}))
                        .collect(),
                    stack,
                )
            };
            let table = PreparedTable::new(values, stack, reference.as_deref())?;
            let r = table.run(hands, seed).await?;
            println!(
                "Table {} joueurs, {} BB, {} mains ; bouton tournant ; blueprint NoRegrets sans recherche en ligne.",
                r.players,
                r.stack as f64 / 2.0,
                r.hands
            );
            for s in &r.seats {
                println!(
                    "Siege {} | {} | {:+.3} bb/100 | IC95 [{:+.3}, {:+.3}] | total {:+.2} BB",
                    s.seat, s.agent, s.bb_per_100, s.ci95[0], s.ci95[1], s.total_bb
                );
                if let Some(a) = &s.noregrets {
                    println!(
                        "  NoRegrets : inconnus {}/{} ; decisions apres mise hors menu {}",
                        a.unseen, a.decisions, a.decisions_after_off_tree_bet
                    );
                    for row in &a.diagnostics.by_street {
                        let percent = row
                            .all
                            .unseen_percent()
                            .map(|p| format!("{p:.1}%"))
                            .unwrap_or_else(|| "n/a".into());
                        println!(
                            "    {} : inconnus {}/{} ({percent}) ; absents {} ; menus {} ; strategies inutilisables {}",
                            row.street,
                            row.all.unseen,
                            row.all.decisions,
                            row.all.missing_key,
                            row.all.menu_mismatch,
                            row.all.unusable_strategy
                        );
                    }
                }
            }
            if let Some(p) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(p).map_err(|e| e.to_string())?;
            }
            fs::create_dir(&out).map_err(|e| e.to_string())?;
            let mut csv = String::from("seat,agent,hands,total_bb,bb_per_100,ci95_low,ci95_high\n");
            for s in &r.seats {
                csv.push_str(&format!(
                    "{},\"{}\",{},{:.6},{:.6},{:.6},{:.6}\n",
                    s.seat,
                    s.agent.replace('"', "\"\""),
                    r.hands,
                    s.total_bb,
                    s.bb_per_100,
                    s.ci95[0],
                    s.ci95[1]
                ));
            }
            fs::write(out.join("table.csv"), csv).map_err(|e| e.to_string())?;
            lechiffre_noregrets::diagnostics::write_table_report(&out, &r)?;
            fs::write(
                out.join("table.json"),
                serde_json::to_vec_pretty(&r).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
        }
        Command::MatchAgents {
            reference,
            opponent,
            opponent_config,
            hands,
            seed,
            out,
        } => {
            if out.exists() {
                return Err("output directory already exists".into());
            }
            let r = std::sync::Arc::new(AgentReference::load(&reference)?);
            let opponents = if let Some(path) = opponent_config {
                let b = rs_poker::arena::agent::ConfigAgentBuilder::from_file(&path)
                    .map_err(|e| e.to_string())?;
                let mut cfg = b.config().clone();
                rs_arena::configure_cfr(&mut cfg)?;
                vec![(path.display().to_string(), cfg)]
            } else {
                let names = if opponent == "all" {
                    vec![
                        "random",
                        "calling",
                        "all_in",
                        "folding",
                        "equity",
                        "cfr_basic",
                        "cfr_simple",
                    ]
                } else {
                    vec![opponent.as_str()]
                };
                names
                    .into_iter()
                    .map(|n| Ok((n.to_string(), rs_arena::opponent_config(n)?)))
                    .collect::<Result<Vec<_>, String>>()?
            };
            println!(
                "NoRegrets contre les vrais agents rs_poker ; HU {} BB, relances libres, blueprint seul.",
                r.metadata.stack as f64 / 2.0
            );
            let mut reports = Vec::new();
            for (name, cfg) in opponents {
                let report = rs_arena::duel(r.clone(), &name, cfg, hands, seed).await?;
                println!(
                    "{name}: NoRegrets {:+.3} bb/100 ; IC95 [{:+.3}, {:+.3}] ; inconnus {}/{} ; decisions apres mise hors menu {}",
                    report.bb_per_100,
                    report.ci95[0],
                    report.ci95[1],
                    report.noregrets.unseen,
                    report.noregrets.decisions,
                    report.noregrets.decisions_after_off_tree_bet
                );
                reports.push(report);
            }
            if let Some(p) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(p).map_err(|e| e.to_string())?;
            }
            fs::create_dir(&out).map_err(|e| e.to_string())?;
            let mut csv = String::from(
                "opponent,hands,seed,total_bb,bb_per_100,ci95_low,ci95_high,decisions,unseen,decisions_after_off_tree_bet\n",
            );
            for x in &reports {
                csv.push_str(&format!(
                    "\"{}\",{},{},{:.6},{:.6},{:.6},{:.6},{},{},{}\n",
                    x.opponent.replace('"', "\"\""),
                    x.hands,
                    x.seed,
                    x.total_bb,
                    x.bb_per_100,
                    x.ci95[0],
                    x.ci95[1],
                    x.noregrets.decisions,
                    x.noregrets.unseen,
                    x.noregrets.decisions_after_off_tree_bet
                ));
            }
            fs::write(out.join("matches.csv"), csv).map_err(|e| e.to_string())?;
            let json = serde_json::json!({"reference":r.metadata,"reports":reports,"engine":"rs_poker HoldemSimulation","exact_exploitability":null,"cfr_reproducibility":"CFR agents use internal thread RNG; seed alone does not guarantee identical CFR results"});
            fs::write(
                out.join("matches.json"),
                serde_json::to_vec_pretty(&json).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
        }
        Command::Inspect { reference } => {
            let r = AgentReference::load(&reference)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&r.metadata).map_err(|e| e.to_string())?
            );
            println!("{} infosets", r.policy.blueprint.strategies.len());
        }
    }
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    if let Err(error) = run().await {
        eprintln!("Erreur : {error}");
        std::process::exit(1);
    }
}
