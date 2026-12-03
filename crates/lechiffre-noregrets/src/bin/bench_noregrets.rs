//! À placer dans crates/lechiffre-noregrets/src/bin/.
//! Depuis la racine du dépôt :
//! cargo run --release --locked --manifest-path crates/lechiffre-noregrets/Cargo.toml --bin bench_noregrets -- --help

use clap::Parser;
use lechiffre_noregrets::{rs_agent::AgentReference, table_arena::PreparedTable};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    error::Error,
    fs::{self, File},
    io::{BufWriter, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
    time::Instant,
};

const BENCH_AGENT: &str = "NoRegrets-Benchmark";
const OPPONENT_PROFILES: [&str; 5] = [
    include_str!("../../../../agents/equity.json"),
    include_str!("../../../../agents/calling.json"),
    include_str!("../../../../agents/calling.json"),
    include_str!("../../../../agents/random.json"),
    include_str!("../../../../agents/folding.json"),
];

#[derive(Parser, Serialize)]
#[command(about = "Benchmark Rust des budgets d'entraînement NoRegrets")]
struct Args {
    /// Premier nombre d'itérations à tester.
    #[arg(long, default_value_t = 1_000)]
    min_iterations: u64,
    /// Dernière borne autorisée, incluse si le pas permet de l'atteindre.
    #[arg(long, default_value_t = 5_000)]
    max_iterations: u64,
    /// Écart entre deux budgets consécutifs.
    #[arg(long, default_value_t = 1_000)]
    step: u64,
    #[arg(long, default_value_t = 6)]
    players: usize,
    /// Tapis en jetons (200 jetons = 100 BB).
    #[arg(long, default_value_t = 200)]
    stack: u32,
    #[arg(long, default_value = "1")]
    threads: NonZeroUsize,
    /// Graine d'entraînement réutilisée pour chaque budget.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Évalue chaque modèle à une table rs-poker après son entraînement.
    #[arg(long)]
    evaluate: bool,
    #[arg(long, default_value_t = 6_000)]
    eval_hands: u64,
    #[arg(long, default_value_t = 123)]
    eval_seed: u64,
    /// Nouveau dossier pour le CSV, les modèles et les rapports.
    #[arg(long, default_value = "runs/benchmark-noregrets")]
    out: PathBuf,
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    if args.min_iterations == 0 || args.min_iterations > args.max_iterations || args.step == 0 {
        return Err("Il faut 1 ≤ --min-iterations ≤ --max-iterations et --step ≥ 1.".into());
    }
    if !(2..=6).contains(&args.players)
        || args.stack <= 2
        || u64::from(args.stack) * args.players as u64 > u64::from(u32::MAX)
    {
        return Err(
            "Il faut 2 à 6 joueurs, un tapis supérieur à 2 et un total tenant dans un u32.".into(),
        );
    }
    let profiles = if args.evaluate {
        let players = args.players as u64;
        if args.eval_hands < 2 * players || args.eval_hands % players != 0 {
            return Err(format!(
                "--eval-hands doit être un multiple de {players}, au moins {}.",
                2 * players
            )
            .into());
        }
        let mut profiles = vec![json!({"type": "noregrets", "name": BENCH_AGENT})];
        for profile in &OPPONENT_PROFILES[..args.players - 1] {
            profiles.push(serde_json::from_str(profile)?);
        }
        Some(profiles)
    } else {
        None
    };

    if let Some(parent) = args
        .out
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }
    fs::create_dir(&args.out).map_err(|error| {
        format!(
            "Impossible de créer le nouveau dossier {} : {error}",
            args.out.display()
        )
    })?;
    let config_file = File::create(args.out.join("configuration.json"))?;
    serde_json::to_writer_pretty(config_file, &args)?;
    let csv_path = args.out.join("benchmark.csv");
    let mut csv = BufWriter::new(File::create(&csv_path)?);
    writeln!(
        csv,
        "iterations,training_threads,training_seconds_including_export,iterations_per_second,evaluation_hands,evaluation_seconds,bb_per_100,ci95_low,ci95_high"
    )?;
    csv.flush()?;
    println!("Résultats : {}", csv_path.display());

    let increments = (args.max_iterations - args.min_iterations) / args.step;
    for index in 0..=increments {
        let iterations = args.min_iterations + index * args.step;
        println!("[{}/{}] {iterations} itérations", index + 1, increments + 1);
        let trial = args.out.join(format!("iterations-{iterations}"));
        let model = trial.join("noregrets");
        let start = Instant::now();
        let agent = AgentReference::train_for_players_with_threads(
            iterations,
            args.seed,
            args.stack,
            args.players,
            args.threads.get(),
        )?;
        agent.save(&model)?;
        let seconds = start.elapsed().as_secs_f64();
        let throughput = iterations as f64 / seconds;
        let threads = agent
            .metadata
            .training_threads
            .unwrap_or(args.threads.get());
        drop(agent);
        println!("  {seconds:.3} s avec export, {throughput:.1} itérations/s");

        let evaluation = match &profiles {
            Some(profiles) => evaluate(&args, profiles.clone(), &trial, &model)
                .await
                .map(Some),
            None => Ok(None),
        };
        let metrics = match &evaluation {
            Ok(Some(metrics)) => metrics.as_str(),
            _ => ",,,,,",
        };
        writeln!(
            csv,
            "{iterations},{threads},{seconds:.9},{throughput:.3}{metrics}"
        )?;
        csv.flush()?;
        evaluation?;
    }
    Ok(())
}

async fn evaluate(
    args: &Args,
    profiles: Vec<Value>,
    trial: &Path,
    model: &Path,
) -> Result<String, Box<dyn Error>> {
    let table = PreparedTable::new(profiles, Some(args.stack), Some(model))?;
    let start = Instant::now();
    let report = table.run(args.eval_hands, args.eval_seed).await?;
    let seconds = start.elapsed().as_secs_f64();
    let seat = report
        .seats
        .iter()
        .find(|seat| seat.agent == BENCH_AGENT)
        .ok_or("Siège NoRegrets introuvable dans le rapport.")?;
    let score = seat.bb_per_100;
    let [low, high] = seat.ci95;
    serde_json::to_writer_pretty(File::create(trial.join("table.json"))?, &report)?;
    println!("  {score:+.2} BB/100 (IC 95 % : [{low:+.2}, {high:+.2}])");
    Ok(format!(
        ",{},{seconds:.9},{score},{low},{high}",
        report.hands
    ))
}
