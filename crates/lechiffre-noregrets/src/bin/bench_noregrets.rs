//! cargo run --release --locked --manifest-path crates/lechiffre-noregrets/Cargo.toml --bin bench_noregrets -- --help

use clap::{ArgAction, Parser};
use lechiffre_noregrets::{
    rs_agent::{AgentReference, PruningConfig},
    table_arena::{PreparedTable, TableReport},
};
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    error::Error,
    fs::{self, File},
    io::{self, BufWriter, ErrorKind, Write},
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
    /// Seuil de regret pondéré sous lequel une action peut être ignorée.
    #[arg(long, allow_negative_numbers = true, default_value_t = PruningConfig::default().prune_threshold)]
    prune_threshold: f64,
    /// Probabilité de pruning de 0 à 1. Utiliser 0 pour le désactiver.
    #[arg(long, default_value_t = PruningConfig::default().prune_prob)]
    prune_prob: f64,
    /// Nombre de parcours avant que le pruning soit autorisé.
    #[arg(long, default_value_t = PruningConfig::default().prune_after)]
    prune_after: u64,
    /// true pour le mode Pluribus, false pour le pruning par action.
    #[arg(long, action = ArgAction::Set, default_value_t = PruningConfig::default().pluribus_prune)]
    pluribus_prune: bool,
    /// Ancienne option conservée pour les commandes existantes.
    #[arg(long, hide = true)]
    #[serde(skip_serializing)]
    evaluate: bool,
    /// Mesure uniquement les temps. Par défaut, chaque modèle joue des mains rs-poker.
    #[arg(long, conflicts_with = "evaluate")]
    timing_only: bool,
    #[arg(long, default_value_t = 6_000)]
    eval_hands: u64,
    #[arg(long, default_value_t = 123)]
    eval_seed: u64,
    /// Dossier de sortie. Un suffixe est ajouté si le chemin existe déjà.
    #[arg(long, default_value = "runs/benchmark-noregrets")]
    out: PathBuf,
}

struct Evaluation {
    hands: u64,
    seconds: f64,
    total_bb: f64,
    bb_per_100: f64,
    ci95: [f64; 2],
    table_rank: usize,
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn Error>> {
    let mut args = Args::parse();
    let pruning = PruningConfig {
        prune_threshold: args.prune_threshold,
        prune_prob: args.prune_prob,
        prune_after: args.prune_after,
        pluribus_prune: args.pluribus_prune,
    };
    pruning.validate()?;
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
    let profiles = if args.timing_only {
        None
    } else {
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
    };

    let requested = &args.out;
    let actual = create_output_directory(requested).map_err(|error| {
        format!(
            "Impossible de créer le dossier de résultats près de {} : {error}",
            requested.display()
        )
    })?;
    if actual != *requested {
        println!(
            "{} existe déjà. Résultats dans {}.",
            requested.display(),
            actual.display()
        );
    }
    args.out = actual;
    let config_file = File::create(args.out.join("configuration.json"))?;
    serde_json::to_writer_pretty(config_file, &args)?;
    let csv_path = args.out.join("benchmark.csv");
    let mut csv = BufWriter::new(File::create(&csv_path)?);
    writeln!(
        csv,
        "iterations,training_threads,training_seconds_including_export,iterations_per_second,evaluation_hands,evaluation_seconds,bb_per_100,ci95_low,ci95_high,table_rank"
    )?;
    csv.flush()?;
    println!("Résultats : {}", csv_path.display());

    let mut agents_csv = if profiles.is_some() {
        let mut file = BufWriter::new(File::create(args.out.join("agents.csv"))?);
        writeln!(
            file,
            "iterations,hands,seat,agent,total_bb,bb_per_100,ci95_low,ci95_high,table_rank"
        )?;
        Some(file)
    } else {
        None
    };
    let mut scores = Vec::new();
    let increments = (args.max_iterations - args.min_iterations) / args.step;
    for index in 0..=increments {
        let iterations = args.min_iterations + index * args.step;
        println!("[{}/{}] {iterations} itérations", index + 1, increments + 1);
        let trial = args.out.join(format!("iterations-{iterations}"));
        let model = trial.join("noregrets");
        let start = Instant::now();
        let agent = AgentReference::train_for_players_with_pruning(
            iterations,
            args.seed,
            args.stack,
            args.players,
            args.threads.get(),
            pruning,
        )?;
        agent.save(&model)?;
        let seconds = start.elapsed().as_secs_f64();
        let throughput = iterations as f64 / seconds;
        let threads = agent
            .metadata
            .training_threads
            .unwrap_or(args.threads.get());
        let big_blind = agent.metadata.big_blind;
        drop(agent);
        println!("  {seconds:.3} s avec export, {throughput:.1} itérations/s");

        let evaluation = match &profiles {
            Some(profiles) => evaluate(&args, profiles.clone(), &trial, &model, big_blind)
                .await
                .map(Some),
            None => Ok(None),
        };
        write!(csv, "{iterations},{threads},{seconds:.9},{throughput:.3}")?;
        if let Ok(Some((score, _))) = &evaluation {
            let [low, high] = score.ci95;
            writeln!(
                csv,
                ",{},{:.9},{},{low},{high},{}",
                score.hands, score.seconds, score.bb_per_100, score.table_rank
            )?;
        } else {
            writeln!(csv, ",,,,,,")?;
        }
        csv.flush()?;
        if let Some((score, report)) = evaluation? {
            if let Some(file) = &mut agents_csv {
                write_agents(file, iterations, &report)?;
            }
            scores.push((iterations, score));
        }
    }

    if !scores.is_empty() {
        write_ranking(&args.out, &mut scores)?;
    }
    Ok(())
}

fn create_output_directory(requested: &Path) -> io::Result<PathBuf> {
    let name = requested.file_name().ok_or_else(|| {
        io::Error::new(
            ErrorKind::InvalidInput,
            "Donner un nom au dossier de résultats.",
        )
    })?;
    if let Some(parent) = requested
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }

    let mut candidate = requested.to_path_buf();
    for suffix in 2u64.. {
        match fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                let mut next_name = name.to_os_string();
                next_name.push(format!("-{suffix}"));
                candidate.set_file_name(next_name);
            }
            Err(error) => return Err(error),
        }
    }
    unreachable!()
}

async fn evaluate(
    args: &Args,
    profiles: Vec<Value>,
    trial: &Path,
    model: &Path,
    big_blind: u32,
) -> Result<(Evaluation, TableReport), Box<dyn Error>> {
    let table = PreparedTable::new(profiles, Some(args.stack), Some(model))?;
    println!(
        "  Évaluation sur {} mains. Scores intermédiaires en BB/100.",
        args.eval_hands
    );
    let progress_every = 100 * args.players as u64;
    let mut profit_chips = vec![0i128; args.players];
    let start = Instant::now();
    let report = table
        .run_observed(args.eval_hands, args.eval_seed, None, |hand| {
            for (profit, &change) in profit_chips.iter_mut().zip(&hand.profits) {
                *profit += i128::from(change);
            }
            if hand.number < args.eval_hands && hand.number.is_multiple_of(progress_every) {
                let scores = hand
                    .names
                    .iter()
                    .zip(&profit_chips)
                    .map(|(name, &profit)| {
                        let bb_per_100 =
                            100.0 * profit as f64 / (f64::from(big_blind) * hand.number as f64);
                        format!("{name} {bb_per_100:+.2}")
                    })
                    .collect::<Vec<_>>()
                    .join(" | ");
                println!("    {}/{} mains : {scores}", hand.number, args.eval_hands);
            }
            true
        })
        .await?
        .ok_or("Évaluation interrompue.")?;
    let seconds = start.elapsed().as_secs_f64();
    let seat = report
        .seats
        .iter()
        .find(|seat| seat.agent == BENCH_AGENT)
        .ok_or("Siège NoRegrets introuvable dans le rapport.")?;
    serde_json::to_writer_pretty(File::create(trial.join("table.json"))?, &report)?;
    write_table_scores(io::stdout().lock(), &report)?;
    write_table_scores(
        BufWriter::new(File::create(trial.join("table_scores.txt"))?),
        &report,
    )?;
    let score = Evaluation {
        hands: report.hands,
        seconds,
        total_bb: seat.total_bb,
        bb_per_100: seat.bb_per_100,
        ci95: seat.ci95,
        table_rank: table_rank(&report, seat.total_bb),
    };
    Ok((score, report))
}

// Agents tied on total BB share the rank.
fn table_rank(report: &TableReport, total_bb: f64) -> usize {
    1 + report
        .seats
        .iter()
        .filter(|player| player.total_bb > total_bb)
        .count()
}

fn write_table_scores(mut output: impl Write, report: &TableReport) -> io::Result<()> {
    writeln!(
        output,
        "  Scores finaux de la table ({} mains)",
        report.hands
    )?;
    for player in &report.seats {
        let rank = table_rank(report, player.total_bb);
        let [low, high] = player.ci95;
        writeln!(
            output,
            "    #{} {} : {:+.2} BB/100 (IC 95 % : [{low:+.2}, {high:+.2}])",
            rank, player.agent, player.bb_per_100
        )?;
    }
    output.flush()
}

fn write_agents(csv: &mut impl Write, iterations: u64, report: &TableReport) -> io::Result<()> {
    for player in &report.seats {
        let name = player.agent.replace('"', "\"\"");
        let [low, high] = player.ci95;
        writeln!(
            csv,
            "{iterations},{},{},\"{name}\",{},{},{low},{high},{}",
            report.hands,
            player.seat,
            player.total_bb,
            player.bb_per_100,
            table_rank(report, player.total_bb)
        )?;
    }
    csv.flush()
}

fn write_ranking(out: &Path, scores: &mut [(u64, Evaluation)]) -> std::io::Result<()> {
    // At a fixed hand count, sorting by total BB also sorts by BB/100
    // without artificial tie breaks from floating-point averaging.
    scores.sort_by(|(left_iterations, left), (right_iterations, right)| {
        right
            .total_bb
            .total_cmp(&left.total_bb)
            .then_with(|| left_iterations.cmp(right_iterations))
    });
    let ranking_path = out.join("ranking.csv");
    let mut csv = BufWriter::new(File::create(&ranking_path)?);
    writeln!(
        csv,
        "rank,iterations,hands,total_bb,bb_per_100,ci95_low,ci95_high,table_rank"
    )?;
    println!("\nClassement des entraînements par BB/100");
    let mut rank = 0;
    let mut previous_total = None;
    for (index, (iterations, score)) in scores.iter().enumerate() {
        if previous_total != Some(score.total_bb) {
            rank = index + 1;
            previous_total = Some(score.total_bb);
        }
        let [low, high] = score.ci95;
        println!(
            "  #{rank} {iterations} itérations : {:+.2} BB/100 (IC 95 % : [{low:+.2}, {high:+.2}]), rang à table #{}",
            score.bb_per_100, score.table_rank
        );
        writeln!(
            csv,
            "{rank},{iterations},{},{},{},{low},{high},{}",
            score.hands, score.total_bb, score.bb_per_100, score.table_rank
        )?;
    }
    csv.flush()?;
    println!("Classement : {}", ranking_path.display());
    Ok(())
}



