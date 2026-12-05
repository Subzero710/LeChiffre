use crate::{
    card_categories::{self, CategoryInfo},
    reference::UPSTREAM_COMMIT,
    rs_agent::{AgentMetadata, FORMAT, hash_file, save_model_with, write_hashed},
};
use noregrets::{
    abstraction::{AbsConfig, Abstraction, BucketTable},
    cfr::{TrainConfig, Trainer},
    engine::HandConfig,
};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

pub const BUCKET_SAMPLING: &str = "canonical-v1";
const CHECKPOINT_FORMAT: &str = "lechiffre-training-v2";
const LEGACY_CHECKPOINT_FORMAT: &str = "lechiffre-training-v1";
const TABLE_MAGIC: &[u8; 8] = b"LCHBUK01";

pub struct TrainRequest {
    pub iterations: u64,
    pub seed: Option<u64>,
    pub stack: Option<u32>,
    pub players: Option<usize>,
    pub threads: usize,
    pub checkpoint_dir: Option<PathBuf>,
    pub checkpoint_every: Option<u64>,
    pub resume: Option<PathBuf>,
    pub bucket_table: Option<PathBuf>,
    pub card_categories: Option<PathBuf>,
    pub out: PathBuf,
}

#[derive(Serialize, Deserialize)]
struct CheckpointMetadata {
    format: String,
    source: String,
    bucket_sampling: String,
    iterations: u64,
    config: TrainConfig,
    trainer_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    card_categories: Option<CategoryInfo>,
}

pub(crate) fn abstraction_config() -> AbsConfig {
    AbsConfig {
        cache_cap: 200_000,
        equity_rollouts: 64,
        ..AbsConfig::default()
    }
}

fn config(seed: u64, stack: u32, players: usize) -> TrainConfig {
    TrainConfig {
        hand: HandConfig {
            num_players: players,
            stack,
            sb: 1,
            bb: 2,
        },
        seed,
        ..TrainConfig::default()
    }
}

fn validate(iterations: u64, cfg: &TrainConfig, threads: usize) -> Result<(), String> {
    if iterations == 0
        || threads == 0
        || cfg.hand.stack <= 2
        || !(2..=6).contains(&cfg.hand.num_players)
        || u64::from(cfg.hand.stack) * cfg.hand.num_players as u64 > u64::from(u32::MAX)
    {
        return Err("positive iterations and threads, stack > 2, 2..6 players and total chips <= u32::MAX required".into());
    }
    Ok(())
}

fn nonce() -> Result<u128, String> {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .map_err(|e| e.to_string())
}

fn io_error(action: &str, path: &Path, error: std::io::Error) -> String {
    format!("{action} '{}': {error}", path.display())
}

fn completed_snapshot(dir: &Path) -> bool {
    if dir.join("complete").is_file() {
        return true;
    }
    fs::read(dir.join("checkpoint.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<CheckpointMetadata>(&bytes).ok())
        .is_some_and(|metadata| metadata.format == LEGACY_CHECKPOINT_FORMAT)
}

fn check_checkpoint_directory(root: &Path) -> Result<(), String> {
    fs::create_dir_all(root)
        .map_err(|e| io_error("Creation du dossier de checkpoints", root, e))?;
    fs::read_dir(root).map_err(|e| io_error("Verification du dossier de checkpoints", root, e))?;
    let probe = root.join(format!(".write-check-{}-{}", std::process::id(), nonce()?));
    let result = (|| {
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&probe)
            .map_err(|e| io_error("Verification de l'ecriture des checkpoints", &probe, e))?;
        f.write_all(b"checkpoint")
            .and_then(|_| f.sync_all())
            .map_err(|e| io_error("Verification de la sauvegarde des checkpoints", &probe, e))?;
        drop(f);
        fs::read(&probe)
            .map_err(|e| io_error("Verification de la lecture des checkpoints", &probe, e))?;
        if let Err(e) = fs::remove_file(&probe) {
            eprintln!(
                "{}",
                io_error("Nettoyage du test d'ecriture impossible", &probe, e)
            );
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&probe);
    }
    result
}

struct TrainingProgress {
    last: u64,
    total: u64,
}

impl TrainingProgress {
    fn advance(&mut self, done: u64) -> bool {
        if done <= self.last || (done != self.total && done / 100_000 <= self.last / 100_000) {
            return false;
        }
        self.last = done;
        true
    }
}

fn snapshots(root: &Path) -> Result<Vec<PathBuf>, String> {
    if !root.exists() {
        return Ok(Vec::new());
    }
    let mut paths = Vec::new();
    for entry in
        fs::read_dir(root).map_err(|e| io_error("Lecture du dossier de checkpoints", root, e))?
    {
        let entry = entry.map_err(|e| io_error("Lecture des checkpoints", root, e))?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let valid_name = name
            .strip_prefix("snapshot-")
            .and_then(|s| s.split_once('-'))
            .is_some_and(|(iterations, nonce)| {
                iterations.len() == 20
                    && iterations.bytes().all(|c| c.is_ascii_digit())
                    && !nonce.is_empty()
                    && nonce.bytes().all(|c| c.is_ascii_digit())
            });
        if valid_name
            && entry.file_type().map_err(|e| e.to_string())?.is_dir()
            && completed_snapshot(&entry.path())
        {
            paths.push(entry.path());
        }
    }
    paths.sort();
    Ok(paths)
}

fn resolve_snapshot(root: &Path) -> Result<PathBuf, String> {
    if completed_snapshot(root) {
        return Ok(root.to_path_buf());
    }
    snapshots(root)?
        .pop()
        .ok_or_else(|| format!("no completed training checkpoint at {}", root.display()))
}

fn read_checkpoint(
    path: &Path,
    request: &TrainRequest,
) -> Result<(Trainer, CheckpointMetadata), String> {
    let dir = resolve_snapshot(path)?;
    let metadata: CheckpointMetadata =
        serde_json::from_slice(&fs::read(dir.join("checkpoint.json")).map_err(|e| e.to_string())?)
            .map_err(|e| e.to_string())?;
    if ![CHECKPOINT_FORMAT, LEGACY_CHECKPOINT_FORMAT].contains(&metadata.format.as_str())
        || metadata.source != UPSTREAM_COMMIT
        || metadata.bucket_sampling != BUCKET_SAMPLING
    {
        return Err("incompatible training checkpoint".into());
    }
    let expected = config(
        metadata.config.seed,
        metadata.config.hand.stack,
        metadata.config.hand.num_players,
    );
    if serde_json::to_value(&expected).map_err(|e| e.to_string())?
        != serde_json::to_value(&metadata.config).map_err(|e| e.to_string())?
    {
        return Err("checkpoint uses different training rules".into());
    }
    validate(metadata.iterations, &metadata.config, 1)?;
    validate(request.iterations, &metadata.config, request.threads)?;
    if request.seed.is_some_and(|s| s != metadata.config.seed)
        || request
            .stack
            .is_some_and(|s| s != metadata.config.hand.stack)
        || request
            .players
            .is_some_and(|p| p != metadata.config.hand.num_players)
    {
        return Err("--seed, --stack and --players must match the resumed checkpoint".into());
    }
    if request.iterations < metadata.iterations {
        return Err(format!(
            "--iterations is the total target and must be >= {}",
            metadata.iterations
        ));
    }
    let trainer_file = dir.join("trainer.bin");
    if hash_file(&trainer_file)? != metadata.trainer_sha256 {
        return Err("checkpoint SHA-256 mismatch".into());
    }
    let mut trainer = Trainer::load_checkpoint(
        trainer_file.to_str().ok_or("invalid checkpoint path")?,
        metadata.config.clone(),
    )
    .map_err(|e| e.to_string())?;
    let abs_cfg = abstraction_config();
    if trainer.iterations() != metadata.iterations
        || trainer.abs.centroids.is_some() != metadata.card_categories.is_some()
        || serde_json::to_value(&trainer.abs.cfg).map_err(|e| e.to_string())?
            != serde_json::to_value(&abs_cfg).map_err(|e| e.to_string())?
    {
        return Err("checkpoint data and metadata disagree".into());
    }
    if let Some(centroids) = &trainer.abs.centroids {
        card_categories::validate_centroids(&abs_cfg, centroids)?;
    }
    if let Some(path) = &request.card_categories {
        let (categories, info) = card_categories::load(path)?;
        if trainer.abs.centroids.as_ref() != Some(&categories.centroids)
            || metadata.card_categories.as_ref() != Some(&info)
        {
            return Err("--card-categories must match the resumed checkpoint; use fresh training to change categories".into());
        }
    }
    trainer.abs = Arc::new(
        Abstraction::with_centroids(abs_cfg, trainer.abs.centroids.clone())
            .with_canonical_sampling(),
    );
    Ok((trainer, metadata))
}

fn save_checkpoint(
    trainer: &Trainer,
    root: &Path,
    categories: &Option<CategoryInfo>,
) -> Result<(), String> {
    fs::create_dir_all(root)
        .map_err(|e| io_error("Creation du dossier de checkpoints", root, e))?;
    let name = format!("snapshot-{:020}-{}", trainer.iterations(), nonce()?);
    let dir = root.join(name);
    fs::create_dir(&dir).map_err(|e| io_error("Creation du checkpoint", &dir, e))?;
    let result = (|| {
        let file = dir.join("trainer.bin");
        let trainer_sha256 = write_hashed(&file, |writer| trainer.write_checkpoint(writer))
            .map_err(|e| format!("Ecriture du checkpoint '{}': {e}", file.display()))?;
        let metadata = CheckpointMetadata {
            format: CHECKPOINT_FORMAT.into(),
            source: UPSTREAM_COMMIT.into(),
            bucket_sampling: BUCKET_SAMPLING.into(),
            iterations: trainer.iterations(),
            config: trainer.cfg.clone(),
            trainer_sha256,
            card_categories: categories.clone(),
        };
        let metadata_file = dir.join("checkpoint.json");
        let mut f = fs::File::create(&metadata_file)
            .map_err(|e| io_error("Creation des metadonnees", &metadata_file, e))?;
        f.write_all(&serde_json::to_vec_pretty(&metadata).map_err(|e| e.to_string())?)
            .and_then(|_| f.sync_all())
            .map_err(|e| io_error("Sauvegarde des metadonnees", &metadata_file, e))?;
        drop(f);
        // Publish only after every data file is closed; no directory rename on Windows.
        let marker = dir.join("complete");
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&marker)
            .and_then(|f| f.sync_all())
            .map_err(|e| io_error("Validation du checkpoint", &marker, e))?;
        Ok::<(), String>(())
    })();
    result.map_err(|e| format!("{e}; fichiers conserves dans {}", dir.display()))?;
    let paths = snapshots(root)?;
    for path in paths.iter().take(paths.len().saturating_sub(2)) {
        if let Err(e) = fs::remove_dir_all(path) {
            eprintln!(
                "Checkpoint sauvegarde ; {}",
                io_error(
                    "Suppression de l'ancien checkpoint impossible, conserve",
                    path,
                    e
                )
            );
        }
    }
    Ok(())
}

pub fn train_to_directory(request: TrainRequest) -> Result<AgentMetadata, String> {
    if request.checkpoint_every == Some(0) {
        return Err("checkpoint interval must be positive".into());
    }
    let checkpoint_root = request
        .checkpoint_dir
        .clone()
        .or_else(|| {
            request.resume.as_ref().map(|p| {
                if p.join("checkpoint.json").is_file() {
                    p.parent().unwrap_or(p).to_path_buf()
                } else {
                    p.clone()
                }
            })
        })
        .or_else(|| {
            request
                .checkpoint_every
                .map(|_| request.out.join("checkpoints"))
        });
    if request.resume.is_none() {
        if let Some(root) = &checkpoint_root {
            if !snapshots(root)?.is_empty() {
                return Err(format!(
                    "checkpoints already exist at {}; use --resume or a new directory",
                    root.display()
                ));
            }
        }
    }
    let (mut trainer, cfg, categories) = if let Some(path) = &request.resume {
        let (trainer, m) = read_checkpoint(path, &request)?;
        (trainer, m.config, m.card_categories)
    } else {
        let cfg = config(
            request.seed.unwrap_or(42),
            request.stack.unwrap_or(20),
            request.players.unwrap_or(6),
        );
        let (centroids, categories) = if let Some(path) = &request.card_categories {
            let (categories, info) = card_categories::load(path)?;
            (Some(categories.centroids), Some(info))
        } else {
            (None, None)
        };
        let abs = Arc::new(
            Abstraction::with_centroids(abstraction_config(), centroids).with_canonical_sampling(),
        );
        (Trainer::new(abs, cfg.clone()), cfg, categories)
    };
    validate(request.iterations, &cfg, request.threads)?;
    let existing_metadata = request.out.join("agent-reference.json");
    if existing_metadata.exists() {
        let existing: AgentMetadata =
            serde_json::from_slice(&fs::read(&existing_metadata).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        if existing.card_categories != categories
            || (categories.is_some() && request.resume.is_none())
        {
            return Err("use a new --out directory for a different card abstraction or fresh learned-category training".into());
        }
    } else if categories.is_some() && request.out.join("blueprint.bin").exists() {
        return Err("use a new --out directory for learned-category training".into());
    }
    if let (Some(root), Some(resume)) = (&checkpoint_root, &request.resume) {
        if let Some(latest) = snapshots(root)?.last() {
            let source = resolve_snapshot(resume)?;
            if fs::canonicalize(latest).map_err(|e| e.to_string())?
                != fs::canonicalize(source).map_err(|e| e.to_string())?
            {
                return Err(
                    "use a new --checkpoint-dir when resuming an older or different checkpoint"
                        .into(),
                );
            }
        }
    }
    if request.iterations < trainer.iterations() {
        return Err(format!(
            "--iterations is the total target and must be >= {}",
            trainer.iterations()
        ));
    }
    if let Some(path) = &request.bucket_table {
        let table = load_card_table(path)?;
        trainer.abs = Arc::new(
            Abstraction::with_centroids(trainer.abs.cfg.clone(), trainer.abs.centroids.clone())
                .with_canonical_sampling()
                .with_bucket_table(table)
                .map_err(|e| e.to_string())?,
        );
    }
    if let Some(root) = &checkpoint_root {
        check_checkpoint_directory(root)?;
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(request.threads)
        .build()
        .map_err(|e| e.to_string())?;
    let start = trainer.iterations();
    let progress = Mutex::new(TrainingProgress {
        last: start,
        total: request.iterations,
    });
    let interval = request.checkpoint_every.unwrap_or(100_000);
    eprintln!(
        "Entrainement NoRegrets : {} thread(s), {start}/{} parcours.",
        pool.current_num_threads(),
        request.iterations
    );
    pool.install(|| -> Result<(), String> {
        while trainer.iterations() < request.iterations {
            let base = trainer.iterations();
            let remaining = request.iterations - base;
            let count = if checkpoint_root.is_some() {
                remaining.min(interval - base % interval)
            } else {
                remaining
            };
            trainer.run(count, &|done| {
                let mut progress = progress.lock().expect("training progress lock poisoned");
                if progress.advance(base + done) {
                    eprintln!("NoRegrets Agent : {}/{}", base + done, request.iterations);
                }
            });
            if let Some(root) = &checkpoint_root {
                let timer = Instant::now();
                save_checkpoint(&trainer, root, &categories)?;
                eprintln!(
                    "Checkpoint : {} parcours, {:.1} s",
                    trainer.iterations(),
                    timer.elapsed().as_secs_f64()
                );
            }
        }
        Ok(())
    })?;
    let metadata = AgentMetadata {
        format: FORMAT.into(),
        engine: "rs_poker".into(),
        source: UPSTREAM_COMMIT.into(),
        iterations: trainer.iterations(),
        seed: cfg.seed,
        training_threads: Some(pool.current_num_threads()),
        bucket_sampling: Some(BUCKET_SAMPLING.into()),
        card_categories: categories,
        num_players: cfg.hand.num_players,
        stack: cfg.hand.stack,
        small_blind: 1,
        big_blind: 2,
        blueprint_sha256: String::new(),
    };
    eprintln!(
        "Export du blueprint : {} situations, ecriture progressive...",
        trainer.node_count()
    );
    let timer = Instant::now();
    trainer.abs = Arc::new(
        Abstraction::with_centroids(trainer.abs.cfg.clone(), trainer.abs.centroids.clone())
            .with_canonical_sampling(),
    );
    save_model_with(&request.out, &metadata, |writer| {
        trainer.write_blueprint(writer)
    })?;
    eprintln!("Ecriture terminee ; liberation de l'entraineur...");
    drop(trainer);
    eprintln!(
        "Blueprint exporte en {:.1} s",
        timer.elapsed().as_secs_f64()
    );
    Ok(metadata)
}

pub fn load_card_table(path: &Path) -> Result<BucketTable, String> {
    let mut reader = BufReader::with_capacity(
        1024 * 1024,
        fs::File::open(path).map_err(|e| e.to_string())?,
    );
    let mut magic = [0; 8];
    reader.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != TABLE_MAGIC {
        return Err("incompatible card table (expected canonical-v1)".into());
    }
    bincode::deserialize_from(reader).map_err(|e| e.to_string())
}

pub fn precompute_cards(out: &Path, streets: &[usize], threads: usize) -> Result<usize, String> {
    precompute_cards_with_categories(out, streets, threads, None)
}

pub fn precompute_cards_with_categories(
    out: &Path,
    streets: &[usize],
    threads: usize,
    categories: Option<&Path>,
) -> Result<usize, String> {
    if threads == 0 || streets.is_empty() || streets.iter().any(|s| ![3, 4].contains(s)) {
        return Err("positive threads and flop/turn streets required".into());
    }
    if out.exists() {
        return Err("card table output already exists".into());
    }
    let centroids = categories
        .map(card_categories::load)
        .transpose()?
        .map(|(categories, _)| categories.centroids);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())?;
    eprintln!(
        "Precalcul des categories flop/turn : cette etape peut etre longue ; fichier reutilisable."
    );
    let table = pool.install(|| {
        BucketTable::build_with_centroids(abstraction_config(), centroids, streets, &|street, n| {
            eprintln!(
                "Categories {} : {n}",
                if street == 3 { "flop" } else { "turn" }
            );
        })
    });
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let staging = out.with_file_name(format!(".card-table-{}-{}", std::process::id(), nonce()?));
    let result = (|| {
        let mut writer = BufWriter::with_capacity(
            1024 * 1024,
            fs::File::create(&staging).map_err(|e| e.to_string())?,
        );
        writer.write_all(TABLE_MAGIC).map_err(|e| e.to_string())?;
        bincode::serialize_into(&mut writer, &table).map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())?;
        writer.get_ref().sync_all().map_err(|e| e.to_string())?;
        drop(writer);
        fs::rename(&staging, out).map_err(|e| e.to_string())
    })();
    if result.is_err() {
        let _ = fs::remove_file(staging);
    }
    result?;
    Ok(table.entries.len())
}

#[cfg(test)]
mod progress_tests {
    use super::TrainingProgress;

    #[test]
    fn a_million_traversals_produce_ten_progress_messages() {
        let mut progress = TrainingProgress {
            last: 0,
            total: 1_000_000,
        };
        let printed: Vec<_> = (4096..1_000_000)
            .step_by(4096)
            .chain([1_000_000, 1_000_000])
            .filter(|&done| progress.advance(done))
            .collect();
        assert_eq!(printed.len(), 10);
        assert_eq!(printed.last(), Some(&1_000_000));
    }

    #[test]
    fn resumed_progress_ignores_old_callbacks_and_always_reports_the_end() {
        let mut progress = TrainingProgress {
            last: 150_000,
            total: 210_000,
        };
        let printed: Vec<_> = [154_096, 200_000, 196_608, 200_000, 204_096, 210_000]
            .into_iter()
            .filter(|&done| progress.advance(done))
            .collect();
        assert_eq!(printed, [200_000, 210_000]);
    }
}
