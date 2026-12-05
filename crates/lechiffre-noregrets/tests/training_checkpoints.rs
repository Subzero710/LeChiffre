use lechiffre_noregrets::{
    rs_agent::AgentReference,
    training::{BUCKET_SAMPLING, TrainRequest, train_to_directory},
};
use noregrets::abstraction::{Abstraction, BucketTable};
use rand::{SeedableRng, rngs::SmallRng};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "lechiffre-checkpoints-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn request(out: &Path, iterations: u64) -> TrainRequest {
    TrainRequest {
        iterations,
        seed: Some(73),
        stack: Some(20),
        players: Some(3),
        threads: 1,
        checkpoint_dir: None,
        checkpoint_every: None,
        resume: None,
        bucket_table: None,
        card_categories: None,
        out: out.to_path_buf(),
    }
}
fn snapshots(root: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<_> = fs::read_dir(root)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("snapshot-")
        })
        .collect();
    paths.sort();
    paths
}

#[test]
fn resumed_learning_matches_continuous_training_and_keeps_two_snapshots() {
    let root = Scratch::new();
    let checkpoints = root.0.join("checkpoints");
    let model = root.0.join("resumed");
    let mut first = request(&model, 257);
    first.checkpoint_dir = Some(checkpoints.clone());
    first.checkpoint_every = Some(64);
    train_to_directory(first).unwrap();
    assert_eq!(snapshots(&checkpoints).len(), 2);
    let abandoned = checkpoints.join(".unfinished");
    fs::create_dir(&abandoned).unwrap();
    fs::write(abandoned.join("trainer.bin"), b"partial").unwrap();
    let mut resumed = request(&model, 513);
    resumed.resume = Some(checkpoints.clone());
    resumed.seed = None;
    resumed.stack = None;
    resumed.players = None;
    resumed.checkpoint_every = Some(64);
    train_to_directory(resumed).unwrap();
    let fresh = root.0.join("fresh");
    train_to_directory(request(&fresh, 513)).unwrap();
    let resumed = AgentReference::load(&model).unwrap();
    let fresh = AgentReference::load(&fresh).unwrap();
    assert_eq!(resumed.metadata.iterations, 513);
    assert_eq!(resumed.metadata.seed, 73);
    assert_eq!(resumed.metadata.num_players, 3);
    assert_eq!(resumed.metadata.stack, 20);
    assert_eq!(
        resumed.metadata.bucket_sampling.as_deref(),
        Some(BUCKET_SAMPLING)
    );
    assert_eq!(
        resumed.policy.blueprint.strategies,
        fresh.policy.blueprint.strategies
    );
    assert_eq!(snapshots(&checkpoints).len(), 2);
    assert!(abandoned.exists());
}

#[test]
fn bad_resume_does_not_replace_the_model_or_existing_checkpoints() {
    let root = Scratch::new();
    let checkpoints = root.0.join("checkpoints");
    let model = root.0.join("model");
    let mut first = request(&model, 32);
    first.checkpoint_dir = Some(checkpoints.clone());
    train_to_directory(first).unwrap();
    let original = fs::read(model.join("blueprint.bin")).unwrap();
    let mut wrong = request(&model, 64);
    wrong.resume = Some(checkpoints.clone());
    wrong.stack = Some(200);
    assert!(
        train_to_directory(wrong)
            .unwrap_err()
            .contains("must match")
    );
    let mut smaller = request(&model, 16);
    smaller.resume = Some(checkpoints.clone());
    assert!(
        train_to_directory(smaller)
            .unwrap_err()
            .contains("total target")
    );
    let mut reused = request(&model, 64);
    reused.checkpoint_dir = Some(checkpoints.clone());
    assert!(
        train_to_directory(reused)
            .unwrap_err()
            .contains("use --resume")
    );
    let paths = snapshots(&checkpoints);
    fs::write(paths[0].join("trainer.bin"), b"damaged").unwrap();
    let mut corrupted = request(&model, 64);
    corrupted.resume = Some(checkpoints.clone());
    assert!(
        train_to_directory(corrupted)
            .unwrap_err()
            .contains("SHA-256")
    );
    assert_eq!(fs::read(model.join("blueprint.bin")).unwrap(), original);
    assert_eq!(snapshots(&checkpoints), paths);
}

#[test]
fn cli_resume_inherits_settings_and_can_change_thread_count() {
    let root = Scratch::new();
    let model = root.0.join("model");
    let binary = env!("CARGO_BIN_EXE_lechiffre-noregrets");
    let first = Command::new(binary)
        .args([
            "train-agent",
            "--iterations",
            "32",
            "--players",
            "6",
            "--stack",
            "12",
            "--seed",
            "91",
            "--threads",
            "1",
            "--checkpoint-every",
            "16",
            "--out",
        ])
        .arg(&model)
        .output()
        .unwrap();
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let progress: Vec<_> = String::from_utf8_lossy(&first.stderr)
        .lines()
        .filter(|line| line.starts_with("NoRegrets Agent :"))
        .map(str::to_owned)
        .collect();
    assert_eq!(progress, ["NoRegrets Agent : 32/32"]);
    let resumed = Command::new(binary)
        .args(["train-agent", "--resume"])
        .arg(model.join("checkpoints"))
        .args(["--iterations", "64", "--threads", "2", "--out"])
        .arg(&model)
        .output()
        .unwrap();
    assert!(
        resumed.status.success(),
        "{}",
        String::from_utf8_lossy(&resumed.stderr)
    );
    let r = AgentReference::load(&model).unwrap();
    assert_eq!(
        (
            r.metadata.iterations,
            r.metadata.seed,
            r.metadata.stack,
            r.metadata.num_players,
            r.metadata.training_threads
        ),
        (64, 91, 12, 6, Some(2))
    );
    let failed = Command::new(binary)
        .args(["train-agent", "--checkpoint-every", "0", "--out"])
        .arg(&model)
        .output()
        .unwrap();
    assert!(!failed.status.success());
    assert_eq!(
        AgentReference::load(&model).unwrap().metadata.iterations,
        64
    );
}

#[test]
fn a_partial_precomputed_table_gives_the_same_training_and_can_be_omitted_on_resume() {
    let root = Scratch::new();
    let baseline = AgentReference::train_for_players(1, 73, 20, 3).unwrap();
    let cfg = baseline.policy.abs.cfg.clone();
    let abs = Abstraction::new(cfg.clone()).with_canonical_sampling();
    let mut rng = SmallRng::seed_from_u64(0);
    let hole = [0, 1];
    let board = [4, 8, 12];
    let mut key = 3u64;
    for c in hole.into_iter().chain(board) {
        key = (key << 6) | c as u64;
    }
    let table = BucketTable {
        cfg,
        centroids: None,
        entries: vec![(key, abs.bucket(hole, &board, &mut rng))],
    };
    let table_file = root.0.join("cards.bin");
    let mut bytes = b"LCHBUK01".to_vec();
    bytes.extend(bincode::serialize(&table).unwrap());
    fs::write(&table_file, bytes).unwrap();
    let model = root.0.join("model");
    let mut first = request(&model, 65);
    first.bucket_table = Some(table_file.clone());
    first.checkpoint_every = Some(64);
    train_to_directory(first).unwrap();
    let mut resumed = request(&model, 129);
    resumed.resume = Some(model.join("checkpoints"));
    train_to_directory(resumed).unwrap();
    let fresh = AgentReference::train_for_players(129, 73, 20, 3).unwrap();
    assert_eq!(
        AgentReference::load(&model)
            .unwrap()
            .policy
            .blueprint
            .strategies,
        fresh.policy.blueprint.strategies
    );
    fs::write(&table_file, b"bad table").unwrap();
    let mut bad = request(&model, 4);
    bad.bucket_table = Some(table_file);
    assert!(train_to_directory(bad).is_err());
    assert_eq!(
        AgentReference::load(&model).unwrap().metadata.iterations,
        129
    );
}

#[test]
fn v3_models_remain_readable_and_new_sampling_has_an_explicit_version() {
    let root = Scratch::new();
    let mut model = AgentReference::train_for_players(2, 42, 6, 2).unwrap();
    model.metadata.format = "noregrets-rs-poker-v3".into();
    model.metadata.bucket_sampling = None;
    model.save(&root.0).unwrap();
    assert!(AgentReference::load(&root.0).is_ok());
    model.metadata.format = lechiffre_noregrets::rs_agent::FORMAT.into();
    model.save(&root.0).unwrap();
    assert!(AgentReference::load(&root.0).is_err());
}

#[test]
fn incomplete_snapshots_are_ignored_and_older_completed_checkpoints_still_resume() {
    let root = Scratch::new();
    let model = root.0.join("model");
    let checkpoints = root.0.join("checkpoints");
    let mut first = request(&model, 16);
    first.checkpoint_dir = Some(checkpoints.clone());
    train_to_directory(first).unwrap();
    let complete = snapshots(&checkpoints).pop().unwrap();
    assert!(complete.join("complete").is_file());
    let metadata_file = complete.join("checkpoint.json");
    let bytes = fs::read(&metadata_file).unwrap();
    let unfinished = checkpoints.join("snapshot-00000000000000999999-999999");
    fs::create_dir(&unfinished).unwrap();
    fs::write(unfinished.join("checkpoint.json"), &bytes).unwrap();
    fs::write(unfinished.join("trainer.bin"), b"partial").unwrap();
    let mut legacy: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    legacy["format"] = "lechiffre-training-v1".into();
    fs::write(&metadata_file, serde_json::to_vec(&legacy).unwrap()).unwrap();
    fs::remove_file(complete.join("complete")).unwrap();
    let mut resumed = request(&model, 32);
    resumed.resume = Some(checkpoints);
    train_to_directory(resumed).unwrap();
    assert_eq!(
        AgentReference::load(&model).unwrap().metadata.iterations,
        32
    );
    assert!(unfinished.is_dir());
}

#[test]
fn an_unwritable_checkpoint_location_fails_before_training_with_the_path() {
    let root = Scratch::new();
    let blocked = root.0.join("blocked");
    fs::write(&blocked, b"keep this file").unwrap();
    let checkpoints = blocked.join("checkpoints");
    let model = root.0.join("model");
    let mut first = request(&model, 1_000_000);
    first.checkpoint_dir = Some(checkpoints.clone());
    let error = train_to_directory(first).unwrap_err();
    assert!(
        error.contains("Creation du dossier de checkpoints"),
        "{error}"
    );
    assert!(
        error.contains(&checkpoints.display().to_string()),
        "{error}"
    );
    assert!(!model.exists());
    assert_eq!(fs::read(blocked).unwrap(), b"keep this file");
}
