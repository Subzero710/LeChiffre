use lechiffre_noregrets::{
    card_categories,
    evaluation::{EvaluationRequest, evaluate},
    rs_agent::AgentReference,
    training::{TrainRequest, train_to_directory},
};
use noregrets::abstraction::{Abstraction, BucketTable};
use rand::{SeedableRng, rngs::SmallRng};
use serde_json::json;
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
            "lechiffre-categories-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn categories(&self, seed: u64) -> PathBuf {
        let path = self.0.join(format!("categories-{seed}.json"));
        card_categories::learn(&path, 24, seed, 2).unwrap();
        path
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
        stack: Some(12),
        players: Some(3),
        threads: 1,
        checkpoint_dir: None,
        checkpoint_every: None,
        resume: None,
        bucket_table: None,
        card_categories: None,
        out: out.into(),
    }
}

#[test]
fn native_categories_are_reproducible_across_threads_and_invalid_files_are_rejected() {
    let root = Scratch::new();
    let a = root.0.join("a.json");
    let b = root.0.join("b.json");
    let binary = env!("CARGO_BIN_EXE_lechiffre-noregrets");
    for (out, threads) in [(&a, "1"), (&b, "3")] {
        let result = Command::new(binary)
            .args([
                "learn-cards",
                "--samples",
                "24",
                "--seed",
                "42",
                "--threads",
                threads,
                "--out",
            ])
            .arg(out)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }
    let original = fs::read(&a).unwrap();
    assert_eq!(original, fs::read(&b).unwrap());
    let (categories, info) = card_categories::load(&a).unwrap();
    assert_eq!(categories.centroids.flop.len(), 12);
    assert_eq!(categories.centroids.turn.len(), 12);
    assert_eq!(info.samples_per_street, 24);
    assert!(card_categories::learn(&a, 24, 43, 1).is_err());
    assert_eq!(original, fs::read(&a).unwrap());
    assert!(card_categories::learn(&root.0.join("bad.json"), 0, 42, 1).is_err());
    for field in ["config", "centroids", "format"] {
        let mut bad: serde_json::Value = serde_json::from_slice(&original).unwrap();
        match field {
            "config" => bad[field]["postflop_buckets"] = json!(24),
            "centroids" => bad[field]["turn"][0] = json!([0.3, 0.1]),
            _ => bad[field] = json!("unsupported"),
        }
        fs::write(&b, serde_json::to_vec(&bad).unwrap()).unwrap();
        assert!(card_categories::load(&b).is_err());
    }
}

#[test]
fn learned_categories_survive_resume_and_export_without_the_original_category_file() {
    let root = Scratch::new();
    let file = root.categories(42);
    let (categories, info) = card_categories::load(&file).unwrap();
    let model = root.0.join("resumed");
    let mut first = request(&model, 65);
    first.card_categories = Some(file.clone());
    first.checkpoint_every = Some(64);
    train_to_directory(first).unwrap();
    let continuous = root.0.join("continuous");
    let mut fresh = request(&continuous, 129);
    fresh.card_categories = Some(file.clone());
    train_to_directory(fresh).unwrap();
    fs::remove_file(file).unwrap();
    let mut resumed = request(&model, 129);
    resumed.resume = Some(model.join("checkpoints"));
    train_to_directory(resumed).unwrap();
    let loaded = AgentReference::load(&model).unwrap();
    let fresh = AgentReference::load(&continuous).unwrap();
    assert_eq!(loaded.metadata.card_categories, Some(info));
    assert_eq!(
        loaded.policy.blueprint.centroids,
        Some(categories.centroids.clone())
    );
    assert_eq!(loaded.policy.abs.centroids, fresh.policy.abs.centroids);
    assert_eq!(
        loaded.policy.blueprint.strategies,
        fresh.policy.blueprint.strategies
    );
    let cold = Abstraction::with_centroids(categories.config, Some(categories.centroids))
        .with_canonical_sampling();
    let mut rng = SmallRng::seed_from_u64(42);
    for board in [
        &[4, 8, 12][..],
        &[4, 8, 12, 16][..],
        &[4, 8, 12, 16, 20][..],
    ] {
        let bucket = cold.bucket([0, 1], board, &mut rng);
        assert_eq!(loaded.policy.abs.bucket([0, 1], board, &mut rng), bucket);
        let iso: Vec<_> = board.iter().map(|c| c ^ 3).rev().collect();
        assert_eq!(loaded.policy.abs.bucket([2, 3], &iso, &mut rng), bucket);
    }
}

#[test]
fn category_changes_and_mismatched_tables_cannot_reuse_old_regrets_or_replace_baseline() {
    let root = Scratch::new();
    let file = root.categories(42);
    let other = root.categories(43);
    let raw = root.0.join("raw");
    let mut first = request(&raw, 32);
    first.checkpoint_every = Some(32);
    train_to_directory(first).unwrap();
    let original = fs::read(raw.join("blueprint.bin")).unwrap();
    let mut wrong = request(&raw, 64);
    wrong.card_categories = Some(file.clone());
    assert!(train_to_directory(wrong).unwrap_err().contains("new --out"));
    let mut wrong = request(&root.0.join("migrated"), 64);
    wrong.resume = Some(raw.join("checkpoints"));
    wrong.card_categories = Some(file.clone());
    assert!(
        train_to_directory(wrong)
            .unwrap_err()
            .contains("must match")
    );
    assert_eq!(original, fs::read(raw.join("blueprint.bin")).unwrap());

    let model = root.0.join("learned");
    let mut first = request(&model, 32);
    first.card_categories = Some(file.clone());
    first.checkpoint_every = Some(32);
    train_to_directory(first).unwrap();
    let original = fs::read(model.join("blueprint.bin")).unwrap();
    let mut wrong = request(&model, 64);
    wrong.resume = Some(model.join("checkpoints"));
    wrong.card_categories = Some(other);
    assert!(
        train_to_directory(wrong)
            .unwrap_err()
            .contains("must match")
    );

    let (categories, _) = card_categories::load(&file).unwrap();
    let table_file = root.0.join("table.bin");
    let write_table = |centroids| {
        let table = BucketTable {
            cfg: categories.config.clone(),
            centroids,
            entries: vec![],
        };
        let mut bytes = b"LCHBUK01".to_vec();
        bytes.extend(bincode::serialize(&table).unwrap());
        fs::write(&table_file, bytes).unwrap();
    };
    write_table(None);
    let mut wrong = request(&model, 64);
    wrong.resume = Some(model.join("checkpoints"));
    wrong.bucket_table = Some(table_file.clone());
    assert!(
        train_to_directory(wrong)
            .unwrap_err()
            .contains("incompatible precomputed")
    );
    assert_eq!(original, fs::read(model.join("blueprint.bin")).unwrap());
    write_table(Some(categories.centroids.clone()));
    let mut resumed = request(&model, 64);
    resumed.resume = Some(model.join("checkpoints"));
    resumed.card_categories = Some(file);
    resumed.bucket_table = Some(table_file);
    train_to_directory(resumed).unwrap();
    assert_eq!(
        AgentReference::load(&model)
            .unwrap()
            .policy
            .blueprint
            .centroids,
        Some(categories.centroids)
    );
}

#[test]
fn raw_and_learned_models_can_be_evaluated_with_the_same_training_budget() {
    let root = Scratch::new();
    let raw = root.0.join("raw");
    let learned = root.0.join("learned");
    train_to_directory(request(&raw, 32)).unwrap();
    let mut req = request(&learned, 32);
    req.card_categories = Some(root.categories(42));
    train_to_directory(req).unwrap();
    let mut agents = Vec::new();
    for (i, profile) in [
        json!({"type":"noregrets","reference":"unused"}),
        json!({"type":"calling"}),
        json!({"type":"random"}),
    ]
    .iter()
    .enumerate()
    {
        let path = root.0.join(format!("agent-{i}.json"));
        fs::write(&path, serde_json::to_vec(profile).unwrap()).unwrap();
        agents.push(path);
    }
    let out = root.0.join("evaluation");
    let summary = evaluate(EvaluationRequest {
        references: vec![raw, learned],
        agents,
        seeds: vec![123, 125],
        hands: 12,
        permutations: Some(3),
        permutation_seed: 42,
        threads: 2,
        stack: None,
        out: out.clone(),
    })
    .unwrap();
    assert!(summary.same_training_budget);
    assert_eq!(summary.scores.len(), 2);
    assert_eq!(summary.scores[1].hands, 72);
    let config: serde_json::Value =
        serde_json::from_slice(&fs::read(out.join("configuration.json")).unwrap()).unwrap();
    assert!(config.to_string().contains("lechiffre-equity-quantiles-v1"));
    assert!(out.join("diagnostics-summary.csv").is_file());
}
