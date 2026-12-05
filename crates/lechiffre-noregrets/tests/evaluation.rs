use lechiffre_noregrets::{
    evaluation::{EvaluationRequest, evaluate},
    rs_agent::AgentReference,
};
use serde_json::json;
use std::{
    fs,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
};

struct Scratch {
    path: PathBuf,
    model_a: PathBuf,
    model_b: PathBuf,
    agents: Vec<PathBuf>,
}
impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "noregrets-evaluate-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        let model_a = path.join("model-a");
        let model_b = path.join("model,b");
        AgentReference::train_for_players(64, 42, 20, 3)
            .unwrap()
            .save(&model_a)
            .unwrap();
        fs::create_dir(&model_b).unwrap();
        for name in ["blueprint.bin", "agent-reference.json"] {
            fs::copy(model_a.join(name), model_b.join(name)).unwrap();
        }
        let mut agents = Vec::new();
        for (i, value) in [
            json!({"type":"calling"}),
            json!({"type":"noregrets","reference":"unused-placeholder"}),
            json!({"type":"random"}),
        ]
        .into_iter()
        .enumerate()
        {
            let file = path.join(format!("agent-{i}.json"));
            fs::write(&file, serde_json::to_vec(&value).unwrap()).unwrap();
            agents.push(file);
        }
        Self {
            path,
            model_a,
            model_b,
            agents,
        }
    }
    fn request(&self, out: &str, threads: usize) -> EvaluationRequest {
        EvaluationRequest {
            references: vec![self.model_a.clone(), self.model_b.clone()],
            agents: self.agents.clone(),
            seeds: vec![123, 125],
            hands: 12,
            permutations: Some(6),
            permutation_seed: 42,
            threads,
            stack: None,
            out: self.path.join(out),
        }
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn identical_models_have_zero_paired_gain_on_all_seeds_and_the_same_budget() {
    let s = Scratch::new();
    let before = fs::read(s.model_a.join("blueprint.bin")).unwrap();
    let summary = evaluate(s.request("results", 3)).unwrap();
    assert!(summary.same_training_budget);
    assert_eq!(summary.scores.len(), 2);
    assert_eq!(summary.seat_orders.len(), 6);
    assert_eq!(summary.scores[0].hands, 144);
    assert_eq!(summary.scores[0].bb_per_100, summary.scores[1].bb_per_100);
    assert_eq!(summary.scores[1].gain_vs_baseline, 0.0);
    assert!(
        summary.scores[1]
            .seed_scores
            .iter()
            .all(|s| s.gain_vs_baseline == 0.0)
    );
    assert_eq!(
        summary.scores[0].stats.decisions,
        summary.scores[1].stats.decisions
    );
    for score in &summary.scores {
        assert_eq!(
            score.stats.decisions,
            score
                .stats
                .diagnostics
                .by_street
                .iter()
                .map(|r| r.all.decisions)
                .sum::<u64>()
        );
        assert!(score.stats.diagnostics.examples.len() <= 24);
    }
    let out = s.path.join("results");
    assert_eq!(
        fs::read_to_string(out.join("results.csv"))
            .unwrap()
            .lines()
            .count(),
        25
    );
    assert_eq!(
        fs::read_to_string(out.join("paired.csv"))
            .unwrap()
            .lines()
            .count(),
        5
    );
    let ranking = fs::read_to_string(out.join("ranking.csv")).unwrap();
    assert_eq!(
        fs::read_to_string(out.join("diagnostics-summary.csv"))
            .unwrap()
            .lines()
            .count(),
        25
    );
    assert_eq!(ranking.lines().count(), 3);
    assert!(ranking.contains("model,b\""));
    let config: serde_json::Value =
        serde_json::from_slice(&fs::read(out.join("configuration.json")).unwrap()).unwrap();
    assert_eq!(config["completed"], true);
    assert!(
        out.join("model-001/seed-123/permutation-001/noregrets-diagnostics.csv")
            .is_file()
    );
    assert_eq!(before, fs::read(s.model_a.join("blueprint.bin")).unwrap());
}

#[test]
fn thread_count_does_not_change_seeded_v4_scores_and_bad_requests_do_not_overwrite_results() {
    let s = Scratch::new();
    let serial = evaluate(s.request("serial", 1)).unwrap();
    let parallel = evaluate(s.request("parallel", 3)).unwrap();
    for (a, b) in serial.scores.iter().zip(&parallel.scores) {
        assert_eq!(a.bb_per_100, b.bb_per_100);
        assert_eq!(a.stats.decisions, b.stats.decisions);
        assert_eq!(a.stats.unseen, b.stats.unseen);
    }
    let original = fs::read(s.path.join("serial/ranking.csv")).unwrap();
    assert!(
        evaluate(s.request("serial", 1))
            .unwrap_err()
            .contains("already exists")
    );
    assert_eq!(
        original,
        fs::read(s.path.join("serial/ranking.csv")).unwrap()
    );
    let mut invalid = s.request("invalid", 1);
    invalid.seeds = vec![123, 123];
    assert!(evaluate(invalid).unwrap_err().contains("distinct"));
    assert!(!s.path.join("invalid").exists());
    let mut invalid = s.request("invalid", 1);
    invalid.permutations = Some(4);
    assert!(evaluate(invalid).unwrap_err().contains("multiple"));
    assert!(!s.path.join("invalid").exists());
}

#[test]
fn evaluate_cli_accepts_multiple_seeds_without_training_a_new_model() {
    let s = Scratch::new();
    let out = s.path.join("cli");
    let result = Command::new(env!("CARGO_BIN_EXE_lechiffre-noregrets"))
        .args(["evaluate", "--references"])
        .arg(&s.model_a)
        .arg(&s.model_b)
        .arg("--agents")
        .args(&s.agents)
        .args([
            "--seeds",
            "123,125",
            "--hands",
            "6",
            "--permutations",
            "3",
            "--threads",
            "2",
            "--out",
        ])
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(out.join("ranking.csv").is_file());
    let summary: serde_json::Value =
        serde_json::from_slice(&fs::read(out.join("summary.json")).unwrap()).unwrap();
    assert_eq!(summary["scores"][0]["hands"], 36);
    assert_eq!(summary["models"][0]["metadata"]["iterations"], 64);
}
