//! Hierarchical Z0/Z1/Z2 training: ordered public observations (ingestion order).
//!
//! Training is deliberately divided into explicit phases. No profile is used
//! before its observations exist, and G/A gradients use one fixed model snapshot
//! per batch. Versioned hierarchical checkpoints reject all obsolete A/G formats.
mod adaptive;
use adaptive::AdaptiveCampaign;
pub use adaptive::{AdaptiveBlueprintConfig, AdaptiveReplayConfig, VerifiedHandChronology};

use crate::behavioural::checkpoint::{dimension, exact_keys, float_array, number, unsigned};
use crate::behavioural::codebook::action_id;

/// A fixed quadrature budget and independent evaluation stream are part of the
/// v3 scoring contract. They never consume the training checkpoint RNG.
pub const Z2_PRIOR_MARGINAL_SAMPLES: usize = 64;
const VALIDATION_NOISE_SEED: u64 = 0x8c0a_f13e_61ad_90b7;
const V13_CHECKPOINT: &str = "lechiffre.hierarchical.checkpoint.v13-cubic-bb-nll";
const ADAPTIVE_CHECKPOINT: &str = "lechiffre.hierarchical.checkpoint.v14-episodic-joint.v2";
const LOCKED_V13_CHECKPOINT: &str = "lechiffre.hierarchical.checkpoint.v13-locked-analyzer.v1";
const LOCKED_ADAPTIVE_CHECKPOINT: &str = "lechiffre.hierarchical.checkpoint.v14-locked-analyzer.v1";

use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use super::training_data::{
    ExactLegalityProvider, SubjectSample, TrainingDataError, TrainingEpisodeConfig,
    dataset_fingerprint, decode_decision, lookup, sample_subjects, subject_decisions,
};
use super::{BehaviourParquetDataset, DatasetPartitions, EvaluationPartition};
use crate::behavioural::{
    ACTION_COUNT, Adam, AnalyzerAdam, AnalyzerError, AnalyzerGradientBatch,
    BaselineAdaptationConfig, BaselineAdaptationError, BehaviourBlueprint, BehaviourLatentModel,
    BehaviourProfileError, GeneratorError, GeneratorGradientBatch, GeneratorObservation,
    LegalActionSpace, NeuralBehaviourAnalyzer, NeuralBehaviourGenerator, NoiseStream,
    PlayerBaseline, PlayerBaselineAdapter, PlayerBaselineState, ScoringLoss,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HierarchicalPhase {
    Blueprint,
    Personalization,
    Momentary,
}

#[derive(Debug, Clone, PartialEq)]
pub struct HierarchicalEpochReport {
    pub phase: HierarchicalPhase,
    pub decisions: usize,
    /// Optimizer batches: G in Blueprint/Personalization, G and A in classical
    /// Momentary, A only in locked Momentary.
    pub optimizer_steps: usize,
    /// Blueprint: Z0 objective; Personalization: Z1 objective; Momentary: mean
    /// prior/posterior objective. Joint action/sizing/timing NLL, excluding KL.
    pub mean_objective: f64,
    /// The conditional KL is available only for Momentary training.
    pub mean_conditional_kl: Option<f64>,
}

/// Exact chain-rule NLL components on the *same* evaluated decisions.
/// Sizing is conditional on a Bet/Raise and has its own denominator; when no wager is
/// observed, sizing is explicitly absent (not silently assigned zero).
#[derive(Debug, Clone, PartialEq)]
pub struct HierarchicalNllComponents {
    pub action: f64,
    pub sizing: Option<f64>,
    pub timing_log1p_ms: f64,
}

/// Z2 prior is the Monte Carlo marginal likelihood, not G evaluated at E[Z2].
/// Posterior reconstruction is after observing the target, never forecasting.
#[derive(Debug, Clone, PartialEq)]
pub struct HierarchicalValidationReport {
    pub decisions: usize,
    pub wager_decisions: usize,
    pub z2_prior_samples: usize,
    pub history_hands: usize,
    pub z0_action_accuracy: f64,
    pub z1_action_accuracy: f64,
    pub z2_prior_action_accuracy: f64,
    pub z0_predictive_nll: f64,
    pub z1_predictive_nll: f64,
    pub z2_prior_marginal_nll: f64,
    pub z2_posterior_reconstruction_nll: f64,
    pub z0_components: HierarchicalNllComponents,
    pub z1_components: HierarchicalNllComponents,
    pub z2_prior_marginal_components: HierarchicalNllComponents,
    pub mean_conditional_kl: f64,
}

/// Explicit decision mini-batch size for Blueprint and Personalization.
/// Each phase has its own fixed objective.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HierarchicalOptimizationConfig {
    blueprint_batch_decisions: usize,
}

impl HierarchicalOptimizationConfig {
    pub fn new(blueprint_batch_decisions: usize) -> Result<Self, HierarchicalTrainingError> {
        if blueprint_batch_decisions == 0 {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        Ok(Self {
            blueprint_batch_decisions,
        })
    }

    fn checkpoint_value(self) -> Value {
        json!({"blueprint_batch_decisions":self.blueprint_batch_decisions})
    }

    fn from_checkpoint(v: &Value) -> Result<Self, String> {
        exact_keys(v, &["blueprint_batch_decisions"])?;
        Self::new(dimension(&v["blueprint_batch_decisions"])?).map_err(|e| e.to_string())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ReferenceValidationReport {
    pub decisions: usize,
    pub wager_decisions: usize,
    pub predictive_nll: f64,
    pub components: HierarchicalNllComponents,
    pub action_accuracy: f64,
}

/// Contains one global blueprint, one shared A and G, and their optimizers.
/// Individual Z1 persistence is separate from shared A/G/Z0 checkpoints.
#[derive(Debug, Clone)]
pub struct HierarchicalTrainer {
    blueprint: BehaviourBlueprint,
    generator: NeuralBehaviourGenerator,
    analyzer: NeuralBehaviourAnalyzer,
    generator_adam: Adam,
    analyzer_adam: AnalyzerAdam,
    baseline_config: BaselineAdaptationConfig,
    blueprint_learning_rate: f64,
    beta_kl: f64,
    optimization: HierarchicalOptimizationConfig,
    noise: NoiseStream,
    blueprint_epochs: u64,
    personalization_epochs: u64,
    momentary_epochs: u64,
    last_episode: Option<TrainingEpisodeConfig>,
    manifest_fingerprint: Option<String>,
    legality_fingerprint: Option<String>,
    last_subjects: Vec<u64>,
    dataset_fingerprint: Option<String>,
    adaptive_campaign: Option<AdaptiveCampaign>,
    locked_analyzer: Option<LockedAnalyzerProgress>,
}

/// Separate post-campaign progress; the original campaign remains immutable.
#[derive(Debug, Clone)]
struct LockedAnalyzerProgress {
    source_model_id: String,
    frozen_state_id: String,
    chronology_fingerprint: String,
    epochs: u64,
    optimizer_steps: u64,
}

impl LockedAnalyzerProgress {
    fn value(&self) -> Value {
        json!({
            "source_model_id": self.source_model_id,
            "frozen_state_id": self.frozen_state_id,
            "chronology_fingerprint": self.chronology_fingerprint,
            "epochs": self.epochs,
            "optimizer_steps": self.optimizer_steps,
        })
    }

    fn from_value(value: &Value, adaptive: bool) -> Result<Self, HierarchicalTrainingError> {
        let bad = HierarchicalTrainingError::InvalidCheckpoint;
        exact_keys(
            value,
            &[
                "source_model_id",
                "frozen_state_id",
                "chronology_fingerprint",
                "epochs",
                "optimizer_steps",
            ],
        )
        .map_err(bad)?;
        let hex_id = |v: &Value| {
            v.as_str()
                .filter(|s| s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                .map(str::to_owned)
                .ok_or_else(|| bad("invalid locked Analyzer fingerprint".into()))
        };
        let prefix = if adaptive {
            "hierarchical-v14-episodic-joint-"
        } else {
            "hierarchical-v13-cubic-bb-nll-"
        };
        let source_model_id = value["source_model_id"]
            .as_str()
            .filter(|s| {
                s.strip_prefix(prefix)
                    .is_some_and(|id| id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()))
            })
            .ok_or_else(|| bad("invalid locked Analyzer source model id".into()))?
            .to_owned();
        let epochs = unsigned(&value["epochs"]).map_err(bad)?;
        let optimizer_steps = unsigned(&value["optimizer_steps"]).map_err(bad)?;
        if epochs == 0 || optimizer_steps < epochs {
            return Err(bad("invalid locked Analyzer progress".into()));
        }
        Ok(Self {
            source_model_id,
            frozen_state_id: hex_id(&value["frozen_state_id"])?,
            chronology_fingerprint: hex_id(&value["chronology_fingerprint"])?,
            epochs,
            optimizer_steps,
        })
    }
}

fn checkpoint_fingerprint(data: &[u8]) -> String {
    let mut hash = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d_u128;
    const PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;
    for &byte in data {
        hash = (hash ^ u128::from(byte)).wrapping_mul(PRIME);
    }
    format!("{hash:032x}")
}

/// The predictive action Fisher, averaged over pre-action contexts at Z0.
/// Coordinates are standardized by the original prior standard deviations.
struct ActionFisherWhitening {
    transform: Vec<Vec<f64>>,
    spectrum: Vec<f64>,
    scale: f64,
    residual: f64,
}

/// Accumulate the exact conditional expectation over all legal actions.
/// An observed action is never substituted for that expectation.
#[allow(clippy::needless_range_loop)]
fn accumulate_action_fisher(
    generator: &NeuralBehaviourGenerator,
    profile: &crate::behavioural::BehaviourProfile,
    std: &[f32],
    observation: &GeneratorObservation,
    legal: &LegalActionSpace,
    gram: &mut [Vec<f64>],
) -> Result<(), HierarchicalTrainingError> {
    for (probability, score) in
        generator.predictive_action_scores_encoded(profile, observation, legal)?
    {
        let standardized: Vec<f64> = score
            .iter()
            .zip(std)
            .map(|(g, s)| g * f64::from(*s))
            .collect();
        for i in 0..std.len() {
            for j in 0..=i {
                let value = probability * standardized[i] * standardized[j];
                gram[i][j] += value;
                if i != j {
                    gram[j][i] += value;
                }
            }
        }
    }
    Ok(())
}

fn mean_fisher(gram: &mut [Vec<f64>], count: usize) -> Result<(), HierarchicalTrainingError> {
    if count == 0 {
        return Err(HierarchicalTrainingError::EmptyTraining);
    }
    for row in gram {
        for x in row {
            *x /= count as f64;
            if !x.is_finite() {
                return Err(HierarchicalTrainingError::NonFiniteUpdate);
            }
        }
    }
    Ok(())
}

#[allow(clippy::needless_range_loop)] // Jacobi rotations update indexed rows and columns.
fn symmetric_eigensystem(
    mut a: Vec<Vec<f64>>,
) -> Result<(Vec<f64>, Vec<Vec<f64>>), HierarchicalTrainingError> {
    let d = a.len();
    let mut v = vec![vec![0.0; d]; d];
    for (i, r) in v.iter_mut().enumerate() {
        r[i] = 1.0;
    }
    let tolerance = 1e-15;
    let mut converged = false;
    for _ in 0..100 {
        let mut off: f64 = 0.0;
        for p in 0..d {
            for q in p + 1..d {
                let apq = a[p][q];
                off = off.max(apq.abs());
                if apq.abs() <= tolerance {
                    continue;
                }
                let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = (if tau >= 0.0 { 1.0 } else { -1.0 }) / (tau.abs() + tau.hypot(1.0));
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p][p] -= t * apq;
                a[q][q] += t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for k in 0..d {
                    if k != p && k != q {
                        let x = a[k][p];
                        let y = a[k][q];
                        a[k][p] = c * x - s * y;
                        a[p][k] = a[k][p];
                        a[k][q] = s * x + c * y;
                        a[q][k] = a[k][q];
                    }
                    let x = v[k][p];
                    let y = v[k][q];
                    v[k][p] = c * x - s * y;
                    v[k][q] = s * x + c * y;
                }
            }
        }
        if off <= tolerance {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(HierarchicalTrainingError::InvalidFisherGeometry(
            "eigensolver did not converge",
        ));
    }
    let eigen = (0..d).map(|i| a[i][i]).collect();
    Ok((eigen, v))
}

impl ActionFisherWhitening {
    #[allow(clippy::needless_range_loop)] // Dense indexed matrix products and Jacobi rotations.
    fn from_fisher(gram: &[Vec<f64>]) -> Result<Self, HierarchicalTrainingError> {
        let d = gram.len();
        if d == 0
            || gram
                .iter()
                .any(|r| r.len() != d || r.iter().any(|x| !x.is_finite()))
        {
            return Err(HierarchicalTrainingError::InvalidFisherGeometry(
                "invalid Fisher matrix",
            ));
        }
        let scale2 = (0..d).map(|i| gram[i][i]).sum::<f64>() / d as f64;
        if !scale2.is_finite() || scale2 <= 0.0 {
            return Err(HierarchicalTrainingError::InvalidFisherGeometry(
                "nonpositive mean Fisher eigenvalue",
            ));
        }
        if (0..d).any(|i| (0..d).any(|j| (gram[i][j] - gram[j][i]).abs() > 1e-14 * scale2)) {
            return Err(HierarchicalTrainingError::InvalidFisherGeometry(
                "nonsymmetric Fisher matrix",
            ));
        }
        // Normalize for the eigensolver; the transform preserves trace(F)/d.
        let a: Vec<Vec<f64>> = gram
            .iter()
            .map(|r| r.iter().map(|x| x / scale2).collect())
            .collect();
        let (eigen, v) = symmetric_eigensystem(a)?;
        // Reject missing or numerically unresolved directions. No ridge,
        // eigenvalue floor, pseudoinverse or identity substitution.
        if eigen.iter().any(|x| !x.is_finite() || *x <= 1e-12) {
            return Err(HierarchicalTrainingError::InvalidFisherGeometry(
                "rank-deficient or ill-conditioned action Fisher",
            ));
        }
        let scale = scale2.sqrt();
        let transform: Vec<Vec<f64>> = (0..d)
            .map(|i| {
                (0..d)
                    .map(|j| (0..d).map(|k| v[i][k] / eigen[k].sqrt() * v[j][k]).sum())
                    .collect()
            })
            .collect();
        let corrected = Self::congruence(gram, &transform)?;
        let mut residual: f64 = 0.0;
        for i in 0..d {
            for j in 0..d {
                let actual = corrected[i][j];
                let target = if i == j { scale2 } else { 0.0 };
                if !actual.is_finite() {
                    return Err(HierarchicalTrainingError::NonFiniteUpdate);
                }
                residual = residual.max((actual - target).abs() / scale2);
            }
        }
        if !residual.is_finite() || residual > 1e-8 {
            return Err(HierarchicalTrainingError::InvalidFisherGeometry(
                "whitening residual exceeds 1e-8",
            ));
        }
        let mut spectrum: Vec<f64> = eigen.iter().map(|x| x * scale2).collect();
        spectrum.sort_by(|a, b| b.total_cmp(a));
        Ok(Self {
            transform,
            spectrum,
            scale,
            residual,
        })
    }

    /// T^T F T; used on Train and independently on held-out contexts.
    fn congruence(
        gram: &[Vec<f64>],
        t: &[Vec<f64>],
    ) -> Result<Vec<Vec<f64>>, HierarchicalTrainingError> {
        let d = gram.len();
        let ft: Vec<Vec<f64>> = (0..d)
            .map(|i| {
                (0..d)
                    .map(|j| (0..d).map(|k| gram[i][k] * t[k][j]).sum())
                    .collect()
            })
            .collect();
        let corrected: Vec<Vec<f64>> = (0..d)
            .map(|i| {
                (0..d)
                    .map(|j| (0..d).map(|k| t[k][i] * ft[k][j]).sum())
                    .collect()
            })
            .collect();
        if corrected.iter().flatten().any(|x| !x.is_finite()) {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        Ok(corrected)
    }

    fn profile(
        &self,
        blueprint: &BehaviourBlueprint,
        generator: &NeuralBehaviourGenerator,
        u: &[f64],
    ) -> Result<crate::behavioural::BehaviourProfile, HierarchicalTrainingError> {
        if u.len() != self.transform.len()
            || u.len() != blueprint.centre().dimension()
            || u.iter().any(|x| !x.is_finite())
        {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        // Copy Z0 verbatim at initialization; do not recompute the shared model.
        if u.iter().all(|&x| x == 0.0) {
            return Ok(blueprint.centre().clone());
        }
        let z = self
            .transform
            .iter()
            .zip(blueprint.centre().as_slice())
            .zip(blueprint.prior_std())
            .map(|((r, &z0), &std)| {
                (f64::from(z0) + f64::from(std) * r.iter().zip(u).map(|(a, b)| a * b).sum::<f64>())
                    as f32
            })
            .collect();
        Ok(generator.latent_config().profile(z)?)
    }

    fn pullback(&self, gradient: &[f64], std: &[f32]) -> Vec<f64> {
        // g_u = (diag(std) T)^T g_z.
        (0..self.transform.len())
            .map(|j| {
                self.transform
                    .iter()
                    .zip(gradient)
                    .zip(std)
                    .map(|((r, g), s)| r[j] * g * f64::from(*s))
                    .sum()
            })
            .collect()
    }

    fn advance(
        &self,
        blueprint: &BehaviourBlueprint,
        generator: &NeuralBehaviourGenerator,
        config: BaselineAdaptationConfig,
        u: &mut [f64],
        precision: &mut [f64],
        rows: &[(GeneratorObservation, LegalActionSpace)],
    ) -> Result<(), HierarchicalTrainingError> {
        if rows.is_empty() {
            return Err(HierarchicalTrainingError::EmptyTraining);
        }
        let z = self.profile(blueprint, generator, u)?;
        let d = u.len();
        let mut mean = vec![0.0; d];
        let mut square = vec![0.0; d];
        for (obs, legal) in rows {
            let loss = generator.evaluate_observation_encoded(&z, obs, legal)?;
            let raw: Vec<f64> = loss.latent_gradient.into_iter().map(f64::from).collect();
            let g = self.pullback(&raw, blueprint.prior_std());
            for i in 0..d {
                mean[i] += g[i];
                square[i] += g[i] * g[i];
            }
        }
        let n = rows.len() as f64;
        let limit = config.max_step_prior_std();
        let mut next_u = u.to_vec();
        let mut next_p = precision.to_vec();
        for i in 0..d {
            next_p[i] += square[i] / n;
            next_u[i] += (-config.learning_rate() * mean[i] / n / next_p[i]).clamp(-limit, limit);
            if !next_p[i].is_finite() || next_p[i] <= 0.0 || !next_u[i].is_finite() {
                return Err(HierarchicalTrainingError::NonFiniteUpdate);
            }
        }
        self.profile(blueprint, generator, &next_u)?;
        u.copy_from_slice(&next_u);
        precision.copy_from_slice(&next_p);
        Ok(())
    }
}

impl HierarchicalTrainer {
    /// All hyperparameters and the initial population prior are explicit.
    /// The initial Z0 is not a pretrained population model. Use
    /// `train_blueprint_epoch` before personalizing anyone.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        blueprint: BehaviourBlueprint,
        generator: NeuralBehaviourGenerator,
        analyzer: NeuralBehaviourAnalyzer,
        generator_adam: Adam,
        analyzer_adam: AnalyzerAdam,
        baseline_config: BaselineAdaptationConfig,
        blueprint_learning_rate: f64,
        beta_kl: f64,
        optimization: HierarchicalOptimizationConfig,
        noise_seed: u64,
    ) -> Result<Self, HierarchicalTrainingError> {
        if generator.latent_config() != analyzer.latent_config()
            || generator.latent_config().dimension() != blueprint.centre().dimension()
        {
            return Err(HierarchicalTrainingError::LatentDimensionMismatch);
        }
        if !blueprint_learning_rate.is_finite()
            || blueprint_learning_rate <= 0.0
            || !beta_kl.is_finite()
            || beta_kl <= 0.0
        {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        let noise = NoiseStream::new(noise_seed)?;
        Ok(Self {
            blueprint,
            generator,
            analyzer,
            generator_adam,
            analyzer_adam,
            baseline_config,
            blueprint_learning_rate,
            beta_kl,
            optimization,
            noise,
            blueprint_epochs: 0,
            personalization_epochs: 0,
            momentary_epochs: 0,
            last_episode: None,
            manifest_fingerprint: None,
            legality_fingerprint: None,
            last_subjects: Vec::new(),
            dataset_fingerprint: None,
            adaptive_campaign: None,
            locked_analyzer: None,
        })
    }

    pub fn blueprint(&self) -> &BehaviourBlueprint {
        &self.blueprint
    }
    pub fn generator(&self) -> &NeuralBehaviourGenerator {
        &self.generator
    }
    pub fn analyzer(&self) -> &NeuralBehaviourAnalyzer {
        &self.analyzer
    }
    pub fn completed_epochs(&self) -> (u64, u64, u64) {
        (
            self.blueprint_epochs,
            self.personalization_epochs,
            self.momentary_epochs,
        )
    }

    pub fn baseline_config(&self) -> BaselineAdaptationConfig {
        self.baseline_config
    }

    pub fn is_locked_analyzer(&self) -> bool {
        self.locked_analyzer.is_some()
    }

    /// In locked mode the complete baseline, including uncertainty and history
    /// count, is identical for every player and every decision.
    pub fn locked_player_baseline(&self) -> Result<PlayerBaseline, HierarchicalTrainingError> {
        if !self.is_locked_analyzer() {
            return Err(HierarchicalTrainingError::InvalidPhaseOrHistory);
        }
        Ok(PlayerBaseline::from_blueprint(&self.blueprint))
    }

    fn frozen_state_id(&self) -> Result<String, HierarchicalTrainingError> {
        let data = serde_json::to_vec(&json!({
            "z0": self.blueprint.centre().as_slice(),
            "prior_std": self.blueprint.prior_std(),
            "generator": self.generator.checkpoint_value(),
            "generator_adam": self.generator_adam.checkpoint_value(),
        }))?;
        Ok(checkpoint_fingerprint(&data))
    }

    pub fn training_episode(&self) -> Option<TrainingEpisodeConfig> {
        self.last_episode
    }
    pub fn training_subjects(&self) -> &[u64] {
        &self.last_subjects
    }

    fn bind_training_context(
        &mut self,
        dataset: &BehaviourParquetDataset,
        subjects: &[u64],
        partitions: &DatasetPartitions,
        episode: TrainingEpisodeConfig,
    ) -> Result<(), HierarchicalTrainingError> {
        let fingerprint = dataset_fingerprint(dataset);
        let legality = dataset.legality_fingerprint()?.to_owned();
        if self
            .dataset_fingerprint
            .as_ref()
            .is_some_and(|expected| expected != &fingerprint)
        {
            return Err(HierarchicalTrainingError::DatasetChanged);
        }
        partitions
            .verify_dataset(dataset)
            .map_err(|_| HierarchicalTrainingError::TrainingPartitionChanged)?;
        let manifest = partitions.manifest_fingerprint();
        selected_subjects(dataset, subjects)?;
        if let Some(expected) = &self.dataset_fingerprint {
            if expected != &fingerprint {
                return Err(HierarchicalTrainingError::DatasetChanged);
            }
            if self.manifest_fingerprint.as_deref() != Some(manifest)
                || self.legality_fingerprint.as_deref() != Some(&legality)
                || self.last_episode != Some(episode)
                || self.last_subjects != subjects
            {
                return Err(HierarchicalTrainingError::TrainingPartitionChanged);
            }
        } else {
            self.dataset_fingerprint = Some(fingerprint);
            self.manifest_fingerprint = Some(manifest.to_owned());
            self.legality_fingerprint = Some(legality);
            self.last_episode = Some(episode);
            self.last_subjects = subjects.to_vec();
        }
        Ok(())
    }

    /// A persisted Z1 update must use the same dataset and exact legal action
    /// bounds as the global checkpoint, even though it does not need the split.
    pub fn verify_dataset_legality(
        &self,
        dataset: &BehaviourParquetDataset,
    ) -> Result<(), HierarchicalTrainingError> {
        if self.dataset_fingerprint.as_deref() != Some(dataset_fingerprint(dataset).as_str()) {
            return Err(HierarchicalTrainingError::DatasetChanged);
        }
        if self.legality_fingerprint.as_deref() != Some(dataset.legality_fingerprint()?) {
            return Err(HierarchicalTrainingError::TrainingPartitionChanged);
        }
        Ok(())
    }

    fn check_evaluation_dataset(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
    ) -> Result<(), HierarchicalTrainingError> {
        if self.blueprint_epochs == 0 {
            return Err(HierarchicalTrainingError::NotTrained);
        }
        self.verify_dataset_legality(dataset)?;
        partitions
            .verify_dataset(dataset)
            .map_err(|_| HierarchicalTrainingError::TrainingPartitionChanged)?;
        if self.manifest_fingerprint.as_deref() != Some(partitions.manifest_fingerprint()) {
            return Err(HierarchicalTrainingError::TrainingPartitionChanged);
        }
        Ok(())
    }

    /// Stable identifier for the exact shared learned model (Z0, A, G and adaptation policy).
    /// FNV-128 detects accidental model mismatches; it is not a cryptographic signature.
    pub fn model_id(&self) -> Result<String, HierarchicalTrainingError> {
        let version = match (
            self.baseline_config.uses_isotropic_precision(),
            self.is_locked_analyzer(),
        ) {
            (true, true) => "v14-episodic-joint-locked-analyzer-v1",
            (false, true) => "v13-cubic-bb-nll-locked-analyzer-v1",
            (true, false) => "v14-episodic-joint",
            (false, false) => "v13-cubic-bb-nll",
        };
        let data = serde_json::to_vec(&json!({
            "format":format!("lechiffre.hierarchical.model.{version}"),
            "z0":self.blueprint.centre().as_slice(),
            "prior_std":self.blueprint.prior_std(),
            "generator":self.generator.checkpoint_value(),
            "analyzer":self.analyzer.checkpoint_value(),
            "baseline_learning_rate":self.baseline_config.learning_rate(),
            "baseline_max_step":self.baseline_config.max_step_prior_std(),
        }))?;
        Ok(format!(
            "hierarchical-{version}-{}",
            checkpoint_fingerprint(&data)
        ))
    }

    /// Hierarchical-only checkpoint. Exact model, optimizer, RNG, phase, and dataset provenance.
    pub fn save_checkpoint(&self, path: impl AsRef<Path>) -> Result<(), HierarchicalTrainingError> {
        if self.blueprint_epochs == 0 {
            return Err(HierarchicalTrainingError::NotTrained);
        }
        let mut value = json!({
            "format":V13_CHECKPOINT,
            "model_id":self.model_id()?,
            "blueprint":{"centre":self.blueprint.centre().as_slice(),
                         "prior_std":self.blueprint.prior_std()},
            "generator":self.generator.checkpoint_value(),
            "analyzer":self.analyzer.checkpoint_value(),
            "generator_adam":self.generator_adam.checkpoint_value(),
            "analyzer_adam":self.analyzer_adam.checkpoint_value(),
            "baseline_config":{"learning_rate":self.baseline_config.learning_rate(),
                               "max_step_prior_std":self.baseline_config.max_step_prior_std()},
            "blueprint_learning_rate":self.blueprint_learning_rate,
            "beta_kl":self.beta_kl,
            "optimization":self.optimization.checkpoint_value(),
            "rng_state":self.noise.state,
            "epochs":{"blueprint":self.blueprint_epochs,"personalization":self.personalization_epochs,
                      "momentary":self.momentary_epochs},
            "training_episode":self.last_episode.ok_or(HierarchicalTrainingError::NotTrained)?.checkpoint_value(),
            "manifest_fingerprint":self.manifest_fingerprint.as_ref().ok_or(HierarchicalTrainingError::NotTrained)?,
            "legality_fingerprint":self.legality_fingerprint.as_ref().ok_or(HierarchicalTrainingError::NotTrained)?,
            "subjects":self.last_subjects,
            "dataset_fingerprint":self.dataset_fingerprint.as_ref().ok_or(HierarchicalTrainingError::NotTrained)?,
        });
        if let Some(campaign) = &self.adaptive_campaign {
            value["format"] = json!(ADAPTIVE_CHECKPOINT);
            value["adaptive_campaign"] = campaign.value();
        }
        if let Some(progress) = &self.locked_analyzer {
            if progress.frozen_state_id != self.frozen_state_id()? {
                return Err(HierarchicalTrainingError::InvalidCheckpoint(
                    "locked Analyzer changed Z0, G or G optimizer".into(),
                ));
            }
            value["format"] = json!(if self.adaptive_campaign.is_some() {
                LOCKED_ADAPTIVE_CHECKPOINT
            } else {
                LOCKED_V13_CHECKPOINT
            });
            value["locked_analyzer"] = progress.value();
        }
        let destination = path.as_ref();
        if destination.exists() {
            return Err(HierarchicalTrainingError::CheckpointAlreadyExists(
                destination.to_path_buf(),
            ));
        }
        let mut temporary = destination.as_os_str().to_os_string();
        temporary.push(".inprogress");
        let temporary = PathBuf::from(temporary);
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        let result = (|| -> Result<(), HierarchicalTrainingError> {
            serde_json::to_writer_pretty(&mut file, &value)?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            fs::hard_link(&temporary, destination)?;
            Ok(())
        })();
        drop(file);
        let removed = fs::remove_file(&temporary);
        result?;
        removed?;
        Ok(())
    }

    pub fn load_checkpoint(path: impl AsRef<Path>) -> Result<Self, HierarchicalTrainingError> {
        let value: Value = serde_json::from_reader(File::open(path)?)?;
        let bad = HierarchicalTrainingError::InvalidCheckpoint;
        let (adaptive, locked) = match value["format"].as_str() {
            Some(V13_CHECKPOINT) => (false, false),
            Some(ADAPTIVE_CHECKPOINT) => (true, false),
            Some(LOCKED_V13_CHECKPOINT) => (false, true),
            Some(LOCKED_ADAPTIVE_CHECKPOINT) => (true, true),
            _ => {
                return Err(bad(format!(
                    "expected {V13_CHECKPOINT}, {ADAPTIVE_CHECKPOINT}, \
                     {LOCKED_V13_CHECKPOINT} or {LOCKED_ADAPTIVE_CHECKPOINT}"
                )));
            }
        };
        let mut keys = vec![
            "format",
            "model_id",
            "blueprint",
            "generator",
            "analyzer",
            "generator_adam",
            "analyzer_adam",
            "baseline_config",
            "blueprint_learning_rate",
            "beta_kl",
            "optimization",
            "rng_state",
            "epochs",
            "training_episode",
            "manifest_fingerprint",
            "legality_fingerprint",
            "subjects",
            "dataset_fingerprint",
        ];
        if adaptive {
            keys.push("adaptive_campaign");
        }
        if locked {
            keys.push("locked_analyzer");
        }
        exact_keys(&value, &keys).map_err(bad)?;
        exact_keys(&value["blueprint"], &["centre", "prior_std"]).map_err(bad)?;
        exact_keys(
            &value["baseline_config"],
            &["learning_rate", "max_step_prior_std"],
        )
        .map_err(bad)?;
        exact_keys(
            &value["epochs"],
            &["blueprint", "personalization", "momentary"],
        )
        .map_err(bad)?;
        let generator =
            NeuralBehaviourGenerator::from_checkpoint(&value["generator"]).map_err(bad)?;
        let analyzer = NeuralBehaviourAnalyzer::from_checkpoint(&value["analyzer"]).map_err(bad)?;
        let config = generator.latent_config();
        let floats = |field: &Value| -> Result<Vec<f32>, HierarchicalTrainingError> {
            float_array(field)
                .map_err(bad)?
                .into_iter()
                .map(|v| {
                    let v = v as f32;
                    if !v.is_finite() {
                        Err(bad("latent value outside f32 range".into()))
                    } else {
                        Ok(v)
                    }
                })
                .collect()
        };
        let blueprint = BehaviourBlueprint::new(
            config.profile(floats(&value["blueprint"]["centre"])?)?,
            floats(&value["blueprint"]["prior_std"])?,
        )?;
        let gopt = Adam::from_checkpoint(&value["generator_adam"], &generator).map_err(bad)?;
        let aopt =
            AnalyzerAdam::from_checkpoint(&value["analyzer_adam"], &analyzer).map_err(bad)?;
        let baseline_lr = number(&value["baseline_config"]["learning_rate"]).map_err(bad)?;
        let baseline_limit =
            number(&value["baseline_config"]["max_step_prior_std"]).map_err(bad)?;
        let baseline_config = if adaptive {
            BaselineAdaptationConfig::isotropic(baseline_lr, baseline_limit)?
        } else {
            BaselineAdaptationConfig::new(baseline_lr, baseline_limit)?
        };
        let optimization =
            HierarchicalOptimizationConfig::from_checkpoint(&value["optimization"]).map_err(bad)?;
        let mut trainer = Self::new(
            blueprint,
            generator,
            analyzer,
            gopt,
            aopt,
            baseline_config,
            number(&value["blueprint_learning_rate"]).map_err(bad)?,
            number(&value["beta_kl"]).map_err(bad)?,
            optimization,
            unsigned(&value["rng_state"]).map_err(bad)?,
        )?;
        let epochs = &value["epochs"];
        trainer.blueprint_epochs = unsigned(&epochs["blueprint"]).map_err(bad)?;
        trainer.personalization_epochs = unsigned(&epochs["personalization"]).map_err(bad)?;
        trainer.momentary_epochs = unsigned(&epochs["momentary"]).map_err(bad)?;
        trainer.last_episode =
            Some(TrainingEpisodeConfig::from_checkpoint(&value["training_episode"]).map_err(bad)?);
        trainer.manifest_fingerprint = Some(
            value["manifest_fingerprint"]
                .as_str()
                .filter(|s| s.len() == 32 && s.bytes().all(|c| c.is_ascii_hexdigit()))
                .ok_or_else(|| bad("invalid manifest fingerprint".into()))?
                .to_owned(),
        );
        trainer.legality_fingerprint = Some(
            value["legality_fingerprint"]
                .as_str()
                .filter(|s| s.len() == 32 && s.bytes().all(|c| c.is_ascii_hexdigit()))
                .ok_or_else(|| bad("invalid exact legality fingerprint".into()))?
                .to_owned(),
        );
        trainer.last_subjects = value["subjects"]
            .as_array()
            .ok_or_else(|| bad("subjects must be an array".into()))?
            .iter()
            .map(|v| unsigned(v).map_err(bad))
            .collect::<Result<Vec<_>, _>>()?;
        trainer.dataset_fingerprint = Some(
            value["dataset_fingerprint"]
                .as_str()
                .filter(|s| s.len() == 32 && s.bytes().all(|c| c.is_ascii_hexdigit()))
                .ok_or_else(|| bad("invalid dataset fingerprint".into()))?
                .to_owned(),
        );
        let mut original_momentary = trainer.momentary_epochs;
        let mut original_analyzer_steps = trainer.analyzer_adam.steps();
        if locked {
            let progress = LockedAnalyzerProgress::from_value(&value["locked_analyzer"], adaptive)?;
            original_momentary = original_momentary
                .checked_sub(progress.epochs)
                .ok_or_else(|| bad("inconsistent locked Analyzer epochs".into()))?;
            original_analyzer_steps = original_analyzer_steps
                .checked_sub(progress.optimizer_steps)
                .ok_or_else(|| bad("inconsistent locked Analyzer optimizer steps".into()))?;
            if progress.frozen_state_id != trainer.frozen_state_id()? {
                return Err(bad("locked Analyzer frozen state mismatch".into()));
            }
            if !adaptive
                && ((original_momentary == 0 && original_analyzer_steps != 0)
                    || original_analyzer_steps < original_momentary)
            {
                return Err(bad("inconsistent source Analyzer progress".into()));
            }
            trainer.locked_analyzer = Some(progress);
        }
        if adaptive {
            let campaign = AdaptiveCampaign::from_value(&value["adaptive_campaign"])?;
            if !campaign.matches_epochs((
                trainer.blueprint_epochs,
                trainer.personalization_epochs,
                original_momentary,
            )) || trainer.generator_adam.steps() == 0
                || !campaign.matches_optimizer_steps(
                    trainer.generator_adam.steps(),
                    original_analyzer_steps,
                )
                || trainer.locked_analyzer.as_ref().is_some_and(|progress| {
                    !campaign.matches_chronology(&progress.chronology_fingerprint)
                })
            {
                return Err(bad("inconsistent sealed campaign progress".into()));
            }
            trainer.adaptive_campaign = Some(campaign);
        }
        if trainer.blueprint_epochs == 0
            || (!adaptive && original_momentary > 0 && trainer.personalization_epochs == 0)
            || trainer.last_subjects.is_empty()
            || trainer
                .last_subjects
                .iter()
                .copied()
                .collect::<HashSet<_>>()
                .len()
                != trainer.last_subjects.len()
        {
            return Err(bad("inconsistent training progress".into()));
        }
        if value["model_id"].as_str() != Some(trainer.model_id()?.as_str()) {
            return Err(bad("shared model fingerprint mismatch".into()));
        }
        Ok(trainer)
    }

    /// Population pretraining: only globally verified Train hands contribute. Update Z0 as an explicit learned latent vector alongside G.
    /// The prior standard deviation remains an explicitly supplied hyperparameter,
    /// not a calibrated population dispersion estimate.
    pub fn train_blueprint_epoch<P: ExactLegalityProvider>(
        &mut self,
        dataset: &BehaviourParquetDataset,
        subjects: &[u64],
        partitions: &DatasetPartitions,
        episode: TrainingEpisodeConfig,
        provider: &mut P,
    ) -> Result<HierarchicalEpochReport, HierarchicalTrainingError> {
        if self.baseline_config.uses_isotropic_precision() {
            return Err(HierarchicalTrainingError::TrainingPhaseCompleted);
        }
        if self.personalization_epochs > 0 || self.momentary_epochs > 0 {
            return Err(HierarchicalTrainingError::TrainingPhaseCompleted);
        }
        let mut working = self.clone();
        working.bind_training_context(dataset, subjects, partitions, episode)?;
        let mut memberships = dataset
            .subjects
            .iter()
            .flat_map(|(&id, rows)| rows.iter().map(move |row| (id, row)))
            .filter(|(_, row)| partitions.contains_train(dataset.hands[row.hand_slot].hand_index))
            .collect::<Vec<_>>();
        memberships
            .sort_unstable_by_key(|(id, row)| (dataset.hands[row.hand_slot].hand_index, *id));
        let mut batch = GeneratorGradientBatch::new(&working.generator);
        let mut decisions = 0usize;
        let mut optimizer_steps = 0usize;
        let mut objective_sum = 0.0;
        for (id, membership) in memberships {
            let hand = &dataset.hands[membership.hand_slot];
            let observed = hand.materialize(membership.subject_position);
            for row in subject_decisions(&observed) {
                let observation = decode_decision(&observed, row)?;
                let legal = lookup(provider, id, &observed, row)?;
                batch.accumulate_snapshot_encoded(
                    working.blueprint.centre(),
                    &observation,
                    &legal,
                )?;
                if batch.len() == working.optimization.blueprint_batch_decisions {
                    decisions += batch.len();
                    objective_sum += working.apply_blueprint_batch(batch)?;
                    optimizer_steps += 1;
                    batch = GeneratorGradientBatch::new(&working.generator);
                }
            }
        }
        if !batch.is_empty() {
            decisions += batch.len();
            objective_sum += working.apply_blueprint_batch(batch)?;
            optimizer_steps += 1;
        }
        if decisions == 0 {
            return Err(HierarchicalTrainingError::EmptyTraining);
        }
        if !objective_sum.is_finite() {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        let expected_decisions: usize = dataset
            .hands
            .iter()
            .filter(|hand| partitions.contains_train(hand.hand_index))
            .map(|hand| hand.sequence_indexes.len())
            .sum();
        if decisions != expected_decisions {
            return Err(HierarchicalTrainingError::PopulationCoverageMismatch {
                expected: expected_decisions,
                observed: decisions,
            });
        }
        working.blueprint_epochs = working
            .blueprint_epochs
            .checked_add(1)
            .ok_or(HierarchicalTrainingError::CountOverflow)?;
        *self = working;
        Ok(HierarchicalEpochReport {
            phase: HierarchicalPhase::Blueprint,
            decisions,
            optimizer_steps,
            mean_objective: objective_sum / decisions as f64,
            mean_conditional_kl: None,
        })
    }

    /// One coherent G/Z0 step. Called only on the private epoch copy.
    fn apply_blueprint_batch(
        &mut self,
        batch: GeneratorGradientBatch,
    ) -> Result<f64, HierarchicalTrainingError> {
        let mean = batch.mean_loss()?;
        let mut centre = Vec::with_capacity(self.blueprint.centre().dimension());
        for (&value, &gradient) in self
            .blueprint
            .centre()
            .as_slice()
            .iter()
            .zip(&mean.latent_gradient)
        {
            let next = f64::from(value) - self.blueprint_learning_rate * f64::from(gradient);
            if !next.is_finite() || next.abs() > f64::from(f32::MAX) {
                return Err(HierarchicalTrainingError::NonFiniteUpdate);
            }
            centre.push(next as f32);
        }
        let next_centre = self.generator.latent_config().profile(centre)?;
        let next_blueprint =
            BehaviourBlueprint::new(next_centre, self.blueprint.prior_std().to_vec())?;
        let objective_sum = mean.total * batch.len() as f64;
        self.generator_adam
            .apply_batch(&mut self.generator, batch)?;
        self.blueprint = next_blueprint;
        Ok(objective_sum)
    }

    /// Online personalization on disjoint trajectories of `support_hands`
    /// exploitable Train hands per subject. Reset the complete adaptation state
    /// to Z0 at each trajectory boundary, including at the start of each epoch.
    /// Each hand is scored with its pre-hand Z1 and adapted once after its last
    /// decision, before Adam, using that decision's G snapshot. Keep the state
    /// across G updates within each trajectory. No replay or gradient through Z1.
    pub fn train_personalization_epoch<P: ExactLegalityProvider>(
        &mut self,
        dataset: &BehaviourParquetDataset,
        subjects: &[u64],
        partitions: &DatasetPartitions,
        episode: TrainingEpisodeConfig,
        provider: &mut P,
    ) -> Result<HierarchicalEpochReport, HierarchicalTrainingError> {
        if self.baseline_config.uses_isotropic_precision() {
            return Err(HierarchicalTrainingError::TrainingPhaseCompleted);
        }
        if self.blueprint_epochs == 0 || self.momentary_epochs > 0 {
            return Err(HierarchicalTrainingError::InvalidPhaseOrHistory);
        }
        let trajectory_hands = u64::try_from(episode.support_hands)
            .map_err(|_| HierarchicalTrainingError::CountOverflow)?;
        if trajectory_hands == 0 {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        let mut working = self.clone();
        working.bind_training_context(dataset, subjects, partitions, episode)?;
        let adapter =
            PlayerBaselineAdapter::new(working.blueprint.clone(), working.baseline_config)?;
        let mut states = HashMap::<u64, PlayerBaselineState>::new();
        let mut memberships = Vec::new();
        for &id in subjects {
            states.insert(id, adapter.initialize_player());
            for membership in &dataset.subjects[&id] {
                let hand = &dataset.hands[membership.hand_slot];
                if partitions.contains_train(hand.hand_index) {
                    memberships.push((hand.hand_index, id, membership));
                }
            }
        }
        memberships.sort_unstable_by_key(|&(index, id, _)| (index, id));
        for pair in memberships.windows(2) {
            if (pair[0].0, pair[0].1) == (pair[1].0, pair[1].1) {
                return Err(HierarchicalTrainingError::DuplicateTrainingHand {
                    hand_index: pair[0].0,
                    subject_id: pair[0].1,
                });
            }
        }
        let mut batch = GeneratorGradientBatch::new(&working.generator);
        let mut count = 0usize;
        let mut objective_sum = 0.0;
        let mut optimizer_steps = 0;
        for (hand_index, id, membership) in memberships {
            let hand = dataset.hands[membership.hand_slot].materialize(membership.subject_position);
            let mut observations = Vec::new();
            let mut rows = subject_decisions(&hand).collect::<Vec<_>>();
            rows.sort_unstable_by_key(|&row| hand.sequence_indexes()[row]);
            for pair in rows.windows(2) {
                if hand.sequence_indexes()[pair[0]] == hand.sequence_indexes()[pair[1]] {
                    return Err(HierarchicalTrainingError::DuplicateQueryDecision {
                        hand_index,
                        subject_id: id,
                        sequence_index: hand.sequence_indexes()[pair[0]],
                    });
                }
            }
            for row in rows {
                observations.push((
                    decode_decision(&hand, row)?,
                    lookup(provider, id, &hand, row)?,
                ));
            }
            if observations.is_empty() {
                continue;
            }
            let state = states
                .get_mut(&id)
                .ok_or(HierarchicalTrainingError::UnknownSubject(id))?;
            // Reset only before the next exploitable hand, never mid-hand or
            // at a batch boundary. This also preserves the final partial trajectory.
            if state.baseline().observed_hands() == trajectory_hands {
                *state = adapter.initialize_player();
            }
            for (i, (observation, legal)) in observations.iter().enumerate() {
                let loss = batch.accumulate_snapshot_encoded(
                    state.baseline().profile(),
                    observation,
                    legal,
                )?;
                objective_sum += loss.total;
                count = count
                    .checked_add(1)
                    .ok_or(HierarchicalTrainingError::CountOverflow)?;
                // The complete hand is only evidence after all its decisions
                // have been scored. If a hand crosses batches, adapt with G
                // from the batch containing its final decision.
                if i + 1 == observations.len() {
                    adapter.adapt_hand(state, &working.generator, hand_index, &observations)?;
                }
                if batch.len() == working.optimization.blueprint_batch_decisions {
                    working
                        .generator_adam
                        .apply_batch(&mut working.generator, batch)?;
                    optimizer_steps += 1;
                    batch = GeneratorGradientBatch::new(&working.generator);
                }
            }
        }
        if !batch.is_empty() {
            working
                .generator_adam
                .apply_batch(&mut working.generator, batch)?;
            optimizer_steps += 1;
        }
        if count == 0 || states.values().any(|state| state.observed_decisions() == 0) {
            return Err(HierarchicalTrainingError::EmptyTraining);
        }
        if !objective_sum.is_finite() {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        working.personalization_epochs = working
            .personalization_epochs
            .checked_add(1)
            .ok_or(HierarchicalTrainingError::CountOverflow)?;
        *self = working;
        Ok(HierarchicalEpochReport {
            phase: HierarchicalPhase::Personalization,
            decisions: count,
            optimizer_steps,
            mean_objective: objective_sum / count as f64,
            mean_conditional_kl: None,
        })
    }

    /// Decision-level variational learning: prior Z2 sees only C/Z1, posterior
    /// Z2 sees C/ObservedAction/Z1. G learns only the two Z2 branches under
    /// the complete action+sizing+timing likelihood;
    /// A receives both reverse-mode gradients
    /// and conditional KL. Z1 is fitted only on the preceding support hands.
    pub fn train_momentary_epoch<P: ExactLegalityProvider>(
        &mut self,
        dataset: &BehaviourParquetDataset,
        subjects: &[u64],
        partitions: &DatasetPartitions,
        episode: TrainingEpisodeConfig,
        history_hands: usize,
        provider: &mut P,
    ) -> Result<HierarchicalEpochReport, HierarchicalTrainingError> {
        if self.baseline_config.uses_isotropic_precision() || self.is_locked_analyzer() {
            return Err(HierarchicalTrainingError::TrainingPhaseCompleted);
        }
        if self.blueprint_epochs == 0
            || self.personalization_epochs == 0
            || history_hands > episode.support_hands
        {
            return Err(HierarchicalTrainingError::InvalidPhaseOrHistory);
        }
        let samples = sample_subjects(dataset, subjects, partitions, episode)?;
        let mut working = self.clone();
        working.bind_training_context(dataset, subjects, partitions, episode)?;
        let mut objective_sum = 0.0;
        let mut kl_sum = 0.0;
        let mut decisions = 0usize;
        for sample in &samples {
            let baseline =
                working.personalize(sample.id, &sample.support, history_hands, provider)?;
            let observations = collect_query(sample, provider)?;
            let (total_objective, total_kl) =
                working.train_momentary_decisions(&baseline, &observations)?;
            objective_sum += total_objective;
            kl_sum += total_kl;
            decisions = decisions
                .checked_add(observations.len())
                .ok_or(HierarchicalTrainingError::CountOverflow)?;
        }
        if decisions == 0 {
            return Err(HierarchicalTrainingError::EmptyTraining);
        }
        working.momentary_epochs = working
            .momentary_epochs
            .checked_add(1)
            .ok_or(HierarchicalTrainingError::CountOverflow)?;
        *self = working;
        Ok(HierarchicalEpochReport {
            phase: HierarchicalPhase::Momentary,
            decisions,
            optimizer_steps: samples.len(),
            mean_objective: objective_sum / decisions as f64,
            mean_conditional_kl: Some(kl_sum / decisions as f64),
        })
    }

    fn train_momentary_decisions(
        &mut self,
        baseline: &PlayerBaseline,
        decisions: &[(GeneratorObservation, LegalActionSpace)],
    ) -> Result<(f64, f64), HierarchicalTrainingError> {
        self.train_momentary_batch(baseline, decisions)
    }

    fn train_momentary_batch<'a>(
        &mut self,
        baseline: &PlayerBaseline,
        decisions: impl IntoIterator<Item = &'a (GeneratorObservation, LegalActionSpace)>,
    ) -> Result<(f64, f64), HierarchicalTrainingError> {
        if self.is_locked_analyzer() && baseline != &self.locked_player_baseline()? {
            return Err(HierarchicalTrainingError::InvalidPhaseOrHistory);
        }
        let mut g_batch =
            (!self.is_locked_analyzer()).then(|| GeneratorGradientBatch::new(&self.generator));
        let mut a_batch = AnalyzerGradientBatch::new(&self.analyzer);
        let mut next_noise = self.noise;
        let mut objective = 0.0;
        let mut kl = 0.0;
        let mut count = 0usize;
        for (observation, legal) in decisions {
            let posterior = self.analyzer.infer_encoded(observation, baseline)?;
            let prior_noise = next_noise.sample(self.generator.latent_config().dimension());
            let post_noise = next_noise.sample(self.generator.latent_config().dimension());
            let prior_z = posterior.prior().sample(&prior_noise)?;
            let post_z = posterior.posterior().sample(&post_noise)?;
            let (prior_loss, post_loss) = match &mut g_batch {
                Some(batch) => (
                    batch.accumulate_encoded(&self.generator, &prior_z, observation, legal)?,
                    batch.accumulate_encoded(&self.generator, &post_z, observation, legal)?,
                ),
                None => (
                    self.generator
                        .evaluate_observation_encoded(&prior_z, observation, legal)?,
                    self.generator
                        .evaluate_observation_encoded(&post_z, observation, legal)?,
                ),
            };
            kl += a_batch.accumulate_encoded(
                &self.analyzer,
                baseline,
                observation,
                &prior_noise,
                &post_noise,
                &prior_loss.latent_gradient,
                &post_loss.latent_gradient,
                self.beta_kl,
            )?;
            objective += (prior_loss.total + post_loss.total) * 0.5;
            count += 1;
        }
        if count == 0 {
            return Err(HierarchicalTrainingError::EmptyTraining);
        }
        // Compute candidate updates before committing either model or RNG.
        let mut next_a = self.analyzer.clone();
        let mut next_a_optimizer = self.analyzer_adam.clone();
        next_a_optimizer.apply_decision_batch(&mut next_a, a_batch)?;
        if let Some(batch) = g_batch {
            let mut next_g = self.generator.clone();
            let mut next_g_optimizer = self.generator_adam.clone();
            next_g_optimizer.apply_batch(&mut next_g, batch)?;
            self.generator = next_g;
            self.generator_adam = next_g_optimizer;
        }
        self.analyzer = next_a;
        self.analyzer_adam = next_a_optimizer;
        self.noise = next_noise;
        Ok((objective, kl))
    }

    /// Fit Z1 only from the explicitly provided, ordered support history.
    fn personalize<P: ExactLegalityProvider>(
        &self,
        subject: u64,
        hands: &[(u64, crate::behavioural::FeaturizedHand)],
        count: usize,
        provider: &mut P,
    ) -> Result<PlayerBaseline, HierarchicalTrainingError> {
        if self.is_locked_analyzer() {
            if count != 0 {
                return Err(HierarchicalTrainingError::InvalidPhaseOrHistory);
            }
            return self.locked_player_baseline();
        }
        let adapter = PlayerBaselineAdapter::new(self.blueprint.clone(), self.baseline_config)?;
        let mut state = adapter.initialize_player();
        if hands.len() < count {
            return Err(HierarchicalTrainingError::InsufficientHistory {
                subject,
                required: count,
                available: hands.len(),
            });
        }
        for (hand_index, hand) in &hands[hands.len() - count..] {
            let mut decisions = Vec::new();
            for row in subject_decisions(hand) {
                decisions.push((
                    decode_decision(hand, row)?,
                    lookup(provider, subject, hand, row)?,
                ));
            }
            if !decisions.is_empty() {
                adapter.adapt_hand(&mut state, &self.generator, *hand_index, &decisions)?;
            }
        }
        Ok(state.baseline().clone())
    }

    /// Read-only diagnostic: compare the deployed online update with direct
    /// latent fitting. All fitting uses Train; Validation is scored afterwards.
    pub fn diagnose_personalization<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        history: usize,
        iterations: usize,
        learning_rate: f64,
        provider: &mut P,
    ) -> Result<Value, HierarchicalTrainingError> {
        use crate::behavioural::FeaturizedHand;
        if self.is_locked_analyzer()
            || history == 0
            || iterations == 0
            || !learning_rate.is_finite()
            || learning_rate <= 0.0
        {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        self.check_evaluation_dataset(dataset, partitions)?;
        selected_subjects(dataset, &self.last_subjects)?;
        let adapter = PlayerBaselineAdapter::new(self.blueprint.clone(), self.baseline_config)?;
        let z0 = self.blueprint.centre();
        let dim = z0.dimension();
        let mut results = Vec::new();
        for &id in &self.last_subjects {
            let mut train: Vec<(u64, FeaturizedHand)> = Vec::new();
            let mut validation = Vec::new();
            for membership in &dataset.subjects[&id] {
                let hand = &dataset.hands[membership.hand_slot];
                if partitions.contains_train(hand.hand_index) {
                    let observed = hand.materialize(membership.subject_position);
                    if subject_decisions(&observed).next().is_some() {
                        train.push((hand.hand_index, observed));
                    }
                } else if partitions
                    .contains_evaluation(EvaluationPartition::Validation, hand.hand_index)
                {
                    validation.push((
                        hand.hand_index,
                        hand.materialize(membership.subject_position),
                    ));
                }
            }
            train.sort_unstable_by_key(|(index, _)| *index);
            if train.len() < history {
                return Err(HierarchicalTrainingError::InsufficientHistory {
                    subject: id,
                    required: history,
                    available: train.len(),
                });
            }
            let mut seen = HashSet::new();
            let mut train_rows = Vec::new();
            let mut train_weights = Vec::new();
            let mut support_start = None;
            let mut online = adapter.initialize_player();
            let mut trajectory = Vec::new();
            for (i, (hand_index, hand)) in train.iter().enumerate() {
                let mut rows = Vec::new();
                for row in subject_decisions(hand) {
                    let sequence = hand.sequence_indexes()[row];
                    if !seen.insert((*hand_index, sequence)) {
                        return Err(HierarchicalTrainingError::DuplicateQueryDecision {
                            hand_index: *hand_index,
                            subject_id: id,
                            sequence_index: sequence,
                        });
                    }
                    rows.push((
                        decode_decision(hand, row)?,
                        lookup(provider, id, hand, row)?,
                    ));
                }
                if i == train.len() - history {
                    support_start = Some(train_rows.len());
                }
                if i >= train.len() - history {
                    let before = online.baseline().profile().clone();
                    let mut parts: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; dim]);
                    for (observation, legal) in &rows {
                        let g = self.generator.diagnostic_component_gradients(
                            &before,
                            observation,
                            legal,
                        )?;
                        for (sum, values) in parts.iter_mut().zip(g) {
                            for (a, b) in sum.iter_mut().zip(values) {
                                *a += b / rows.len() as f64;
                            }
                        }
                    }
                    let report =
                        adapter.adapt_hand(&mut online, &self.generator, *hand_index, &rows)?;
                    let delta: Vec<f64> = online
                        .baseline()
                        .profile()
                        .as_slice()
                        .iter()
                        .zip(before.as_slice())
                        .map(|(&a, &b)| f64::from(a) - f64::from(b))
                        .collect();
                    trajectory.push(json!({
                        "hand_index": hand_index, "decisions": rows.len(),
                        "observed_hands": report.observed_hands,
                        "mean_gradients": parts, "actual_delta_z": delta,
                        "uncertainty_std_after": online.baseline().uncertainty_std(),
                        "mean_nll_before": report.mean_nll_before,
                        "rms_step": report.mean_step_norm,
                    }));
                }
                train_weights.extend(std::iter::repeat_n(1.0 / rows.len() as f64, rows.len()));
                train_rows.extend(rows);
            }
            let start = support_start.ok_or(HierarchicalTrainingError::EmptyTraining)?;
            let support = &train_rows[start..];
            let weights = &train_weights[start..];
            let (joint, joint_fit) =
                self.fit_diagnostic_latent(support, weights, false, iterations, learning_rate)?;
            let (action, action_fit) =
                self.fit_diagnostic_latent(support, weights, true, iterations, learning_rate)?;
            let (all_train, all_fit) = self.fit_diagnostic_latent(
                &train_rows,
                &train_weights,
                true,
                iterations,
                learning_rate,
            )?;
            let mut validation_rows = Vec::new();
            for (hand_index, hand) in validation {
                for row in subject_decisions(&hand) {
                    let sequence = hand.sequence_indexes()[row];
                    if !seen.insert((hand_index, sequence)) {
                        return Err(HierarchicalTrainingError::DuplicateQueryDecision {
                            hand_index,
                            subject_id: id,
                            sequence_index: sequence,
                        });
                    }
                    validation_rows.push((
                        decode_decision(&hand, row)?,
                        lookup(provider, id, &hand, row)?,
                    ));
                }
            }
            if validation_rows.is_empty() {
                return Err(HierarchicalTrainingError::EmptyEvaluationSubject(
                    id,
                    EvaluationPartition::Validation,
                ));
            }
            let profiles = [
                ("z0", z0),
                ("online", online.baseline().profile()),
                ("direct_joint_support", &joint),
                ("direct_action_support", &action),
                ("direct_action_all_train", &all_train),
            ];
            let mut scores = Vec::new();
            for (name, z) in profiles {
                scores.push(json!({
                    "name": name, "profile": z.as_slice(),
                    "support": self.diagnostic_profile_scores(support, z)?,
                    "validation": self.diagnostic_profile_scores(&validation_rows, z)?,
                }));
            }
            results.push(json!({
                "subject": id, "train_hands": train.len(), "train_decisions": train_rows.len(),
                "support_hands": history, "support_decisions": support.len(),
                "online_trajectory": trajectory, "scores": scores,
                "fits": {"direct_joint_support": joint_fit, "direct_action_support": action_fit,
                    "direct_action_all_train": all_fit},
            }));
        }
        Ok(json!({
            "format": "lechiffre.behavioural.z1-diagnostic.v1",
            "model_id": self.model_id()?, "dataset_fingerprint": dataset.dataset_fingerprint(),
            "manifest_fingerprint": partitions.manifest_fingerprint(),
            "legality_fingerprint": dataset.legality_fingerprint()?,
            "support": "latest_exploitable_train_hands_per_subject",
            "evaluation": "validation", "ordering": "ingestion_not_verified_chronological",
            "history": history, "iterations": iterations, "learning_rate": learning_rate,
            "optimizer": "full_batch_adam_in_prior_std_units_no_regularization",
            "fit_weighting": "equal_weight_per_hand_mean_decision_nll",
            "gradient_order": ["action", "sizing", "timing"],
            "baseline_learning_rate": self.baseline_config.learning_rate(),
            "baseline_max_step_prior_std": self.baseline_config.max_step_prior_std(),
            "prior_std": self.blueprint.prior_std(), "subjects": results,
        }))
    }

    /// Experimental optimization of Z only, with a predetermined iteration budget.
    /// This is not the online adaptation algorithm and makes no convergence claim.
    fn fit_diagnostic_latent(
        &self,
        rows: &[(GeneratorObservation, LegalActionSpace)],
        weights: &[f64],
        action_only: bool,
        iterations: usize,
        learning_rate: f64,
    ) -> Result<(crate::behavioural::BehaviourProfile, Value), HierarchicalTrainingError> {
        if rows.is_empty() {
            return Err(HierarchicalTrainingError::EmptyTraining);
        }
        if weights.len() != rows.len() || weights.iter().any(|w| !w.is_finite() || *w <= 0.0) {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        let weight_sum = weights.iter().sum::<f64>();
        if !weight_sum.is_finite() || weight_sum <= 0.0 {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        let centre = self.blueprint.centre();
        let dim = centre.dimension();
        let std = self.blueprint.prior_std();
        let mut u = vec![0.0_f64; dim];
        let mut m = vec![0.0_f64; dim];
        let mut v = vec![0.0_f64; dim];
        let mut trace = Vec::new();
        let mut beta1_power = 1.0_f64;
        let mut beta2_power = 1.0_f64;
        for step in 0..=iterations {
            let values = centre
                .as_slice()
                .iter()
                .zip(std)
                .zip(&u)
                .map(|((&c, &s), &x)| (f64::from(c) + f64::from(s) * x) as f32)
                .collect();
            let z = self.generator.latent_config().profile(values)?;
            let mut gradient = vec![0.0; dim];
            let mut loss = 0.0;
            for ((observation, legal), &weight) in rows.iter().zip(weights) {
                let (nll, g) = if action_only {
                    self.generator
                        .diagnostic_action_gradient(&z, observation, legal)?
                } else {
                    let l = self
                        .generator
                        .evaluate_observation_encoded(&z, observation, legal)?;
                    (
                        l.total,
                        l.latent_gradient.into_iter().map(f64::from).collect(),
                    )
                };
                loss += nll * weight / weight_sum;
                for ((sum, g), &s) in gradient.iter_mut().zip(g).zip(std) {
                    *sum += g * f64::from(s) * weight / weight_sum;
                }
            }
            let norm = gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
            if !loss.is_finite() || !norm.is_finite() {
                return Err(HierarchicalTrainingError::NonFiniteUpdate);
            }
            trace.push(
                json!({"iteration": step, "mean_hand_nll": loss, "gradient_l2_standardized": norm}),
            );
            if step == iterations {
                return Ok((z, json!({"decisions": rows.len(), "trace": trace})));
            }
            beta1_power *= 0.9;
            beta2_power *= 0.999;
            for i in 0..dim {
                m[i] = 0.9 * m[i] + 0.1 * gradient[i];
                v[i] = 0.999 * v[i] + 0.001 * gradient[i] * gradient[i];
                u[i] -= learning_rate * (m[i] / (1.0 - beta1_power))
                    / ((v[i] / (1.0 - beta2_power)).sqrt() + 1e-8);
            }
        }
        Err(HierarchicalTrainingError::InvalidConfiguration)
    }

    /// Paired experiment: same frozen G, same Train window, same adaptation
    /// rate and standardized per-coordinate clipping, different latent geometry.
    #[allow(clippy::needless_range_loop)] // Accumulate both dense outer products.
    pub fn diagnose_action_fisher_whitening<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        hands: usize,
        provider: &mut P,
    ) -> Result<Value, HierarchicalTrainingError> {
        self.check_evaluation_dataset(dataset, partitions)?;
        selected_subjects(dataset, &self.last_subjects)?;
        if hands == 0 || self.completed_epochs() != (100, 0, 0) {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        let model_id = self.model_id()?;
        let d = self.blueprint.centre().dimension();
        let mut train_fisher = vec![vec![0.0; d]; d];
        let mut train_count = 0usize;
        // All Train decisions, including unselected subjects, exactly as for
        // the population Blueprint. Order is deterministic, no Validation/Test.
        let mut memberships = dataset
            .subjects
            .iter()
            .flat_map(|(&id, rows)| rows.iter().map(move |row| (id, row)))
            .filter(|(_, row)| partitions.contains_train(dataset.hands[row.hand_slot].hand_index))
            .collect::<Vec<_>>();
        memberships
            .sort_unstable_by_key(|(id, row)| (dataset.hands[row.hand_slot].hand_index, *id));
        for (id, membership) in memberships {
            let hand = dataset.hands[membership.hand_slot].materialize(membership.subject_position);
            for row in subject_decisions(&hand) {
                let obs = decode_decision(&hand, row)?;
                let legal = lookup(provider, id, &hand, row)?;
                accumulate_action_fisher(
                    &self.generator,
                    self.blueprint.centre(),
                    self.blueprint.prior_std(),
                    &obs,
                    &legal,
                    &mut train_fisher,
                )?;
                train_count += 1;
            }
        }
        let expected = dataset
            .hands
            .iter()
            .filter(|h| partitions.contains_train(h.hand_index))
            .map(|h| h.sequence_indexes.len())
            .sum::<usize>();
        if train_count != expected {
            return Err(HierarchicalTrainingError::PopulationCoverageMismatch {
                expected,
                observed: train_count,
            });
        }
        mean_fisher(&mut train_fisher, train_count)?;
        let whitening = ActionFisherWhitening::from_fisher(&train_fisher)?;
        let train_corrected =
            ActionFisherWhitening::congruence(&train_fisher, &whitening.transform)?;
        let adapter = PlayerBaselineAdapter::new(self.blueprint.clone(), self.baseline_config)?;
        let mut subjects = Vec::new();
        let mut validation_fisher = vec![vec![0.0; d]; d];
        let mut endpoint_reference_fisher = vec![vec![0.0; d]; d];
        let mut endpoint_whitened_fisher = vec![vec![0.0; d]; d];
        let mut action_gram = vec![vec![0.0; d]; d];
        let mut action_gram_white = vec![vec![0.0; d]; d];
        let mut n_gram = 0usize;
        for &id in &self.last_subjects {
            let history = self.evaluation_train_history(dataset, partitions, id)?;
            if history.len() < hands {
                return Err(HierarchicalTrainingError::InsufficientHistory {
                    subject: id,
                    required: hands,
                    available: history.len(),
                });
            }
            let mut validation = Vec::new();
            for membership in &dataset.subjects[&id] {
                let hand = &dataset.hands[membership.hand_slot];
                if partitions.contains_evaluation(EvaluationPartition::Validation, hand.hand_index)
                {
                    let hand = hand.materialize(membership.subject_position);
                    for row in subject_decisions(&hand) {
                        validation.push((
                            decode_decision(&hand, row)?,
                            lookup(provider, id, &hand, row)?,
                        ));
                    }
                }
            }
            if validation.is_empty() {
                return Err(HierarchicalTrainingError::EmptyEvaluationSubject(
                    id,
                    EvaluationPartition::Validation,
                ));
            }
            // Read-only empirical second moment of observed action gradients at Z0;
            // never used to compute the whitening or fit a profile.
            for (obs, legal) in &validation {
                accumulate_action_fisher(
                    &self.generator,
                    self.blueprint.centre(),
                    self.blueprint.prior_std(),
                    obs,
                    legal,
                    &mut validation_fisher,
                )?;
                let (_, g) = self.generator.diagnostic_action_gradient(
                    self.blueprint.centre(),
                    obs,
                    legal,
                )?;
                let w = whitening.pullback(&g, self.blueprint.prior_std());
                let original: Vec<f64> = g
                    .iter()
                    .zip(self.blueprint.prior_std())
                    .map(|(x, s)| x * f64::from(*s))
                    .collect();
                for i in 0..d {
                    for j in 0..d {
                        action_gram[i][j] += original[i] * original[j];
                        action_gram_white[i][j] += w[i] * w[j];
                    }
                }
                n_gram += 1;
            }
            let mut online = adapter.initialize_player();
            let mut u = vec![0.0; d];
            let mut precision = vec![1.0; d];
            let mut trajectory = Vec::new();
            for n in 0..=hands {
                let mut support_index = None;
                let mut support_decisions = 0;
                if n > 0 {
                    let (index, hand) = &history[history.len() - hands + n - 1];
                    let mut rows = Vec::new();
                    for row in subject_decisions(hand) {
                        rows.push((
                            decode_decision(hand, row)?,
                            lookup(provider, id, hand, row)?,
                        ));
                    }
                    adapter.adapt_hand(&mut online, &self.generator, *index, &rows)?;
                    whitening.advance(
                        &self.blueprint,
                        &self.generator,
                        self.baseline_config,
                        &mut u,
                        &mut precision,
                        &rows,
                    )?;
                    support_index = Some(*index);
                    support_decisions = rows.len();
                }
                let ordinary = online.baseline().profile();
                let corrected = whitening.profile(&self.blueprint, &self.generator, &u)?;
                if n == 0
                    && (ordinary != self.blueprint.centre()
                        || &corrected != self.blueprint.centre())
                {
                    return Err(HierarchicalTrainingError::InvalidConfiguration);
                }
                // Whitening is local at Z0. Measure whether the geometry
                // remains balanced after adapting, without refitting T.
                if n == hands {
                    for (obs, legal) in &validation {
                        accumulate_action_fisher(
                            &self.generator,
                            ordinary,
                            self.blueprint.prior_std(),
                            obs,
                            legal,
                            &mut endpoint_reference_fisher,
                        )?;
                        accumulate_action_fisher(
                            &self.generator,
                            &corrected,
                            self.blueprint.prior_std(),
                            obs,
                            legal,
                            &mut endpoint_whitened_fisher,
                        )?;
                    }
                }
                let raw = self.diagnostic_profile_scores(&validation, ordinary)?;
                let white = self.diagnostic_profile_scores(&validation, &corrected)?;
                if n == 0 && raw != white {
                    return Err(HierarchicalTrainingError::InvalidConfiguration);
                }
                trajectory.push(json!({"hands": n, "hand_index": support_index, "support_decisions": support_decisions,
                    "reference": {"profile": ordinary.as_slice(), "validation":raw},
                    "whitened": {"profile":corrected.as_slice(), "u":u, "precision_u":precision, "validation":white}}));
            }
            subjects.push(json!({"subject":id,"trajectory":trajectory}));
        }
        if n_gram == 0 || self.model_id()? != model_id {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        for row in action_gram.iter_mut().chain(action_gram_white.iter_mut()) {
            for x in row {
                *x /= n_gram as f64;
                if !x.is_finite() {
                    return Err(HierarchicalTrainingError::NonFiniteUpdate);
                }
            }
        }
        mean_fisher(&mut validation_fisher, n_gram)?;
        let validation_corrected =
            ActionFisherWhitening::congruence(&validation_fisher, &whitening.transform)?;
        mean_fisher(&mut endpoint_reference_fisher, n_gram)?;
        mean_fisher(&mut endpoint_whitened_fisher, n_gram)?;
        let endpoint_corrected_coordinates =
            ActionFisherWhitening::congruence(&endpoint_whitened_fisher, &whitening.transform)?;
        Ok(
            json!({"format":"lechiffre.behavioural.action-fisher-whitening.v1", "model_id":model_id,
            "dataset_fingerprint":dataset.dataset_fingerprint(), "manifest_fingerprint":partitions.manifest_fingerprint(), "legality_fingerprint":dataset.legality_fingerprint()?,
            "epochs":{"blueprint":100,"personalization":0,"momentary":0}, "history":"prefixes_of_one_fixed_latest_exploitable_train_window_per_subject", "ordering":"ingestion_not_verified_chronological", "partition":"validation", "window_hands":hands,
            "learning_rate":self.baseline_config.learning_rate(), "max_step_standardized":self.baseline_config.max_step_prior_std(), "z0":self.blueprint.centre().as_slice(), "prior_std":self.blueprint.prior_std(),
            "whitening":{"method":"exact_predictive_action_fisher_at_z0_prior_standardized_trace_preserving", "transform":whitening.transform, "train_eigenvalues":whitening.spectrum, "target_eigenvalue":whitening.scale*whitening.scale, "relative_fisher_residual":whitening.residual, "fit_partition":"train", "adaptation_objective":"joint_action_sizing_timing_nll"},
            "predictive_action_fisher_at_z0":{"train":{"decisions":train_count,"reference":train_fisher,"whitened":train_corrected},"validation":{"decisions":n_gram,"reference":validation_fisher,"whitened":validation_corrected}},
            "predictive_action_fisher_at_final_z1":{"partition":"validation", "hands":hands,"decisions":n_gram,"reference_in_standardized_z":endpoint_reference_fisher,"whitened_in_standardized_z":endpoint_whitened_fisher,"whitened_in_u":endpoint_corrected_coordinates},
            "action_gradient_second_moment_at_z0":{"decisions":n_gram,"reference":action_gram,"whitened":action_gram_white}, "subjects":subjects}),
        )
    }

    fn diagnostic_profile_scores(
        &self,
        rows: &[(GeneratorObservation, LegalActionSpace)],
        profile: &crate::behavioural::BehaviourProfile,
    ) -> Result<Value, HierarchicalTrainingError> {
        if rows.is_empty() {
            return Err(HierarchicalTrainingError::EmptyTraining);
        }
        let mut correct = 0usize;
        let mut changed = 0usize;
        let mut fixed = 0;
        let mut broken = 0;
        let mut tv = 0.0;
        let mut action = 0.0;
        let mut timing = 0.0;
        let mut sizing = 0.0;
        let mut wagers = 0usize;
        let mut confusion = [[0usize; ACTION_COUNT]; ACTION_COUNT];
        for (observation, legal) in rows {
            let (loss, p) = self
                .generator
                .score_observation_with_probabilities_encoded(profile, observation, legal)?;
            let (_, p0) = self
                .generator
                .score_observation_with_probabilities_encoded(
                    self.blueprint.centre(),
                    observation,
                    legal,
                )?;
            let actual = usize::from(action_id(observation.observed.kind));
            let pred = predicted_action(&p);
            let base = predicted_action(&p0);
            correct += usize::from(pred == actual);
            changed += usize::from(pred != base);
            fixed += usize::from(base != actual && pred == actual);
            broken += usize::from(base == actual && pred != actual);
            confusion[actual][pred] += 1;
            tv += 0.5 * p.iter().zip(p0).map(|(a, b)| (a - b).abs()).sum::<f64>();
            action += loss.action;
            timing += loss.timing;
            sizing += loss.sizing;
            if matches!(
                observation.observed.kind,
                crate::behavioural::ActionKind::Bet | crate::behavioural::ActionKind::Raise
            ) {
                wagers += 1;
            }
        }
        Ok(json!({
            "decisions": rows.len(), "wagers": wagers, "correct": correct,
            "accuracy": correct as f64 / rows.len() as f64,
            "argmax_changed_vs_z0": changed, "wrong_to_right": fixed, "right_to_wrong": broken,
            "mean_tv_vs_z0": tv / rows.len() as f64, "confusion_actual_predicted": confusion,
            "action_nll": action / rows.len() as f64, "timing_nll": timing / rows.len() as f64,
            "sizing_nll_given_wager": (wagers > 0).then(|| sizing / wagers as f64),
            "joint_nll": (action + timing + sizing) / rows.len() as f64,
        }))
    }

    /// Diagnostic only: compare policies in one fixed, unit-action-Fisher
    /// coordinate system. No Validation context enters the fitted transform.
    #[allow(clippy::needless_range_loop)]
    pub fn diagnose_canonical_latent_speed<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        hands: usize,
        provider: &mut P,
    ) -> Result<Value, HierarchicalTrainingError> {
        use crate::behavioural::BehaviourProfile;
        self.check_evaluation_dataset(dataset, partitions)?;
        selected_subjects(dataset, &self.last_subjects)?;
        if self.completed_epochs() != (100, 0, 0) || hands == 0 {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        let model_id = self.model_id()?;
        let z0 = self.blueprint.centre();
        let std = self.blueprint.prior_std();
        let d = z0.dimension();
        let mut fisher = vec![vec![0.0; d]; d];
        let mut train_count = 0usize;
        let mut memberships = dataset
            .subjects
            .iter()
            .flat_map(|(&id, rows)| rows.iter().map(move |row| (id, row)))
            .filter(|(_, row)| partitions.contains_train(dataset.hands[row.hand_slot].hand_index))
            .collect::<Vec<_>>();
        memberships
            .sort_unstable_by_key(|(id, row)| (dataset.hands[row.hand_slot].hand_index, *id));
        for (id, membership) in memberships {
            let hand = dataset.hands[membership.hand_slot].materialize(membership.subject_position);
            for row in subject_decisions(&hand) {
                let obs = decode_decision(&hand, row)?;
                let legal = lookup(provider, id, &hand, row)?;
                accumulate_action_fisher(&self.generator, z0, std, &obs, &legal, &mut fisher)?;
                train_count += 1;
            }
        }
        let expected = dataset
            .hands
            .iter()
            .filter(|h| partitions.contains_train(h.hand_index))
            .map(|h| h.sequence_indexes.len())
            .sum::<usize>();
        if train_count != expected {
            return Err(HierarchicalTrainingError::PopulationCoverageMismatch {
                expected,
                observed: train_count,
            });
        }
        mean_fisher(&mut fisher, train_count)?;
        let trace = ActionFisherWhitening::from_fisher(&fisher)?;
        let scale = trace.scale;
        let canonical = ActionFisherWhitening {
            transform: trace
                .transform
                .iter()
                .map(|row| row.iter().map(|x| x / scale).collect())
                .collect(),
            spectrum: trace.spectrum.clone(),
            scale: 1.0,
            residual: trace.residual,
        };
        let unit_fisher = ActionFisherWhitening::congruence(&fisher, &canonical.transform)?;
        if (0..d).any(|i| {
            (0..d).any(|j| (unit_fisher[i][j] - (if i == j { 1.0 } else { 0.0 })).abs() > 1e-8)
        }) {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        // Since T = F^-1/2 is symmetric, F T = F^1/2 is its inverse.
        let inverse = (0..d)
            .map(|i| {
                (0..d)
                    .map(|j| {
                        (0..d)
                            .map(|k| fisher[i][k] * canonical.transform[k][j])
                            .sum::<f64>()
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let coordinates = |profile: &BehaviourProfile| -> Vec<f64> {
            let z = profile
                .as_slice()
                .iter()
                .zip(z0.as_slice())
                .zip(std)
                .map(|((&a, &b), &s)| (f64::from(a) - f64::from(b)) / f64::from(s))
                .collect::<Vec<_>>();
            inverse
                .iter()
                .map(|r| r.iter().zip(&z).map(|(a, b)| a * b).sum())
                .collect()
        };
        let distance = |a: &[f64], b: &[f64]| -> f64 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let base_lr = self.baseline_config.learning_rate();
        let base_cap = self.baseline_config.max_step_prior_std();
        let trace_precision = 1.0 / (scale * scale);
        let trace_cap = scale * base_cap;
        // Factors vary the learning rate only within each group. Changing
        // initial precision and changing the cap are separate comparisons.
        let mut policies = Vec::new();
        for (group, prior, cap, isotropic, factors) in [
            (
                "trace_equivalent",
                trace_precision,
                trace_cap,
                false,
                &[1.0, 2.0, 5.0, 10.0, 25.0][..],
            ),
            (
                "unit_precision",
                1.0,
                trace_cap,
                false,
                &[1.0, 5.0, 25.0][..],
            ),
            (
                "unit_precision_wide_cap",
                1.0,
                base_cap,
                false,
                &[1.0, 5.0, 25.0][..],
            ),
            (
                "unit_precision_isotropic",
                1.0,
                base_cap * (d as f64).sqrt(),
                true,
                &[1.0, 5.0, 25.0][..],
            ),
        ] {
            for &factor in factors {
                let config = BaselineAdaptationConfig::new(base_lr * factor, cap)?;
                policies.push((format!("{group}_x{factor}"), prior, config, isotropic));
            }
        }
        let adapter = PlayerBaselineAdapter::new(self.blueprint.clone(), self.baseline_config)?;
        let policy_metadata = policies.iter().map(|(name, prior, config, isotropic)| json!({
            "name":name, "initial_precision":prior, "learning_rate":config.learning_rate(),
            "cap":config.max_step_prior_std(), "cap_kind":if *isotropic {"l2_norm"} else {"per_coordinate"},
            "precision_kind":if *isotropic {"scalar_mean_squared_gradient"} else {"diagonal_squared_gradient"},
        })).collect::<Vec<_>>();
        // The reference and all policies see exactly the same hands and the
        // same validation rows. Each state belongs to exactly one subject.
        let mut subjects = Vec::new();
        let mut common_contexts = Vec::new();
        let mut final_profiles: Vec<Vec<BehaviourProfile>> = vec![Vec::new(); policies.len() + 1];
        let mut final_coordinates: Vec<Vec<Vec<f64>>> = vec![Vec::new(); policies.len() + 1];
        let mut endpoint_fisher = vec![vec![vec![0.0; d]; d]; policies.len() + 1];
        let mut validation_count = 0usize;
        for &id in &self.last_subjects {
            let history = self.evaluation_train_history(dataset, partitions, id)?;
            if history.len() < hands {
                return Err(HierarchicalTrainingError::InsufficientHistory {
                    subject: id,
                    required: hands,
                    available: history.len(),
                });
            }
            let mut validation = Vec::new();
            for membership in &dataset.subjects[&id] {
                let hand = &dataset.hands[membership.hand_slot];
                if partitions.contains_evaluation(EvaluationPartition::Validation, hand.hand_index)
                {
                    let hand = hand.materialize(membership.subject_position);
                    for row in subject_decisions(&hand) {
                        validation.push((
                            decode_decision(&hand, row)?,
                            lookup(provider, id, &hand, row)?,
                        ));
                    }
                }
            }
            if validation.is_empty() {
                return Err(HierarchicalTrainingError::EmptyEvaluationSubject(
                    id,
                    EvaluationPartition::Validation,
                ));
            }
            validation_count += validation.len();
            let mut online = adapter.initialize_player();
            let mut states = policies
                .iter()
                .map(|(_, prior, _, _)| (vec![0.0; d], vec![*prior; d]))
                .collect::<Vec<_>>();
            let baseline_probabilities = validation
                .iter()
                .map(|(obs, legal)| {
                    self.generator
                        .predictive_action_probabilities_encoded(z0, obs, legal)
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut previous_probabilities =
                vec![baseline_probabilities.clone(); policies.len() + 1];
            let mut previous_coordinates = vec![vec![0.0; d]; policies.len() + 1];
            let mut trajectory = Vec::new();
            for n in 0..=hands {
                let mut index = None;
                let mut count = 0;
                if n > 0 {
                    let (hand_index, hand) = &history[history.len() - hands + n - 1];
                    let mut rows = Vec::new();
                    for row in subject_decisions(hand) {
                        rows.push((
                            decode_decision(hand, row)?,
                            lookup(provider, id, hand, row)?,
                        ));
                    }
                    adapter.adapt_hand(&mut online, &self.generator, *hand_index, &rows)?;
                    for ((_, _, config, isotropic), (u, precision)) in
                        policies.iter().zip(&mut states)
                    {
                        if *isotropic {
                            self.advance_canonical_isotropic(
                                &canonical, *config, u, precision, &rows,
                            )?;
                        } else {
                            canonical.advance(
                                &self.blueprint,
                                &self.generator,
                                *config,
                                u,
                                precision,
                                &rows,
                            )?;
                        }
                    }
                    index = Some(*hand_index);
                    count = rows.len();
                }
                let mut profiles = vec![online.baseline().profile().clone()];
                for (u, _) in &states {
                    profiles.push(canonical.profile(&self.blueprint, &self.generator, u)?);
                }
                let mut results = Vec::new();
                for (i, profile) in profiles.into_iter().enumerate() {
                    let u = coordinates(&profile);
                    let step = distance(&u, &previous_coordinates[i]);
                    let from_zero = u.iter().map(|x| x * x).sum::<f64>().sqrt();
                    let (scores, probabilities) = self.canonical_policy_scores(
                        &validation,
                        &profile,
                        &baseline_probabilities,
                    )?;
                    let mut zero_sq = 0.0;
                    let mut step_sq = 0.0;
                    let mut step_tv = 0.0;
                    for (j, p) in probabilities.iter().enumerate() {
                        zero_sq += canonical_action_distance_squared(p, &baseline_probabilities[j]);
                        let old = &previous_probabilities[i][j];
                        step_sq += canonical_action_distance_squared(p, old);
                        step_tv += 0.5 * p.iter().zip(old).map(|(a, b)| (a - b).abs()).sum::<f64>();
                    }
                    if n == hands {
                        for (obs, legal) in &validation {
                            accumulate_action_fisher(
                                &self.generator,
                                &profile,
                                std,
                                obs,
                                legal,
                                &mut endpoint_fisher[i],
                            )?;
                        }
                    }
                    if n == 0 && (&profile != z0 || step != 0.0 || zero_sq != 0.0 || step_sq != 0.0)
                    {
                        return Err(HierarchicalTrainingError::InvalidConfiguration);
                    }
                    let name = if i == 0 {
                        "original"
                    } else {
                        policies[i - 1].0.as_str()
                    };
                    results.push(json!({"name":name, "profile":profile.as_slice(), "canonical_u":u,
                        "canonical_step":step,"canonical_distance_from_z0":from_zero,
                        "action_distance_from_z0":(zero_sq/validation.len() as f64).sqrt(),
                        "action_step_distance":(step_sq/validation.len() as f64).sqrt(),
                        "mean_step_tv":step_tv/validation.len() as f64, "precision_canonical":if i == 0 {None} else {Some(&states[i-1].1)}, "validation":scores}));
                    if n == hands {
                        final_profiles[i].push(profile.clone());
                        final_coordinates[i].push(u.clone());
                    }
                    previous_probabilities[i] = probabilities;
                    previous_coordinates[i] = u;
                }
                if n == 0
                    && results
                        .iter()
                        .any(|r| r["validation"] != results[0]["validation"])
                {
                    return Err(HierarchicalTrainingError::InvalidConfiguration);
                }
                trajectory.push(json!({"hands":n,"hand_index":index,"support_decisions":count,"policies":results}));
            }
            subjects.push(json!({"subject":id,"trajectory":trajectory}));
            common_contexts.extend(validation);
        }
        // Evaluate every final profile on the SAME pooled held-out contexts,
        // rather than comparing probabilities conditioned on different hands.
        let mut geometry = Vec::new();
        for (i, profiles) in final_profiles.iter().enumerate() {
            let k = profiles.len();
            let mut pair_sq = vec![vec![0.0; k]; k];
            for (obs, legal) in &common_contexts {
                let predictions = profiles
                    .iter()
                    .map(|z| {
                        self.generator
                            .predictive_action_probabilities_encoded(z, obs, legal)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                for a in 0..k {
                    for b in a + 1..k {
                        pair_sq[a][b] +=
                            canonical_action_distance_squared(&predictions[a], &predictions[b]);
                    }
                }
            }
            let mut pairs = Vec::new();
            for a in 0..k {
                for b in a + 1..k {
                    pairs.push(json!({"subject_a":self.last_subjects[a], "subject_b":self.last_subjects[b],
                        "canonical_distance":distance(&final_coordinates[i][a], &final_coordinates[i][b]),
                        "action_distance":(pair_sq[a][b]/validation_count as f64).sqrt()}));
                }
            }
            mean_fisher(&mut endpoint_fisher[i], validation_count)?;
            let final_fisher =
                ActionFisherWhitening::congruence(&endpoint_fisher[i], &canonical.transform)?;
            let name = if i == 0 {
                "original"
            } else {
                policies[i - 1].0.as_str()
            };
            geometry.push(json!({"name":name,"pairs":pairs,"endpoint_action_fisher_in_canonical_u":final_fisher}));
        }
        if self.model_id()? != model_id {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        Ok(
            json!({"format":"lechiffre.behavioural.canonical-latent-speed.v1", "model_id":model_id,
            "dataset_fingerprint":dataset.dataset_fingerprint(),"manifest_fingerprint":partitions.manifest_fingerprint(),"legality_fingerprint":dataset.legality_fingerprint()?,
            "epochs":{"blueprint":100,"personalization":0,"momentary":0},"partition":"validation","ordering":"ingestion_not_verified_chronological","window_hands":hands,
            "history":"prefixes_of_one_fixed_latest_exploitable_train_window_per_subject", "adaptation_objective":"joint_action_sizing_timing_nll",
            "train_decisions":train_count,"validation_decisions":validation_count,"z0":z0.as_slice(),"prior_std":std,
            "canonical":{"method":"unit_predictive_action_fisher_at_z0_train_only","transform":canonical.transform,"inverse":inverse,"train_fisher":fisher,"train_fisher_corrected":unit_fisher,"previous_scale":scale,"previous_equivalent_precision":trace_precision,"previous_equivalent_cap":trace_cap},
            "action_distance":"sqrt(mean_context(4*sum_action((sqrt(p)-sqrt(q))^2)))", "policies":policy_metadata,"subjects":subjects,"final_geometry":geometry}),
        )
    }

    /// Scalar precision and a spherical cap commute with orthogonal changes
    /// of canonical coordinates. The diagonal adapter does not.
    fn advance_canonical_isotropic(
        &self,
        geometry: &ActionFisherWhitening,
        config: BaselineAdaptationConfig,
        u: &mut [f64],
        precision: &mut [f64],
        rows: &[(GeneratorObservation, LegalActionSpace)],
    ) -> Result<(), HierarchicalTrainingError> {
        if rows.is_empty() || u.is_empty() || precision.len() != u.len() {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        let z = geometry.profile(&self.blueprint, &self.generator, u)?;
        let mut mean = vec![0.0; u.len()];
        let mut square = 0.0;
        for (obs, legal) in rows {
            let loss = self
                .generator
                .evaluate_observation_encoded(&z, obs, legal)?;
            let raw: Vec<f64> = loss.latent_gradient.into_iter().map(f64::from).collect();
            let g = geometry.pullback(&raw, self.blueprint.prior_std());
            for (sum, value) in mean.iter_mut().zip(g) {
                *sum += value;
                square += value * value;
            }
        }
        for value in &mut mean {
            *value /= rows.len() as f64;
        }
        let next_p = precision[0] + square / (rows.len() as f64 * u.len() as f64);
        let delta = canonical_isotropic_delta(&mean, next_p, config)?;
        let next = u.iter().zip(delta).map(|(a, b)| a + b).collect::<Vec<_>>();
        geometry.profile(&self.blueprint, &self.generator, &next)?;
        u.copy_from_slice(&next);
        precision.fill(next_p);
        Ok(())
    }

    fn canonical_policy_scores(
        &self,
        rows: &[(GeneratorObservation, LegalActionSpace)],
        profile: &crate::behavioural::BehaviourProfile,
        baseline: &[[f64; ACTION_COUNT]],
    ) -> Result<(Value, Vec<[f64; ACTION_COUNT]>), HierarchicalTrainingError> {
        if rows.is_empty() || rows.len() != baseline.len() {
            return Err(HierarchicalTrainingError::EmptyTraining);
        }
        let mut correct = 0usize;
        let mut changed = 0usize;
        let mut fixed = 0;
        let mut broken = 0;
        let mut tv = 0.0;
        let mut action = 0.0;
        let mut timing = 0.0;
        let mut sizing = 0.0;
        let mut wagers = 0usize;
        let mut confusion = [[0usize; ACTION_COUNT]; ACTION_COUNT];
        let mut probabilities = Vec::with_capacity(rows.len());
        for ((observation, legal), &p0) in rows.iter().zip(baseline) {
            let (loss, p) = self
                .generator
                .score_observation_with_probabilities_encoded(profile, observation, legal)?;
            probabilities.push(p);
            let actual = usize::from(action_id(observation.observed.kind));
            let pred = predicted_action(&p);
            let base = predicted_action(&p0);
            correct += usize::from(pred == actual);
            changed += usize::from(pred != base);
            fixed += usize::from(base != actual && pred == actual);
            broken += usize::from(base == actual && pred != actual);
            confusion[actual][pred] += 1;
            tv += 0.5 * p.iter().zip(p0).map(|(a, b)| (a - b).abs()).sum::<f64>();
            action += loss.action;
            timing += loss.timing;
            sizing += loss.sizing;
            if matches!(
                observation.observed.kind,
                crate::behavioural::ActionKind::Bet | crate::behavioural::ActionKind::Raise
            ) {
                wagers += 1;
            }
        }
        Ok((
            json!({
                "decisions": rows.len(), "wagers": wagers, "correct": correct,
                "accuracy": correct as f64 / rows.len() as f64,
                "argmax_changed_vs_z0": changed, "wrong_to_right": fixed, "right_to_wrong": broken,
                "mean_tv_vs_z0": tv / rows.len() as f64, "confusion_actual_predicted": confusion,
                "action_nll": action / rows.len() as f64, "timing_nll": timing / rows.len() as f64,
                "sizing_nll_given_wager": (wagers > 0).then(|| sizing / wagers as f64),
                "joint_nll": (action + timing + sizing) / rows.len() as f64,
            }),
            probabilities,
        ))
    }

    /// Score the population reference before A or personalization are trained.
    /// Use the final evaluation cohort for comparable stage-to-stage scores.
    pub fn evaluate_blueprint<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        provider: &mut P,
    ) -> Result<ReferenceValidationReport, HierarchicalTrainingError> {
        self.evaluate_reference(dataset, partitions, None, provider)
    }

    /// Score a fresh Z1 using a frozen G and only exploitable Train hands.
    /// A trained Blueprint is sufficient; neither Personalization nor Momentary
    /// training is required. This is evaluation only, never an optimizer step.
    pub fn evaluate_personalization<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        history_hands: usize,
        provider: &mut P,
    ) -> Result<ReferenceValidationReport, HierarchicalTrainingError> {
        self.evaluate_reference(dataset, partitions, Some(history_hands), provider)
    }

    fn evaluation_baseline<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        id: u64,
        history_hands: usize,
        provider: &mut P,
    ) -> Result<PlayerBaseline, HierarchicalTrainingError> {
        if self.is_locked_analyzer() {
            if history_hands != 0 {
                return Err(HierarchicalTrainingError::InvalidPhaseOrHistory);
            }
            return self.locked_player_baseline();
        }
        let train_history = self.evaluation_train_history(dataset, partitions, id)?;
        self.personalize(id, &train_history, history_hands, provider)
    }

    fn evaluation_train_history(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        id: u64,
    ) -> Result<Vec<(u64, crate::behavioural::FeaturizedHand)>, HierarchicalTrainingError> {
        let memberships = dataset
            .subjects
            .get(&id)
            .ok_or(HierarchicalTrainingError::UnknownSubject(id))?;
        let mut train_history = memberships
            .iter()
            .filter_map(|membership| {
                let hand = &dataset.hands[membership.hand_slot];
                partitions.contains_train(hand.hand_index).then(|| {
                    (
                        hand.hand_index,
                        hand.materialize(membership.subject_position),
                    )
                })
            })
            .collect::<Vec<_>>();
        // Count actual exploitable hands, not memberships without decisions.
        train_history.retain(|(_, hand)| subject_decisions(hand).next().is_some());
        train_history.sort_unstable_by_key(|(index, _)| *index);
        Ok(train_history)
    }

    /// Traverse the checkpoint cohort on exactly one partition. The visitor receives
    /// only observed wagers. All decisions count toward coverage and duplicate checks.
    fn visit_sizing_wagers<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        partition: SizingExportPartition,
        provider: &mut P,
        mut visit: impl FnMut(
            u64,
            u64,
            u32,
            &GeneratorObservation,
            &LegalActionSpace,
        ) -> Result<(), HierarchicalTrainingError>,
    ) -> Result<(usize, usize), HierarchicalTrainingError> {
        use crate::behavioural::ActionKind;
        self.check_evaluation_dataset(dataset, partitions)?;
        selected_subjects(dataset, &self.last_subjects)?;
        let mut seen = HashSet::new();
        let mut decisions = 0usize;
        let mut wagers = 0usize;
        for &id in &self.last_subjects {
            let mut subject_count = 0usize;
            for membership in &dataset.subjects[&id] {
                let hand = &dataset.hands[membership.hand_slot];
                let included = match partition {
                    SizingExportPartition::Train => partitions.contains_train(hand.hand_index),
                    SizingExportPartition::Validation => partitions
                        .contains_evaluation(EvaluationPartition::Validation, hand.hand_index),
                };
                if !included {
                    continue;
                }
                let observed = hand.materialize(membership.subject_position);
                for row in subject_decisions(&observed) {
                    let sequence = observed.sequence_indexes()[row];
                    if !seen.insert((id, hand.hand_index, sequence)) {
                        return Err(HierarchicalTrainingError::DuplicateQueryDecision {
                            hand_index: hand.hand_index,
                            subject_id: id,
                            sequence_index: sequence,
                        });
                    }
                    decisions = decisions
                        .checked_add(1)
                        .ok_or(HierarchicalTrainingError::CountOverflow)?;
                    subject_count = subject_count
                        .checked_add(1)
                        .ok_or(HierarchicalTrainingError::CountOverflow)?;
                    let observation = decode_decision(&observed, row)?;
                    if !matches!(
                        observation.observed.kind,
                        ActionKind::Bet | ActionKind::Raise
                    ) {
                        continue;
                    }
                    let legal = lookup(provider, id, &observed, row)?;
                    visit(id, hand.hand_index, sequence, &observation, &legal)?;
                    wagers = wagers
                        .checked_add(1)
                        .ok_or(HierarchicalTrainingError::CountOverflow)?;
                }
            }
            if subject_count == 0 {
                return Err(HierarchicalTrainingError::InvalidSizingExport(format!(
                    "subject {id} has no decisions in {partition:?}"
                )));
            }
        }
        if wagers == 0 {
            return Err(HierarchicalTrainingError::InvalidSizingExport(
                "no wagers in selected partition".into(),
            ));
        }
        Ok((decisions, wagers))
    }

    /// Export Train observations, using the checkpoint solely to identify and
    /// verify the cohort. No model inference or adaptation is performed.
    pub fn write_sizing_reference_train<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        provider: &mut P,
        output: &mut impl Write,
    ) -> Result<(usize, usize), HierarchicalTrainingError> {
        self.check_evaluation_dataset(dataset, partitions)?;
        let header = json!({
            "record": "header", "format": "lechiffre.sizing-reference-train.v1", "partition": "train",
            "model_id": self.model_id()?, "subjects": self.training_subjects(),
            "dataset_fingerprint": dataset.dataset_fingerprint(),
            "manifest_fingerprint": partitions.manifest_fingerprint(),
            "legality_fingerprint": dataset.legality_fingerprint()?,
        });
        writeln!(output, "{header}")?;
        let (decisions, wagers) = self.visit_sizing_wagers(
            dataset,
            partitions,
            SizingExportPartition::Train,
            provider,
            |id, hand_index, sequence, observation, legal| {
                let mut value =
                    NeuralBehaviourGenerator::sizing_reference_observation(observation, legal)?;
                value["record"] = json!("wager");
                value["subject"] = json!(id);
                value["hand_index"] = json!(hand_index);
                value["sequence_index"] = json!(sequence);
                writeln!(output, "{value}")?;
                Ok(())
            },
        )?;
        let footer = json!({"record": "footer", "decisions": decisions, "wagers": wagers});
        writeln!(output, "{footer}")?;
        Ok((decisions, wagers))
    }

    /// Export Validation predictions at Z0 and an explicit positive Train history.
    /// Shared parameters remain frozen; Test decisions are never scored.
    pub fn write_sizing_validation<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        history: usize,
        provider: &mut P,
        output: &mut impl Write,
    ) -> Result<(usize, usize), HierarchicalTrainingError> {
        self.check_evaluation_dataset(dataset, partitions)?;
        if history == 0 || self.momentary_epochs != 0 {
            return Err(HierarchicalTrainingError::InvalidPhaseOrHistory);
        }
        let phase = if self.personalization_epochs == 0 {
            "B"
        } else {
            "P"
        };
        let model_id = self.model_id()?;
        let mut baselines = HashMap::new();
        for id in selected_subjects(dataset, &self.last_subjects)? {
            baselines.insert(
                id,
                self.evaluation_baseline(dataset, partitions, id, history, provider)?,
            );
        }
        self.visit_sizing_wagers(
            dataset,
            partitions,
            SizingExportPartition::Validation,
            provider,
            |id, hand_index, sequence, observation, legal| {
                for (budget, profile) in [
                    (0, self.blueprint.centre()),
                    (history, baselines[&id].profile()),
                ] {
                    let mut value =
                        self.generator
                            .sizing_diagnostic_row(profile, observation, legal)?;
                    value["phase"] = json!(phase);
                    value["model_id"] = json!(&model_id);
                    value["history"] = json!(budget);
                    value["subject"] = json!(id);
                    value["hand_index"] = json!(hand_index);
                    value["sequence_index"] = json!(sequence);
                    writeln!(output, "{value}")?;
                }
                Ok(())
            },
        )
    }

    /// Follow one fixed suffix of Train per subject, taking a snapshot after
    /// each complete hand. Every snapshot is evaluated on the same Validation.
    /// No shared model update, no Validation adaptation, no Test access.
    pub fn evaluate_personalization_trajectory<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        hands: usize,
        provider: &mut P,
    ) -> Result<Vec<ReferenceValidationReport>, HierarchicalTrainingError> {
        self.check_evaluation_dataset(dataset, partitions)?;
        selected_subjects(dataset, &self.last_subjects)?;
        if hands == 0 || self.is_locked_analyzer() {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        let adapter = PlayerBaselineAdapter::new(self.blueprint.clone(), self.baseline_config)?;
        let mut histories = HashMap::new();
        let mut states = HashMap::new();
        for &id in &self.last_subjects {
            let mut history = self.evaluation_train_history(dataset, partitions, id)?;
            if history.len() < hands {
                return Err(HierarchicalTrainingError::InsufficientHistory {
                    subject: id,
                    required: hands,
                    available: history.len(),
                });
            }
            let start = history.len() - hands;
            histories.insert(id, history.split_off(start));
            states.insert(id, adapter.initialize_player());
        }
        let mut reports = Vec::new();
        for n in 0..=hands {
            if n > 0 {
                for &id in &self.last_subjects {
                    let (hand_index, hand) = &histories[&id][n - 1];
                    let mut decisions = Vec::new();
                    for row in subject_decisions(hand) {
                        decisions.push((
                            decode_decision(hand, row)?,
                            lookup(provider, id, hand, row)?,
                        ));
                    }
                    let state = states
                        .get_mut(&id)
                        .ok_or(HierarchicalTrainingError::UnknownSubject(id))?;
                    adapter.adapt_hand(state, &self.generator, *hand_index, &decisions)?;
                }
            }
            reports.push(self.evaluate_reference_with_profiles(
                dataset,
                partitions,
                provider,
                |id, _| Ok(states[&id].baseline().profile().clone()),
            )?);
        }
        Ok(reports)
    }

    fn evaluate_reference<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        history_hands: Option<usize>,
        provider: &mut P,
    ) -> Result<ReferenceValidationReport, HierarchicalTrainingError> {
        self.evaluate_reference_with_profiles(dataset, partitions, provider, |id, provider| {
            match history_hands {
                None => Ok(self.blueprint.centre().clone()),
                Some(count) => Ok(self
                    .evaluation_baseline(dataset, partitions, id, count, provider)?
                    .profile()
                    .clone()),
            }
        })
    }

    fn evaluate_reference_with_profiles<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        provider: &mut P,
        mut profile_for: impl FnMut(
            u64,
            &mut P,
        ) -> Result<
            crate::behavioural::BehaviourProfile,
            HierarchicalTrainingError,
        >,
    ) -> Result<ReferenceValidationReport, HierarchicalTrainingError> {
        self.check_evaluation_dataset(dataset, partitions)?;
        selected_subjects(dataset, &self.last_subjects)?;
        let mut total = 0.0;
        let mut action = 0.0;
        let mut sizing = 0.0;
        let mut timing = 0.0;
        let mut decisions = 0usize;
        let mut wagers = 0usize;
        let mut correct = 0usize;
        for &id in &self.last_subjects {
            let profile = profile_for(id, provider)?;
            let mut subject_count = 0usize;
            for membership in &dataset.subjects[&id] {
                let hand = &dataset.hands[membership.hand_slot];
                if !partitions.contains_evaluation(EvaluationPartition::Validation, hand.hand_index)
                {
                    continue;
                }
                let observed = hand.materialize(membership.subject_position);
                for row in subject_decisions(&observed) {
                    let observation = decode_decision(&observed, row)?;
                    let legal = lookup(provider, id, &observed, row)?;
                    let (loss, probs) = self
                        .generator
                        .score_observation_with_probabilities_encoded(
                            &profile,
                            &observation,
                            &legal,
                        )?;
                    if predicted_action(&probs) == usize::from(action_id(observation.observed.kind))
                    {
                        correct += 1;
                    }
                    total += loss.total;
                    action += loss.action;
                    timing += loss.timing;
                    if matches!(
                        observation.observed.kind,
                        crate::behavioural::ActionKind::Bet | crate::behavioural::ActionKind::Raise
                    ) {
                        sizing += loss.sizing;
                        wagers += 1;
                    }
                    decisions += 1;
                    subject_count += 1;
                }
            }
            if subject_count == 0 {
                return Err(HierarchicalTrainingError::EmptyEvaluationSubject(
                    id,
                    EvaluationPartition::Validation,
                ));
            }
        }
        if decisions == 0 {
            return Err(HierarchicalTrainingError::EmptyValidation);
        }
        if ![total, action, sizing, timing]
            .iter()
            .all(|x| x.is_finite())
        {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        Ok(ReferenceValidationReport {
            decisions,
            wager_decisions: wagers,
            predictive_nll: total / decisions as f64,
            components: HierarchicalNllComponents {
                action: action / decisions as f64,
                sizing: (wagers > 0).then(|| sizing / wagers as f64),
                timing_log1p_ms: timing / decisions as f64,
            },
            action_accuracy: correct as f64 / decisions as f64,
        })
    }

    /// Model parameters and evaluation baselines are read-only. Z1 uses only
    /// full hands inside Train; neither Validation nor Test may adapt the player.
    /// In particular Test cannot consume Validation as support.
    pub fn evaluate<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        subjects: &[u64],
        partitions: &DatasetPartitions,
        partition: EvaluationPartition,
        provider: &mut P,
    ) -> Result<HierarchicalValidationReport, HierarchicalTrainingError> {
        let history_hands = if self.is_locked_analyzer() {
            0
        } else {
            self.last_episode
                .ok_or(HierarchicalTrainingError::NotTrained)?
                .support_hands
        };
        self.evaluate_with_history(
            dataset,
            subjects,
            partitions,
            partition,
            history_hands,
            provider,
        )
    }

    fn score_momentary_decision(
        &self,
        baseline: &PlayerBaseline,
        observation: &GeneratorObservation,
        legal: &LegalActionSpace,
        noise: &mut NoiseStream,
    ) -> Result<MomentaryScore, HierarchicalTrainingError> {
        let z2 = self.analyzer.infer_encoded(observation, baseline)?;
        let posterior = self.generator.score_observation_encoded(
            &z2.posterior().mean_profile()?,
            observation,
            legal,
        )?;
        let mut draws = Vec::with_capacity(Z2_PRIOR_MARGINAL_SAMPLES);
        let mut marginal_probabilities = [0.0; ACTION_COUNT];
        for _ in 0..Z2_PRIOR_MARGINAL_SAMPLES {
            let profile = z2
                .prior()
                .sample(&noise.sample(self.generator.latent_config().dimension()))?;
            let (loss, probabilities) = self
                .generator
                .score_observation_with_probabilities_encoded(&profile, observation, legal)?;
            for (sum, probability) in marginal_probabilities.iter_mut().zip(probabilities) {
                *sum += probability / Z2_PRIOR_MARGINAL_SAMPLES as f64;
            }
            draws.push(loss);
        }
        // Marginalize each joint prefix before taking the chain-rule differences.
        let joint = marginal_nll(draws.iter().map(|x| x.total))?;
        let action = marginal_nll(draws.iter().map(|x| x.action))?;
        let action_and_sizing = marginal_nll(draws.iter().map(|x| x.action + x.sizing))?;
        Ok(MomentaryScore {
            prior: ScoringLoss {
                total: joint,
                action,
                sizing: action_and_sizing - action,
                timing: joint - action_and_sizing,
            },
            probabilities: marginal_probabilities,
            posterior_nll: posterior.total,
            kl: z2.kl_to_prior()?,
        })
    }

    /// Compare explicit evidence budgets on the same held-out decisions. All
    /// shared parameters and per-subject evaluation baselines remain fixed.
    pub fn evaluate_with_history<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        subjects: &[u64],
        partitions: &DatasetPartitions,
        partition: EvaluationPartition,
        history_hands: usize,
        provider: &mut P,
    ) -> Result<HierarchicalValidationReport, HierarchicalTrainingError> {
        if self.momentary_epochs == 0 {
            return Err(HierarchicalTrainingError::NotTrained);
        }
        if self.is_locked_analyzer() && history_hands != 0 {
            return Err(HierarchicalTrainingError::InvalidPhaseOrHistory);
        }
        self.check_evaluation_dataset(dataset, partitions)?;
        selected_subjects(dataset, subjects)?;
        let mut correct = [0usize; 3];
        let mut sum = [0.0_f64; 4]; // z0, z1, marginal prior, posterior reconstruction
        let mut component_sums = [[0.0_f64; 3]; 3]; // z0, z1, marginal prior
        let mut kl = 0.0;
        let mut count = 0usize;
        let mut wager_count = 0usize;
        // The same standard-normal draws are used across candidate checkpoints.
        // This stream never touches self.noise and cannot change a resumed run.
        let mut eval_noise = NoiseStream::new(VALIDATION_NOISE_SEED)?;
        for &id in subjects {
            let memberships = dataset
                .subjects
                .get(&id)
                .ok_or(HierarchicalTrainingError::UnknownSubject(id))?;
            let baseline =
                self.evaluation_baseline(dataset, partitions, id, history_hands, provider)?;
            let mut subject_decisions_seen = 0usize;
            for membership in memberships {
                let hand = &dataset.hands[membership.hand_slot];
                if !partitions.contains_evaluation(partition, hand.hand_index) {
                    continue;
                }
                let observed = hand.materialize(membership.subject_position);
                for row in subject_decisions(&observed) {
                    let observation = decode_decision(&observed, row)?;
                    let legal = lookup(provider, id, &observed, row)?;
                    let (z0, z0_probs) = self
                        .generator
                        .score_observation_with_probabilities_encoded(
                            self.blueprint.centre(),
                            &observation,
                            &legal,
                        )?;
                    let (z1, z1_probs) = self
                        .generator
                        .score_observation_with_probabilities_encoded(
                            baseline.profile(),
                            &observation,
                            &legal,
                        )?;
                    let target = usize::from(action_id(observation.observed.kind));
                    for (slot, probabilities) in [(0, z0_probs), (1, z1_probs)] {
                        if predicted_action(&probabilities) == target {
                            correct[slot] += 1;
                        }
                    }
                    let momentary = self.score_momentary_decision(
                        &baseline,
                        &observation,
                        &legal,
                        &mut eval_noise,
                    )?;
                    if predicted_action(&momentary.probabilities) == target {
                        correct[2] += 1;
                    }
                    let is_wager = matches!(
                        observation.observed.kind,
                        crate::behavioural::ActionKind::Bet | crate::behavioural::ActionKind::Raise
                    );
                    sum[0] += z0.total;
                    sum[1] += z1.total;
                    sum[2] += momentary.prior.total;
                    sum[3] += momentary.posterior_nll;
                    for (slot, loss) in [(0, &z0), (1, &z1)] {
                        component_sums[slot][0] += loss.action;
                        if is_wager {
                            component_sums[slot][1] += loss.sizing;
                        }
                        component_sums[slot][2] += loss.timing;
                    }
                    component_sums[2][0] += momentary.prior.action;
                    if is_wager {
                        component_sums[2][1] += momentary.prior.sizing;
                    }
                    component_sums[2][2] += momentary.prior.timing;
                    if is_wager {
                        wager_count = wager_count
                            .checked_add(1)
                            .ok_or(HierarchicalTrainingError::CountOverflow)?;
                    }
                    kl += momentary.kl;
                    count = count
                        .checked_add(1)
                        .ok_or(HierarchicalTrainingError::CountOverflow)?;
                    subject_decisions_seen += 1;
                }
            }
            if subject_decisions_seen == 0 {
                return Err(HierarchicalTrainingError::EmptyEvaluationSubject(
                    id, partition,
                ));
            }
        }
        if count == 0 {
            return Err(HierarchicalTrainingError::EmptyValidation);
        }
        if !kl.is_finite()
            || sum.iter().any(|v| !v.is_finite())
            || component_sums.iter().flatten().any(|v| !v.is_finite())
        {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        let components = |values: [f64; 3]| HierarchicalNllComponents {
            action: values[0] / count as f64,
            sizing: (wager_count > 0).then(|| values[1] / wager_count as f64),
            timing_log1p_ms: values[2] / count as f64,
        };
        Ok(HierarchicalValidationReport {
            decisions: count,
            wager_decisions: wager_count,
            z2_prior_samples: Z2_PRIOR_MARGINAL_SAMPLES,
            history_hands,
            z0_action_accuracy: correct[0] as f64 / count as f64,
            z1_action_accuracy: correct[1] as f64 / count as f64,
            z2_prior_action_accuracy: correct[2] as f64 / count as f64,
            z0_predictive_nll: sum[0] / count as f64,
            z1_predictive_nll: sum[1] / count as f64,
            z2_prior_marginal_nll: sum[2] / count as f64,
            z2_posterior_reconstruction_nll: sum[3] / count as f64,
            z0_components: components(component_sums[0]),
            z1_components: components(component_sums[1]),
            z2_prior_marginal_components: components(component_sums[2]),
            mean_conditional_kl: kl / count as f64,
        })
    }
}

struct MomentaryScore {
    prior: ScoringLoss,
    probabilities: [f64; ACTION_COUNT],
    posterior_nll: f64,
    kl: f64,
}

fn canonical_isotropic_delta(
    gradient: &[f64],
    precision: f64,
    config: BaselineAdaptationConfig,
) -> Result<Vec<f64>, HierarchicalTrainingError> {
    if !precision.is_finite() || precision <= 0.0 {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    let mut delta = gradient
        .iter()
        .map(|g| -config.learning_rate() * g / precision)
        .collect::<Vec<_>>();
    let norm = delta.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !norm.is_finite() {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    if norm > config.max_step_prior_std() {
        let scale = config.max_step_prior_std() / norm;
        for x in &mut delta {
            *x *= scale;
        }
    }
    Ok(delta)
}

/// Scaled Hellinger distance squared. Its local quadratic term is the
/// predictive Fisher metric, and the exact distance is bounded by 2 sqrt(2).
fn canonical_action_distance_squared(a: &[f64; ACTION_COUNT], b: &[f64; ACTION_COUNT]) -> f64 {
    4.0 * a
        .iter()
        .zip(b)
        .map(|(p, q)| (p.sqrt() - q.sqrt()).powi(2))
        .sum::<f64>()
}

/// Deterministic argmax; ties retain the lowest action code.
fn predicted_action(probabilities: &[f64; ACTION_COUNT]) -> usize {
    let mut best = 0;
    for i in 1..ACTION_COUNT {
        if probabilities[i] > probabilities[best] {
            best = i;
        }
    }
    best
}

/// Stable negative log of the arithmetic mean of probabilities/densities.
/// Each input is already a joint or conditional negative log likelihood.
fn marginal_nll(losses: impl IntoIterator<Item = f64>) -> Result<f64, HierarchicalTrainingError> {
    let losses = losses.into_iter().collect::<Vec<_>>();
    if losses.is_empty() || losses.iter().any(|v| !v.is_finite()) {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    let maximum = losses.iter().map(|v| -v).fold(f64::NEG_INFINITY, f64::max);
    let mean_exp = losses
        .iter()
        .map(|loss| (-loss - maximum).exp())
        .sum::<f64>()
        / losses.len() as f64;
    let result = -maximum - mean_exp.ln();
    if !result.is_finite() {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    Ok(result)
}

fn selected_subjects(
    dataset: &BehaviourParquetDataset,
    subjects: &[u64],
) -> Result<Vec<u64>, HierarchicalTrainingError> {
    if subjects.is_empty() {
        return Err(HierarchicalTrainingError::EmptyTraining);
    }
    let mut unique = HashSet::new();
    for &id in subjects {
        if !unique.insert(id) {
            return Err(HierarchicalTrainingError::DuplicateSubject(id));
        }
        if !dataset.subjects.contains_key(&id) {
            return Err(HierarchicalTrainingError::UnknownSubject(id));
        }
    }
    Ok(subjects.to_vec())
}

fn collect_query<P: ExactLegalityProvider>(
    sample: &SubjectSample,
    provider: &mut P,
) -> Result<Vec<(GeneratorObservation, LegalActionSpace)>, HierarchicalTrainingError> {
    let mut result = Vec::new();
    for (_, hand) in &sample.query {
        for row in subject_decisions(hand) {
            result.push((
                decode_decision(hand, row)?,
                lookup(provider, sample.id, hand, row)?,
            ));
        }
    }
    if result.is_empty() {
        return Err(HierarchicalTrainingError::EmptyTraining);
    }
    Ok(result)
}

#[derive(Debug, Clone, Copy)]
enum SizingExportPartition {
    Train,
    Validation,
}

#[derive(Debug)]
pub enum HierarchicalTrainingError {
    InvalidAdaptiveCampaign(String),
    InvalidFisherGeometry(&'static str),
    InvalidConfiguration,
    InvalidSizingExport(String),
    InvalidPhaseOrHistory,
    TrainingPhaseCompleted,
    TrainingPartitionChanged,
    DatasetChanged,
    NotTrained,
    InvalidCheckpoint(String),
    CheckpointAlreadyExists(PathBuf),
    Io(io::Error),
    Json(serde_json::Error),
    LatentDimensionMismatch,
    UnknownSubject(u64),
    DuplicateSubject(u64),
    DuplicateTrainingHand {
        hand_index: u64,
        subject_id: u64,
    },
    DuplicateQueryDecision {
        hand_index: u64,
        subject_id: u64,
        sequence_index: u32,
    },
    InsufficientHistory {
        subject: u64,
        required: usize,
        available: usize,
    },
    EmptyTraining,
    PopulationCoverageMismatch {
        expected: usize,
        observed: usize,
    },
    EmptyValidation,
    EmptyEvaluationSubject(u64, EvaluationPartition),
    NonFiniteUpdate,
    CountOverflow,
    Generator(GeneratorError),
    Analyzer(AnalyzerError),
    Baseline(BaselineAdaptationError),
    Profile(BehaviourProfileError),
    Data(TrainingDataError),
    Legality(super::exact_legality::ExactLegalityError),
}
impl fmt::Display for HierarchicalTrainingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAdaptiveCampaign(message) => write!(f, "adaptive campaign: {message}"),
            Self::InvalidSizingExport(message) => write!(f, "invalid sizing export: {message}"),
            Self::InvalidCheckpoint(message) => write!(f, "checkpoint rejected: {message}"),
            Self::CheckpointAlreadyExists(path) => {
                write!(f, "checkpoint already exists: {}", path.display())
            }
            Self::Io(source) => write!(f, "I/O: {source}"),
            Self::Json(source) => write!(f, "JSON: {source}"),
            Self::Legality(source) => write!(f, "exact replay legality: {source}"),
            other => write!(f, "{other:?}"),
        }
    }
}
impl std::error::Error for HierarchicalTrainingError {}
impl From<io::Error> for HierarchicalTrainingError {
    fn from(v: io::Error) -> Self {
        Self::Io(v)
    }
}
impl From<serde_json::Error> for HierarchicalTrainingError {
    fn from(v: serde_json::Error) -> Self {
        Self::Json(v)
    }
}
impl From<GeneratorError> for HierarchicalTrainingError {
    fn from(value: GeneratorError) -> Self {
        Self::Generator(value)
    }
}
impl From<AnalyzerError> for HierarchicalTrainingError {
    fn from(value: AnalyzerError) -> Self {
        Self::Analyzer(value)
    }
}
impl From<BaselineAdaptationError> for HierarchicalTrainingError {
    fn from(value: BaselineAdaptationError) -> Self {
        Self::Baseline(value)
    }
}
impl From<BehaviourProfileError> for HierarchicalTrainingError {
    fn from(value: BehaviourProfileError) -> Self {
        Self::Profile(value)
    }
}
impl From<super::exact_legality::ExactLegalityError> for HierarchicalTrainingError {
    fn from(value: super::exact_legality::ExactLegalityError) -> Self {
        Self::Legality(value)
    }
}

impl From<TrainingDataError> for HierarchicalTrainingError {
    fn from(value: TrainingDataError) -> Self {
        Self::Data(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::behavioural::{
        ActionKind, ActionSizing, BehaviourLatentConfig, ObservedAction, PRE_ACTION_CONTEXT_WIDTH,
        Position, Street, WagerBounds,
    };

    pub(super) fn trainer() -> HierarchicalTrainer {
        let latent = BehaviourLatentConfig::new(4).unwrap();
        let blueprint =
            BehaviourBlueprint::new(latent.profile(vec![0.0; 4]).unwrap(), vec![1.0; 4]).unwrap();
        let generator = NeuralBehaviourGenerator::initialize(latent, 8, 42).unwrap();
        let analyzer = NeuralBehaviourAnalyzer::initialize(latent, 8, 43).unwrap();
        let gopt = Adam::new(&generator, 0.0005).unwrap();
        let aopt = AnalyzerAdam::new(&analyzer, 0.0005).unwrap();
        HierarchicalTrainer::new(
            blueprint,
            generator,
            analyzer,
            gopt,
            aopt,
            BaselineAdaptationConfig::new(0.2, 0.1).unwrap(),
            0.001,
            0.01,
            HierarchicalOptimizationConfig::new(4).unwrap(),
            41,
        )
        .unwrap()
    }

    #[test]
    fn direct_latent_diagnostic_uses_only_supplied_observations_and_keeps_model_fixed() {
        let t = trainer();
        let original = t.generator.parameters().clone();
        let rows = [decision(600), decision(800)];
        for action_only in [true, false] {
            let (z, fit) = t
                .fit_diagnostic_latent(&rows, &[0.5, 0.5], action_only, 3, 0.01)
                .unwrap();
            assert_eq!(z.dimension(), t.blueprint.centre().dimension());
            assert_eq!(fit["trace"].as_array().unwrap().len(), 4);
            let scores = t.diagnostic_profile_scores(&rows, &z).unwrap();
            assert_eq!(scores["decisions"].as_u64(), Some(2));
            assert_eq!(t.generator.parameters(), &original);
        }
    }

    pub(super) fn decision(ms: u32) -> (GeneratorObservation, LegalActionSpace) {
        let mut context = [0.0_f32; PRE_ACTION_CONTEXT_WIDTH];
        context[0] = 10.0;
        context[1] = 80.0;
        context[3] = 5.0;
        context[6] = 1.0;
        context[7] = 1.0;
        (
            GeneratorObservation {
                street: Street::Flop,
                actor_position: Position::Button,
                context_values: context,
                context_present: [1; PRE_ACTION_CONTEXT_WIDTH],
                observed: ObservedAction {
                    kind: ActionKind::Check,
                    is_all_in: false,
                    sizing: Some(ActionSizing {
                        amount_over_pot_before: 0.0,
                        amount_over_stack_before: 0.0,
                        raise_increment_over_pot_before: None,
                    }),
                    actor_aggression_streak_after: 0,
                    table_aggression_streak_after: 0,
                    decision_time_ms: Some(ms),
                },
            },
            LegalActionSpace {
                fold: false,
                check: true,
                call: false,
                bet: Some(WagerBounds {
                    min_added_chips: 1,
                    max_added_chips: 80,
                    chip_unit: 1,
                    big_blind_chips: 1,
                }),
                raise: None,
            },
        )
    }

    fn dataset() -> BehaviourParquetDataset {
        use super::super::{PersistedHand, SubjectMembership};
        use crate::behavioural::codebook::{action_id, position_id, street_id};
        use crate::behavioural::{ContinuousFeature, EVENT_CONTINUOUS_WIDTH, HandId};
        use crate::datasets::behaviour_parquet::BehaviourParquetDatasetSummary;
        use std::collections::BTreeMap;
        let mut hands = Vec::new();
        for index in 0_u64..9 {
            let kind = if index.is_multiple_of(2) {
                ActionKind::Check
            } else {
                ActionKind::Bet
            };
            let mut values = [0.0_f32; EVENT_CONTINUOUS_WIDTH];
            values[ContinuousFeature::PotBb as usize] = 10.0;
            values[ContinuousFeature::StackRemainingBb as usize] = 80.0;
            values[ContinuousFeature::CommittedThisHandBb as usize] = 5.0;
            values[ContinuousFeature::MinRaiseToBb as usize] = 1.0;
            values[ContinuousFeature::PlayersYetToAct as usize] = 1.0;
            values[ContinuousFeature::AmountOverPot as usize] =
                if kind == ActionKind::Bet { 0.5 } else { 0.0 };
            values[ContinuousFeature::AmountOverStack as usize] =
                if kind == ActionKind::Bet { 0.0625 } else { 0.0 };
            values[ContinuousFeature::DecisionTimeMs as usize] = 600.0;
            let mut present = [1_u8; EVENT_CONTINUOUS_WIDTH];
            present[ContinuousFeature::RaiseIncrementOverPot as usize] = 0;
            hands.push(PersistedHand {
                hand_id: HandId::new(format!("h{index}")),
                hand_index: index,
                players_at_table: 2,
                sequence_indexes: vec![0],
                categorical_without_subject: vec![[
                    i64::from(street_id(Street::Flop)),
                    i64::from(position_id(Position::Button)),
                    i64::from(action_id(kind)),
                    0,
                ]],
                continuous: vec![values],
                continuous_present: vec![present],
                decision_time_ms: vec![600],
            });
        }
        let memberships = (0..9)
            .map(|hand_slot| SubjectMembership {
                hand_slot,
                subject_position: Position::Button,
            })
            .collect::<Vec<_>>();
        BehaviourParquetDataset {
            summary: BehaviourParquetDatasetSummary {
                hands_seen: 9,
                hands_written: 9,
                events_written: 9,
                subject_hand_rows_written: 9,
                dropped_hands_missing_timing: 0,
                dropped_hands_invalid: 0,
            },
            hands,
            subjects: BTreeMap::from([(42, memberships)]),
            event_count: 9,
            exact_legality: Some(super::super::exact_legality::ExactLegalityIndex {
                by_decision: std::collections::HashMap::new(),
                fingerprint: "00000000000000000000000000000001".to_owned(),
            }),
        }
    }

    #[test]
    fn adaptive_campaign_pairs_players_and_aligns_b100_on_the_same_replay() {
        use super::super::SubjectMembership;
        use crate::behavioural::ContinuousFeature;

        let mut dataset = dataset();
        let held_out_slots = [1, 3, 5, 6, 7];
        let mut held_out_memberships = Vec::new();
        let mut partner_memberships = Vec::new();
        for (hand_slot, hand) in dataset.hands.iter_mut().enumerate() {
            let reserved = held_out_slots.contains(&hand_slot);
            let mut other = hand.categorical_without_subject[0];
            other[1] = i64::from(crate::behavioural::codebook::position_id(
                Position::BigBlind,
            ));
            hand.categorical_without_subject.push(other);
            hand.sequence_indexes.push(1);
            let mut continuous = hand.continuous[0];
            continuous[ContinuousFeature::DecisionTimeMs as usize] = 430.0;
            let present = hand.continuous_present[0];
            hand.continuous.push(continuous);
            hand.continuous_present.push(present);
            hand.decision_time_ms.push(430);
            if reserved {
                dataset.subjects.get_mut(&42).unwrap()[hand_slot].subject_position =
                    Position::BigBlind;
                held_out_memberships.push(SubjectMembership {
                    hand_slot,
                    subject_position: Position::Button,
                });
            } else {
                partner_memberships.push(SubjectMembership {
                    hand_slot,
                    subject_position: Position::BigBlind,
                });
            }
        }
        dataset.subjects.insert(43, held_out_memberships);
        dataset.subjects.insert(44, partner_memberships);
        dataset.event_count += 9;
        dataset.summary.events_written += 9;
        dataset.summary.subject_hand_rows_written += 9;
        let partitions = DatasetPartitions::canonical_for_test(&dataset);
        let mut sources = json!({
            "format": "lechiffre.hand-chronology.v2",
            "sources": [{
                "format": "pokernow-csv", "session_id": "fixture",
                "source_fingerprint": "00000000000000000000000000000000", "retained_hands": 9,
            }],
            "dataset_fingerprint": dataset.dataset_fingerprint(),
            "manifest_fingerprint": partitions.manifest_fingerprint(),
            "hands": (0..9).map(|i| json!({
                "hand_id": format!("h{i}"), "hand_index": i,
                "start_unix_ms": i * 100, "end_unix_ms": i * 100 + 10,
            })).collect::<Vec<_>>(),
        });
        // Deliberately invert two retained Train hands in source time.
        sources["hands"][2]["start_unix_ms"] = json!(400);
        sources["hands"][2]["end_unix_ms"] = json!(410);
        sources["hands"][4]["start_unix_ms"] = json!(200);
        sources["hands"][4]["end_unix_ms"] = json!(210);
        let chronology = VerifiedHandChronology::verify(&sources, &dataset, &partitions).unwrap();
        let mut overlap = sources.clone();
        overlap["hands"][1]["start_unix_ms"] = json!(205);
        overlap["hands"][1]["end_unix_ms"] = json!(215);
        assert!(VerifiedHandChronology::verify(&overlap, &dataset, &partitions).is_err());
        let mut cross_partition = sources.clone();
        cross_partition["hands"][5]["end_unix_ms"] = json!(605);
        assert!(VerifiedHandChronology::verify(&cross_partition, &dataset, &partitions).is_err());
        sources["hands"][1]["start_unix_ms"] = json!(201);
        assert!(VerifiedHandChronology::verify(&sources, &dataset, &partitions).is_err());

        let episode = TrainingEpisodeConfig::new(2, 1).unwrap();
        let mut b100 = trainer();
        let mut legal =
            |_: u64, _: &crate::behavioural::HandId, _: u32| Ok::<_, &'static str>(decision(600).1);
        b100.train_blueprint_epoch(&dataset, &[42, 43], &partitions, episode, &mut legal)
            .unwrap();
        // A one-epoch fixture exercises the B100 format/selection path without
        // executing 100 epochs in a test.
        b100.blueprint_epochs = 100;
        let b100_id = b100.model_id().unwrap();
        let mut initial = trainer();
        initial.baseline_config = BaselineAdaptationConfig::isotropic(0.2, 0.12).unwrap();
        let mut initial_update_count = None;
        let records = |report: &[u8]| {
            std::str::from_utf8(report)
                .unwrap()
                .lines()
                .map(|row| serde_json::from_str::<Value>(row).unwrap())
                .collect::<Vec<_>>()
        };
        for (p, g) in [(0.0, 0.0), (0.2, 0.0), (0.0, 0.02), (0.2, 0.02)] {
            let mut candidate = initial.clone();
            let config = AdaptiveBlueprintConfig::from_value(&json!({
                "epochs": 1, "held_out_subject_ids": [43], "personalization_weight": p,
                "geometry_weight": g, "momentary_weight": 0.2, "fisher_target": 0.05,
                "distortion_weight": 1.0, "inter_player_weight": 1.0,
                "geometry_epsilon": 0.05, "meta_epsilon": 0.002,
                "geometry_directions": 1, "probe_contexts": 2, "query_depths": [1, 2],
                "geometry_seed": 41,
            }))
            .unwrap();
            let mut training_legal = |id, hand: &crate::behavioural::HandId, _| {
                assert!(matches!(id, 42 | 44));
                assert!(matches!(hand.as_str(), "h0" | "h2" | "h4"), "{hand}");
                Ok::<_, &'static str>(decision(600).1)
            };
            let mut report = Vec::new();
            candidate
                .train_adaptive_blueprint(
                    &dataset,
                    &partitions,
                    &chronology,
                    &[42, 44],
                    episode,
                    &config,
                    &mut training_legal,
                    &mut report,
                )
                .unwrap();
            let training = records(&report);
            assert_eq!(training[0]["training_decisions_per_epoch"], json!(6));
            assert_eq!(training[0]["excluded_train_hands"], json!(3));
            for step in training.iter().filter(|row| row["record"] == "step") {
                let pair = &step["inter_player_geometry"];
                if g > 0.0 {
                    assert_ne!(pair["partner_subject_id"], step["subject_id"]);
                    assert!(pair["latent_distance_prior_units"].as_f64().unwrap() > 0.0);
                    assert!(pair["behavioral_distance"]["joint"].as_f64().unwrap() > 0.0);
                } else {
                    assert!(pair.is_null());
                }
            }
            assert!(candidate.is_adaptive_blueprint());
            if p == 0.0 && g == 0.0 {
                let mut locked = candidate.clone();
                let original_a = locked.analyzer.checkpoint_value();
                let original_steps = locked.analyzer_adam.steps();
                let original_frozen = locked.frozen_state_id().unwrap();
                let original_epochs = locked.completed_epochs();
                let mut trained = locked
                    .train_locked_analyzer(
                        &dataset,
                        &partitions,
                        &chronology,
                        1,
                        &mut training_legal,
                    )
                    .unwrap();
                let epoch = trained.pop().unwrap();
                assert_eq!(epoch.decisions, 6);
                assert_eq!(epoch.optimizer_steps, 2);
                assert_eq!(locked.frozen_state_id().unwrap(), original_frozen);
                assert_ne!(locked.analyzer.checkpoint_value(), original_a);
                assert_eq!(locked.analyzer_adam.steps(), original_steps + 2);
                assert_eq!(
                    locked.completed_epochs(),
                    (original_epochs.0, original_epochs.1, original_epochs.2 + 1)
                );
                assert_eq!(
                    locked.locked_player_baseline().unwrap(),
                    PlayerBaseline::from_blueprint(locked.blueprint())
                );
                let path = std::env::temp_dir()
                    .join(format!("lechiffre-locked-v14-{}.json", std::process::id()));
                locked.save_checkpoint(&path).unwrap();
                let restored = HierarchicalTrainer::load_checkpoint(&path).unwrap();
                std::fs::remove_file(path).unwrap();
                assert!(restored.is_locked_analyzer());
                assert!(restored.is_adaptive_blueprint());
                assert_eq!(restored.model_id().unwrap(), locked.model_id().unwrap());
                assert_eq!(restored.frozen_state_id().unwrap(), original_frozen);
                assert_eq!(restored.analyzer_adam.steps(), original_steps + 2);
                assert_eq!(restored.completed_epochs(), locked.completed_epochs());
            }
            assert_eq!(
                candidate.generator_adam.steps(),
                *initial_update_count.get_or_insert(candidate.generator_adam.steps())
            );
            assert!(
                candidate
                    .train_blueprint_epoch(
                        &dataset,
                        &[42, 44],
                        &partitions,
                        episode,
                        &mut training_legal,
                    )
                    .is_err()
            );
            if p == 0.0 || g == 0.0 {
                continue;
            }
            let id = candidate.model_id().unwrap();
            let path = std::env::temp_dir().join(format!(
                "lechiffre-adaptive-sealed-v2-{}.json",
                std::process::id()
            ));
            candidate.save_checkpoint(&path).unwrap();
            let candidate = HierarchicalTrainer::load_checkpoint(&path).unwrap();
            std::fs::remove_file(path).unwrap();
            assert_eq!(candidate.model_id().unwrap(), id);
            assert!(candidate.baseline_config().uses_isotropic_precision());
            let options = |partition, cohort, subject| {
                AdaptiveReplayConfig::from_value(&json!({
                    "partition": partition, "cohort": cohort, "subject_ids": [subject],
                    "history_window": 2, "max_prefix": 2, "heldout_probe_contexts": 1,
                }))
                .unwrap()
            };
            for (cohort, subject) in [("known", 42), ("unseen", 43)] {
                let replay = options("test", cohort, subject);
                let run = |model: &HierarchicalTrainer| {
                    let mut replay_legal = |_, hand: &crate::behavioural::HandId, _| {
                        assert_ne!(hand.as_str(), "h6");
                        Ok::<_, &'static str>(decision(600).1)
                    };
                    let mut output = Vec::new();
                    model
                        .write_adaptive_replay(
                            &dataset,
                            &partitions,
                            &chronology,
                            &config,
                            &replay,
                            &mut replay_legal,
                            &mut output,
                        )
                        .unwrap();
                    records(&output)
                };
                let rows = run(&candidate);
                let historical = run(&b100);
                assert_eq!(rows[0]["selection"], historical[0]["selection"]);
                assert_eq!(
                    rows[0]["selection_fingerprint"],
                    historical[0]["selection_fingerprint"]
                );
                assert_eq!(
                    historical[0]["declared_training_subject_ids"],
                    json!([42, 43])
                );
                if cohort == "unseen" {
                    assert_eq!(
                        rows[0]["cohort_training_exposure"],
                        "excluded_from_v14_training"
                    );
                    assert_eq!(
                        historical[0]["cohort_training_exposure"],
                        "included_in_v13_population_train"
                    );
                }
                let heldout = &rows[0]["selection"]["panels"]["heldout"][0];
                assert!(matches!(heldout["hand_index"].as_u64(), Some(7 | 8)));
                let train_probes = rows[0]["selection"]["panels"]["train_reference"]
                    .as_array()
                    .unwrap();
                for probe in train_probes {
                    assert!(matches!(probe["hand_index"].as_u64(), Some(0 | 2 | 4)));
                }
                let replay_contexts = train_probes
                    .iter()
                    .map(|probe| &probe["encoded_context"])
                    .collect::<Vec<_>>();
                assert_eq!(json!(replay_contexts), training[0]["probe_contexts"]);
                let prefix = rows
                    .iter()
                    .filter(|r| r["record"] == "subject_prefix")
                    .collect::<Vec<_>>();
                assert_eq!(prefix.len(), 3);
                assert_eq!(prefix[0]["subject_id"], json!(subject));
                assert!(prefix[0]["last_support_hand_index"].is_null());
                assert_eq!(
                    prefix[0]["z1"],
                    json!(candidate.blueprint.centre().as_slice())
                );
                for panel in ["train_reference", "heldout"] {
                    assert_eq!(
                        prefix[0]["geometry"][panel]["behavior_net"]["joint_squared"],
                        json!(0.0)
                    );
                    assert!(prefix[2]["geometry"][panel]["predictive_fisher"]["joint"]["eigenvalues_ascending"].is_array());
                }
                let indexes = if subject == 42 { [4, 2] } else { [3, 5] };
                assert_eq!(prefix[1]["last_support_hand_index"], json!(indexes[0]));
                assert_eq!(prefix[2]["last_support_hand_index"], json!(indexes[1]));
            }

            let historical = options("reserved_history", "unseen", 43);
            let mut historical_legal = |_, hand: &crate::behavioural::HandId, _| {
                assert!(!matches!(hand.as_str(), "h6" | "h7" | "h8"));
                Ok::<_, &'static str>(decision(600).1)
            };
            let mut historical_output = Vec::new();
            candidate
                .write_adaptive_replay(
                    &dataset,
                    &partitions,
                    &chronology,
                    &config,
                    &historical,
                    &mut historical_legal,
                    &mut historical_output,
                )
                .unwrap();
            let historical_rows = records(&historical_output);
            let selection = &historical_rows[0]["selection"];
            assert_eq!(
                selection["temporal_protocol"],
                "retrospective_identity_holdout"
            );
            assert_eq!(
                selection["subjects"][0]["support"][0]["hand_index"],
                json!(1)
            );
            assert_eq!(
                selection["subjects"][0]["support"][1]["hand_index"],
                json!(3)
            );
            assert_eq!(selection["subjects"][0]["query"][0]["hand_index"], json!(5));
            assert_eq!(selection["panels"]["heldout"][0]["hand_index"], json!(5));
            assert!(
                b100.write_adaptive_replay(
                    &dataset,
                    &partitions,
                    &chronology,
                    &config,
                    &historical,
                    &mut historical_legal,
                    &mut Vec::new()
                )
                .is_err()
            );

            let causal_config = AdaptiveBlueprintConfig::from_value(&json!({
                "epochs": 1, "held_out_subject_ids": [43], "personalization_weight": 0.0,
                "geometry_weight": 0.0, "momentary_weight": 0.2, "fisher_target": 0.05,
                "distortion_weight": 1.0, "inter_player_weight": 1.0,
                "geometry_epsilon": 0.05, "meta_epsilon": 0.002,
                "geometry_directions": 1, "probe_contexts": 2, "query_depths": [1],
                "geometry_seed": 41, "training_end_unix_ms": 350,
            }))
            .unwrap();
            let mut causal = initial.clone();
            let mut causal_training = Vec::new();
            let mut causal_legal = |subject, hand: &crate::behavioural::HandId, _| {
                assert!(matches!(subject, 42 | 44));
                assert!(matches!(hand.as_str(), "h0" | "h4"));
                Ok::<_, &'static str>(decision(600).1)
            };
            causal
                .train_adaptive_blueprint(
                    &dataset,
                    &partitions,
                    &chronology,
                    &[42, 44],
                    TrainingEpisodeConfig::new(1, 1).unwrap(),
                    &causal_config,
                    &mut causal_legal,
                    &mut causal_training,
                )
                .unwrap();
            assert_eq!(
                records(&causal_training)[0]["training_decisions_per_epoch"],
                json!(4)
            );
            let mut causal_output = Vec::new();
            causal
                .write_adaptive_replay(
                    &dataset,
                    &partitions,
                    &chronology,
                    &causal_config,
                    &historical,
                    &mut historical_legal,
                    &mut causal_output,
                )
                .unwrap();
            let causal_rows = records(&causal_output);
            let causal_selection = &causal_rows[0]["selection"];
            assert_eq!(
                causal_selection["temporal_protocol"],
                "prospective_at_query_start"
            );
            assert_eq!(causal_selection["subjects"], selection["subjects"]);
            for probe in causal_selection["panels"]["train_reference"]
                .as_array()
                .unwrap()
            {
                assert!(matches!(probe["hand_index"].as_u64(), Some(0 | 4)));
            }

            let mut output = Vec::new();
            let mut validation_legal = |_, hand: &crate::behavioural::HandId, _| {
                assert!(!matches!(hand.as_str(), "h7" | "h8"));
                Ok::<_, &'static str>(decision(600).1)
            };
            let validation = options("validation", "unseen", 43);
            candidate
                .write_adaptive_radius_calibration(
                    &b100,
                    &dataset,
                    &partitions,
                    &chronology,
                    &config,
                    &validation,
                    &[0.25, 1.0],
                    &mut validation_legal,
                    &mut output,
                )
                .unwrap();
            let calibration = records(&output);
            assert_eq!(
                calibration[0]["selection"]["panels"]["heldout"][0]["hand_index"],
                json!(6)
            );
            let global = calibration
                .iter()
                .filter(|r| r["record"] == "global_speed_curve")
                .collect::<Vec<_>>();
            assert_eq!(global.len(), 4);
            assert_eq!(global[0]["role"], "v13_b100");
            assert_eq!(global[3]["radius_multiplier_of_b100_bound"], json!(1.0));
            assert_eq!(
                global[3]["adaptation"]["theoretical_l2_step_supremum_prior_units"],
                global[0]["adaptation"]["theoretical_l2_step_supremum_prior_units"],
            );
            assert_eq!(global[3]["points"].as_array().unwrap().len(), 3);
            assert!(
                candidate
                    .write_adaptive_radius_calibration(
                        &b100,
                        &dataset,
                        &partitions,
                        &chronology,
                        &config,
                        &options("test", "known", 42),
                        &[1.0],
                        &mut validation_legal,
                        &mut output,
                    )
                    .is_err()
            );
            assert_eq!(candidate.model_id().unwrap(), id);
            assert_eq!(b100.model_id().unwrap(), b100_id);
        }
    }

    #[test]
    fn chronology_joins_original_source_markers_and_checks_full_dataset_coverage() {
        let mut dataset = dataset();
        let root =
            std::env::temp_dir().join(format!("lechiffre-chronology-v2-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let origin = 1_767_225_600_000_u64;
        let mut csv = String::from("entry,at,order\n");
        let mut json_hands = Vec::new();
        for (i, hand) in dataset.hands.iter_mut().enumerate() {
            let t = (i as u64) * 2;
            if i.is_multiple_of(2) {
                hand.hand_id = format!("PokerNow:csv:h{i}").into();
                csv.push_str(&format!(
                    "\"-- starting hand #{i} (id: h{i}) (dealer: \"\"Alice\"\") --\",2026-01-01T00:00:{t:02}Z,{}\n-- ending hand #{i} --,2026-01-01T00:00:{:02}Z,{}\n",
                    10 * i, t + 1, 10 * i + 1,
                ));
            } else {
                hand.hand_id = format!("PokerLater:json:h{i}").into();
                json_hands.push(json!({
                    "handId": format!("h{i}"), "startedAt": origin + 1000 * t,
                    "final": {"phase": "complete", "entries": [
                        {"kind": "handComplete", "at": origin + 1000 * (t + 1)},
                    ]},
                }));
            }
        }
        let csv_path = root.join("source.csv");
        let json_path = root.join("source.json");
        fs::write(&csv_path, csv).unwrap();
        fs::write(
            &json_path,
            json!({
                "format": "pokerlater-session-log", "version": 1, "hands": json_hands,
            })
            .to_string(),
        )
        .unwrap();
        let partitions = DatasetPartitions::canonical_for_test(&dataset);
        let sources = [(csv_path, "csv".into()), (json_path, "json".into())];
        let result = VerifiedHandChronology::generate(&dataset, &partitions, &sources).unwrap();
        assert_eq!(result["hands"][0]["start_unix_ms"], json!(origin));
        assert_eq!(result["hands"][1]["end_unix_ms"], json!(origin + 3000));
        assert_eq!(result["hands"][8]["end_unix_ms"], json!(origin + 17_000));
        assert!(VerifiedHandChronology::generate(&dataset, &partitions, &sources[..1]).is_err());
        assert!(VerifiedHandChronology::verify(&result, &dataset, &partitions).is_ok());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn three_training_phases_preserve_global_future_partition() {
        let dataset = dataset();
        let partitions = DatasetPartitions::canonical_for_test(&dataset);
        let episode = TrainingEpisodeConfig::new(3, 3).unwrap();
        let mut trainer = trainer();
        let seen = std::cell::RefCell::new(Vec::<String>::new());
        let mut legal_source = |_: u64,
                                hand: &crate::behavioural::HandId,
                                _: u32|
         -> Result<LegalActionSpace, &'static str> {
            seen.borrow_mut().push(hand.as_str().to_owned());
            Ok(decision(600).1)
        };
        let baseline = trainer
            .train_blueprint_epoch(&dataset, &[42], &partitions, episode, &mut legal_source)
            .unwrap();
        assert_eq!(baseline.phase, HierarchicalPhase::Blueprint);
        assert_eq!(baseline.decisions, 6);
        assert_eq!(baseline.optimizer_steps, 2); // final incomplete mini-batch included
        assert_eq!(
            seen.borrow().iter().map(String::as_str).collect::<Vec<_>>(),
            vec!["h0", "h1", "h2", "h3", "h4", "h5"]
        );
        seen.borrow_mut().clear();
        let personal = trainer
            .train_personalization_epoch(&dataset, &[42], &partitions, episode, &mut legal_source)
            .unwrap();
        assert_eq!(personal.decisions, 6);
        assert_eq!(personal.optimizer_steps, 2);
        assert_eq!(
            seen.borrow().iter().map(String::as_str).collect::<Vec<_>>(),
            vec!["h0", "h1", "h2", "h3", "h4", "h5"]
        );
        assert!(
            !seen
                .borrow()
                .iter()
                .any(|x| ["h6", "h7", "h8"].contains(&x.as_str()))
        );
        let p = trainer
            .evaluate_personalization(&dataset, &partitions, 2, &mut legal_source)
            .unwrap();
        assert_eq!(p.decisions, 1);
        assert!(p.predictive_nll.is_finite());
        seen.borrow_mut().clear();
        let momentary = trainer
            .train_momentary_epoch(&dataset, &[42], &partitions, episode, 2, &mut legal_source)
            .unwrap();
        assert_eq!(momentary.decisions, 3);
        assert!(momentary.mean_conditional_kl.unwrap().is_finite());
        assert!(
            !seen
                .borrow()
                .iter()
                .any(|x| ["h6", "h7", "h8"].contains(&x.as_str()))
        );
        let report = trainer
            .evaluate(
                &dataset,
                &[42],
                &partitions,
                EvaluationPartition::Validation,
                &mut legal_source,
            )
            .unwrap();
        assert_eq!(report.decisions, 1);
        assert_eq!(report.z2_prior_samples, Z2_PRIOR_MARGINAL_SAMPLES);
        assert!(report.z2_prior_marginal_nll.is_finite());
        let repeat = trainer
            .evaluate(
                &dataset,
                &[42],
                &partitions,
                EvaluationPartition::Validation,
                &mut legal_source,
            )
            .unwrap();
        assert_eq!(report, repeat);
        let zero = trainer
            .evaluate_with_history(
                &dataset,
                &[42],
                &partitions,
                EvaluationPartition::Validation,
                0,
                &mut legal_source,
            )
            .unwrap();
        assert_eq!(zero.decisions, report.decisions);
        assert_eq!(zero.z0_predictive_nll, zero.z1_predictive_nll);
        assert_eq!(zero.z0_action_accuracy, zero.z1_action_accuracy);
        assert_eq!(zero.history_hands, 0);
        assert!((0.0..=1.0).contains(&zero.z2_prior_action_accuracy));
        assert!(matches!(
            trainer.evaluate_with_history(
                &dataset,
                &[42],
                &partitions,
                EvaluationPartition::Validation,
                7,
                &mut legal_source
            ),
            Err(HierarchicalTrainingError::InsufficientHistory { .. })
        ));

        assert!(
            !seen
                .borrow()
                .iter()
                .any(|id| ["h7", "h8"].contains(&id.as_str()))
        );
        seen.borrow_mut().clear();
        let test_report = trainer
            .evaluate(
                &dataset,
                &[42],
                &partitions,
                EvaluationPartition::Test,
                &mut legal_source,
            )
            .unwrap();
        assert_eq!(test_report.decisions, 2);
        assert!(!seen.borrow().iter().any(|id| id == "h6"));
        for value in [
            report.z0_predictive_nll,
            report.z1_predictive_nll,
            report.z2_prior_marginal_nll,
            report.z2_posterior_reconstruction_nll,
        ] {
            assert!(value.is_finite());
        }
        assert_eq!(trainer.completed_epochs(), (1, 1, 1));
    }

    #[test]
    fn blueprint_includes_unselected_subject_decisions() {
        use super::super::SubjectMembership;
        use crate::behavioural::codebook::position_id;
        let mut data = dataset();
        let hand = &mut data.hands[0];
        let mut categorical = hand.categorical_without_subject[0];
        categorical[1] = i64::from(position_id(Position::BigBlind));
        hand.categorical_without_subject.push(categorical);
        hand.sequence_indexes.push(1);
        let continuous = hand.continuous[0];
        let present = hand.continuous_present[0];
        let timing = hand.decision_time_ms[0];
        hand.continuous.push(continuous);
        hand.continuous_present.push(present);
        hand.decision_time_ms.push(timing);
        data.event_count += 1;
        data.summary.events_written += 1;
        data.summary.subject_hand_rows_written += 1;
        data.subjects.insert(
            99,
            vec![SubjectMembership {
                hand_slot: 0,
                subject_position: Position::BigBlind,
            }],
        );
        let partitions = DatasetPartitions::canonical_for_test(&data);
        let mut trainer = trainer();
        let mut seen = Vec::new();
        let mut provider =
            |id: u64, _: &crate::behavioural::HandId, sequence: u32| -> Result<_, &'static str> {
                seen.push((id, sequence));
                Ok(decision(600).1)
            };
        let report = trainer
            .train_blueprint_epoch(
                &data,
                &[42],
                &partitions,
                TrainingEpisodeConfig::new(3, 3).unwrap(),
                &mut provider,
            )
            .unwrap();
        assert_eq!(report.decisions, 7);
        assert_eq!(report.optimizer_steps, 2);
        assert!(seen.contains(&(99, 1)));
        assert_eq!(trainer.training_subjects(), &[42]);
    }

    #[test]
    fn blueprint_checkpoint_is_evaluable_before_momentary() {
        let data = dataset();
        let partitions = DatasetPartitions::canonical_for_test(&data);
        let episode = TrainingEpisodeConfig::new(3, 3).unwrap();
        let mut trainer = trainer();
        let mut provider = |_: u64,
                            _: &crate::behavioural::HandId,
                            _: u32|
         -> Result<_, &'static str> { Ok(decision(600).1) };
        trainer
            .train_blueprint_epoch(&data, &[42], &partitions, episode, &mut provider)
            .unwrap();
        let report = trainer
            .evaluate_blueprint(&data, &partitions, &mut provider)
            .unwrap();
        assert_eq!(report.decisions, 1);
        assert!(report.predictive_nll.is_finite());
        assert!(matches!(
            trainer.evaluate(
                &data,
                &[42],
                &partitions,
                EvaluationPartition::Validation,
                &mut provider
            ),
            Err(HierarchicalTrainingError::NotTrained)
        ));
    }

    #[test]
    fn frozen_personalization_benchmark_requires_only_trained_blueprint() {
        let data = dataset();
        let partitions = DatasetPartitions::canonical_for_test(&data);
        let episode = TrainingEpisodeConfig::new(3, 3).unwrap();
        let mut trainer = trainer();
        let mut provider = |_: u64,
                            _: &crate::behavioural::HandId,
                            _: u32|
         -> Result<_, &'static str> { Ok(decision(600).1) };
        assert!(matches!(
            trainer.evaluate_personalization(&data, &partitions, 0, &mut provider),
            Err(HierarchicalTrainingError::NotTrained)
        ));
        trainer
            .train_blueprint_epoch(&data, &[42], &partitions, episode, &mut provider)
            .unwrap();
        let model_id = trainer.model_id().unwrap();
        let generator_optimizer = trainer.generator_adam.checkpoint_value();
        let analyzer_optimizer = trainer.analyzer_adam.checkpoint_value();
        let noise_state = trainer.noise.state;
        let reference = trainer
            .evaluate_blueprint(&data, &partitions, &mut provider)
            .unwrap();
        let zero = trainer
            .evaluate_personalization(&data, &partitions, 0, &mut provider)
            .unwrap();
        assert_eq!(reference, zero);
        let adapted = trainer
            .evaluate_personalization(&data, &partitions, 2, &mut provider)
            .unwrap();
        assert_eq!(adapted.decisions, reference.decisions);
        assert_eq!(adapted.wager_decisions, reference.wager_decisions);
        assert!(adapted.predictive_nll.is_finite());
        assert_eq!(
            adapted,
            trainer
                .evaluate_personalization(&data, &partitions, 2, &mut provider)
                .unwrap()
        );
        assert!(matches!(
            trainer.evaluate_personalization(&data, &partitions, 7, &mut provider),
            Err(HierarchicalTrainingError::InsufficientHistory { .. })
        ));
        assert_eq!(trainer.completed_epochs(), (1, 0, 0));
        assert_eq!(trainer.model_id().unwrap(), model_id);
        assert_eq!(
            trainer.generator_adam.checkpoint_value(),
            generator_optimizer
        );
        assert_eq!(trainer.analyzer_adam.checkpoint_value(), analyzer_optimizer);
        assert_eq!(trainer.noise.state, noise_state);
    }

    #[test]
    fn personalization_trajectory_adapts_each_support_hand_once() {
        let data = dataset();
        let partitions = DatasetPartitions::canonical_for_test(&data);
        let episode = TrainingEpisodeConfig::new(3, 3).unwrap();
        let mut trainer = trainer();
        let seen = std::cell::RefCell::new(Vec::new());
        let mut provider =
            |_: u64, hand: &crate::behavioural::HandId, _: u32| -> Result<_, &'static str> {
                seen.borrow_mut().push(hand.as_str().to_owned());
                Ok(decision(600).1)
            };
        trainer
            .train_blueprint_epoch(&data, &[42], &partitions, episode, &mut provider)
            .unwrap();
        let model_id = trainer.model_id().unwrap();
        let reference = trainer
            .evaluate_blueprint(&data, &partitions, &mut provider)
            .unwrap();
        seen.borrow_mut().clear();
        let reports = trainer
            .evaluate_personalization_trajectory(&data, &partitions, 3, &mut provider)
            .unwrap();
        assert_eq!(reports.len(), 4);
        assert_eq!(reports[0], reference);
        assert_eq!(
            seen.borrow().iter().map(String::as_str).collect::<Vec<_>>(),
            vec!["h6", "h3", "h6", "h4", "h6", "h5", "h6"]
        );
        assert_eq!(
            reports[3],
            trainer
                .evaluate_personalization(&data, &partitions, 3, &mut provider)
                .unwrap()
        );
        assert!(matches!(
            trainer.evaluate_personalization_trajectory(&data, &partitions, 7, &mut provider),
            Err(HierarchicalTrainingError::InsufficientHistory { .. })
        ));
        assert_eq!(trainer.model_id().unwrap(), model_id);
        assert_eq!(trainer.completed_epochs(), (1, 0, 0));
    }

    #[test]
    fn action_fisher_whitening_equalizes_correlated_directions_and_rejects_rank_loss() {
        let f = vec![vec![10.0, 3.0], vec![3.0, 1.25]];
        let w = ActionFisherWhitening::from_fisher(&f).unwrap();
        assert!(w.spectrum[0] > w.spectrum[1]);
        assert!(w.residual < 1e-10);
        assert!((w.scale * w.scale - 5.625).abs() < 1e-12);
        assert!((w.transform[0][1] - w.transform[1][0]).abs() < 1e-12);
        assert!(ActionFisherWhitening::from_fisher(&[vec![1.0, 2.0], vec![2.0, 4.0]]).is_err());
    }

    #[test]
    fn action_fisher_whitening_uses_train_only_and_preserves_zero_history() {
        use crate::behavioural::{ContinuousFeature, codebook::street_id};
        let mut data = dataset();
        // Vary pre-action contexts to supply independent predictive directions.
        // The original constant-context fixture has rank one and must not be
        // silently regularized into an invertible matrix.
        for (i, hand) in data.hands.iter_mut().enumerate() {
            let pot = [2.0_f32, 9.0, 40.0, 7.0, 120.0, 21.0, 15.0, 5.0, 80.0][i];
            hand.continuous[0][ContinuousFeature::PotBb as usize] = pot;
            hand.continuous[0][ContinuousFeature::CommittedThisHandBb as usize] = pot / 2.0;
            hand.continuous[0][ContinuousFeature::AmountOverPot as usize] =
                if i.is_multiple_of(2) { 0.0 } else { 5.0 / pot };
            hand.categorical_without_subject[0][0] = i64::from(street_id(
                [Street::Flop, Street::Turn, Street::River][i % 3],
            ));
        }
        let partitions = DatasetPartitions::canonical_for_test(&data);
        let episode = TrainingEpisodeConfig::new(3, 3).unwrap();
        let mut t = trainer();
        let mut seen = Vec::new();
        let mut provider =
            |_: u64, hand: &crate::behavioural::HandId, _: u32| -> Result<_, &'static str> {
                seen.push(hand.as_str().to_owned());
                Ok(decision(600).1)
            };
        for _ in 0..100 {
            t.train_blueprint_epoch(&data, &[42], &partitions, episode, &mut provider)
                .unwrap();
        }
        seen.clear();
        let before = t.model_id().unwrap();
        let report = t
            .diagnose_action_fisher_whitening(
                &data,
                &partitions,
                2,
                &mut |_: u64,
                      hand: &crate::behavioural::HandId,
                      _: u32|
                 -> Result<_, &'static str> {
                    seen.push(hand.as_str().to_owned());
                    Ok(decision(600).1)
                },
            )
            .unwrap();
        assert_eq!(&seen[..6], &["h0", "h1", "h2", "h3", "h4", "h5"]);
        assert!(!seen.iter().any(|s| s == "h7" || s == "h8"));
        assert_eq!(
            report["predictive_action_fisher_at_z0"]["train"]["decisions"],
            json!(6)
        );
        assert_eq!(
            report["predictive_action_fisher_at_z0"]["validation"]["decisions"],
            json!(1)
        );
        let steps = report["subjects"][0]["trajectory"].as_array().unwrap();
        assert_eq!(steps.len(), 3);
        assert_eq!(
            steps[0]["reference"]["profile"],
            steps[0]["whitened"]["profile"]
        );
        assert_eq!(
            steps[0]["reference"]["validation"],
            steps[0]["whitened"]["validation"]
        );
        assert_eq!(steps[1]["hand_index"], json!(4));
        assert_eq!(steps[2]["hand_index"], json!(5));
        assert_eq!(t.model_id().unwrap(), before);
        assert_eq!(t.completed_epochs(), (100, 0, 0));
    }

    #[test]
    fn canonical_isotropic_update_commutes_with_rotation() {
        let config = BaselineAdaptationConfig::new(1.0, 0.1).unwrap();
        let g = [3.0, 4.0];
        let rotated = [-4.0, 3.0];
        let a = canonical_isotropic_delta(&g, 2.0, config).unwrap();
        let b = canonical_isotropic_delta(&rotated, 2.0, config).unwrap();
        assert!((a[0] - b[1]).abs() < 1e-14);
        assert!((a[1] + b[0]).abs() < 1e-14);
        assert!((a.iter().map(|x| x * x).sum::<f64>().sqrt() - 0.1).abs() < 1e-14);
    }

    #[test]
    fn canonical_action_distance_is_symmetric_and_bounded() {
        let p = [1.0, 0.0, 0.0, 0.0, 0.0];
        let q = [0.0, 1.0, 0.0, 0.0, 0.0];
        assert_eq!(canonical_action_distance_squared(&p, &p), 0.0);
        assert_eq!(canonical_action_distance_squared(&p, &q), 8.0);
        assert_eq!(
            canonical_action_distance_squared(&p, &q),
            canonical_action_distance_squared(&q, &p)
        );
    }

    #[test]
    fn canonical_speed_coordinate_change_preserves_trace_update() {
        let f = vec![vec![10.0, 3.0], vec![3.0, 1.25]];
        let w = ActionFisherWhitening::from_fisher(&f).unwrap();
        let scale = w.scale;
        let unit: Vec<Vec<f64>> = w
            .transform
            .iter()
            .map(|row| row.iter().map(|x| x / scale).collect())
            .collect();
        let corrected = ActionFisherWhitening::congruence(&f, &unit).unwrap();
        for (i, row) in corrected.iter().enumerate() {
            for (j, &v) in row.iter().enumerate() {
                assert!((v - if i == j { 1.0 } else { 0.0 }).abs() < 1e-10);
            }
        }
        let g: f64 = 0.3;
        let p: f64 = 1.2;
        let lr: f64 = 0.2;
        let cap: f64 = 0.1;
        let old = (-lr * g / p).clamp(-cap, cap) * scale;
        let new = (-lr * (g / scale) / (p / (scale * scale))).clamp(-cap * scale, cap * scale);
        assert!((old - new).abs() < 1e-14);
    }

    #[test]
    fn canonical_speed_preserves_model_and_uses_identical_support() {
        use crate::behavioural::{ContinuousFeature, codebook::street_id};
        let mut data = dataset();
        for (i, hand) in data.hands.iter_mut().enumerate() {
            let pot = [2.0_f32, 9.0, 40.0, 7.0, 120.0, 21.0, 15.0, 5.0, 80.0][i];
            hand.continuous[0][ContinuousFeature::PotBb as usize] = pot;
            hand.continuous[0][ContinuousFeature::CommittedThisHandBb as usize] = pot / 2.0;
            hand.continuous[0][ContinuousFeature::AmountOverPot as usize] =
                if i.is_multiple_of(2) { 0.0 } else { 5.0 / pot };
            hand.categorical_without_subject[0][0] = i64::from(street_id(
                [Street::Flop, Street::Turn, Street::River][i % 3],
            ));
        }
        let partitions = DatasetPartitions::canonical_for_test(&data);
        let episode = TrainingEpisodeConfig::new(3, 3).unwrap();
        let mut t = trainer();
        let mut seen = Vec::new();
        let mut provider =
            |_: u64, hand: &crate::behavioural::HandId, _: u32| -> Result<_, &'static str> {
                seen.push(hand.as_str().to_owned());
                Ok(decision(600).1)
            };
        for _ in 0..100 {
            t.train_blueprint_epoch(&data, &[42], &partitions, episode, &mut provider)
                .unwrap();
        }
        seen.clear();
        let before = t.model_id().unwrap();
        let report = t
            .diagnose_canonical_latent_speed(
                &data,
                &partitions,
                2,
                &mut |_: u64,
                      hand: &crate::behavioural::HandId,
                      _: u32|
                 -> Result<_, &'static str> {
                    seen.push(hand.as_str().to_owned());
                    Ok(decision(600).1)
                },
            )
            .unwrap();
        assert_eq!(&seen[..6], &["h0", "h1", "h2", "h3", "h4", "h5"]);
        assert!(!seen.iter().any(|s| s == "h7" || s == "h8"));
        assert_eq!(report["train_decisions"], json!(6));
        assert_eq!(report["validation_decisions"], json!(1));
        assert_eq!(report["policies"].as_array().unwrap().len(), 14);
        let trajectory = report["subjects"][0]["trajectory"].as_array().unwrap();
        assert_eq!(trajectory.len(), 3);
        for step in trajectory {
            let policies = step["policies"].as_array().unwrap();
            assert_eq!(policies.len(), 15);
            assert!(
                policies
                    .iter()
                    .all(|r| r["validation"]["decisions"] == json!(1))
            );
        }
        assert_eq!(trajectory[1]["hand_index"], json!(4));
        assert_eq!(trajectory[2]["hand_index"], json!(5));
        assert_eq!(t.model_id().unwrap(), before);
        assert_eq!(t.completed_epochs(), (100, 0, 0));
    }

    #[test]
    fn marginal_nll_uses_logmeanexp_not_mean_nll() {
        let equal = marginal_nll([3.0, 3.0]).unwrap();
        assert!((equal - 3.0).abs() < 1e-12);
        let expected = -(((-0.1_f64).exp() + (-2.0_f64).exp()) / 2.0).ln();
        assert!((marginal_nll([0.1, 2.0]).unwrap() - expected).abs() < 1e-12);
        let action = marginal_nll([0.1, 1.0]).unwrap();
        let action_sizing = marginal_nll([0.1 + 2.0, 1.0 + 0.5]).unwrap();
        let joint = marginal_nll([0.1 + 2.0 + 0.7, 1.0 + 0.5 + 1.2]).unwrap();
        let sizing_given_action = action_sizing - action;
        let timing_given_action_sizing = joint - action_sizing;
        assert!((action + sizing_given_action + timing_given_action_sizing - joint).abs() < 1e-12);
        assert!(marginal_nll([f64::INFINITY]).is_err());
        assert!(marginal_nll(std::iter::empty()).is_err());
        let stable = marginal_nll([50_000.0, 50_001.0]).unwrap();
        assert!(stable.is_finite());
    }

    #[test]
    fn encoded_prior_never_observes_action_or_timing() {
        let trainer = trainer();
        let baseline = PlayerBaselineAdapter::new(
            trainer.blueprint().clone(),
            BaselineAdaptationConfig::new(0.2, 0.1).unwrap(),
        )
        .unwrap()
        .initialize_player();
        let a = decision(500);
        let b = decision(20000);
        let prior_a = trainer
            .analyzer
            .prior_encoded(&a.0, baseline.baseline())
            .unwrap();
        let prior_b = trainer
            .analyzer
            .prior_encoded(&b.0, baseline.baseline())
            .unwrap();
        assert_eq!(prior_a, prior_b);
        let post_a = trainer
            .analyzer
            .infer_encoded(&a.0, baseline.baseline())
            .unwrap();
        let post_b = trainer
            .analyzer
            .infer_encoded(&b.0, baseline.baseline())
            .unwrap();
        assert_ne!(post_a.posterior(), post_b.posterior());
    }

    #[test]
    fn personalization_mixes_subjects_and_resets_independent_trajectories() {
        use super::super::SubjectMembership;
        use crate::behavioural::ContinuousFeature;
        use crate::behavioural::codebook::position_id;

        let mut data = dataset();
        // Two subjects with different timing histories, both present in every hand.
        for hand in &mut data.hands {
            let mut categorical = hand.categorical_without_subject[0];
            categorical[1] = i64::from(position_id(Position::BigBlind));
            let mut continuous = hand.continuous[0];
            continuous[ContinuousFeature::DecisionTimeMs as usize] = 6000.0;
            let present = hand.continuous_present[0];
            hand.categorical_without_subject.push(categorical);
            hand.sequence_indexes.push(1);
            hand.continuous.push(continuous);
            hand.continuous_present.push(present);
            hand.decision_time_ms.push(6000);
        }
        let hand_count = data.hands.len();
        data.event_count += hand_count;
        data.summary.events_written += hand_count as u64;
        data.summary.subject_hand_rows_written += hand_count as u64;
        data.subjects.insert(
            99,
            (0..hand_count)
                .map(|hand_slot| SubjectMembership {
                    hand_slot,
                    subject_position: Position::BigBlind,
                })
                .collect(),
        );
        let partitions = DatasetPartitions::canonical_for_test(&data);
        let episode = TrainingEpisodeConfig::new(2, 3).unwrap();
        let mut initial = trainer();
        initial.optimization = HierarchicalOptimizationConfig::new(3).unwrap();
        let subjects = [99, 42]; // deliberately opposite the ingestion tie-break
        let mut provider = |_: u64,
                            _: &crate::behavioural::HandId,
                            _: u32|
         -> Result<_, &'static str> { Ok(decision(600).1) };
        initial
            .train_blueprint_epoch(&data, &subjects, &partitions, episode, &mut provider)
            .unwrap();
        // Independent oracle: two-hand trajectories per player, one update per
        // hand, exact three-decision batches in ingestion order.
        let ordered = (0_usize..6)
            .flat_map(|index| {
                [
                    (index, 42, Position::Button, 0),
                    (index, 99, Position::BigBlind, 1),
                ]
            })
            .collect::<Vec<_>>();
        let mut actual = initial.clone();
        let mut expected = initial.clone();
        let adapter =
            PlayerBaselineAdapter::new(initial.blueprint.clone(), initial.baseline_config).unwrap();
        let mut states = [adapter.initialize_player(), adapter.initialize_player()];
        let mut nll = 0.0;
        for chunk in ordered.chunks(3) {
            let mut batch = GeneratorGradientBatch::new(&expected.generator);
            for &(index, id, position, row) in chunk {
                let state = &mut states[if id == 99 { 1 } else { 0 }];
                if index.is_multiple_of(2) {
                    *state = adapter.initialize_player();
                    assert_eq!(state.baseline().profile(), initial.blueprint.centre());
                    assert_eq!(
                        state.baseline().uncertainty_std(),
                        initial.blueprint.prior_std()
                    );
                }
                assert_eq!(state.baseline().observed_hands(), (index % 2) as u64);
                let hand = data.hands[index].materialize(position);
                let observation = decode_decision(&hand, row).unwrap();
                let legal = lookup(&mut provider, id, &hand, row).unwrap();
                nll += batch
                    .accumulate_snapshot_encoded(state.baseline().profile(), &observation, &legal)
                    .unwrap()
                    .total;
                adapter
                    .adapt_hand(
                        state,
                        &expected.generator,
                        index as u64,
                        &[(observation, legal)],
                    )
                    .unwrap();
            }
            expected
                .generator_adam
                .apply_batch(&mut expected.generator, batch)
                .unwrap();
        }
        let report = actual
            .train_personalization_epoch(&data, &subjects, &partitions, episode, &mut provider)
            .unwrap();
        assert_eq!(report.decisions, 12);
        assert_eq!(report.optimizer_steps, 4);
        assert_eq!(report.mean_objective, nll / 12.0);
        assert_eq!(
            actual.generator.parameters(),
            expected.generator.parameters()
        );
        assert_eq!(
            actual.generator_adam.checkpoint_value(),
            expected.generator_adam.checkpoint_value()
        );
        assert_eq!(actual.blueprint, initial.blueprint);
        assert_eq!(actual.analyzer.parameters(), initial.analyzer.parameters());
        assert_eq!(actual.completed_epochs(), (1, 1, 0));
        assert_ne!(
            states[0].baseline().profile(),
            states[1].baseline().profile()
        );
    }

    #[test]
    fn personalization_adapts_once_after_complete_hand_across_batches() {
        let mut data = dataset();
        for hand in &mut data.hands {
            hand.categorical_without_subject
                .push(hand.categorical_without_subject[0]);
            hand.sequence_indexes.push(1);
            let mut continuous = hand.continuous[0];
            continuous[crate::behavioural::ContinuousFeature::DecisionTimeMs as usize] = 6000.0;
            hand.continuous.push(continuous);
            hand.continuous_present.push(hand.continuous_present[0]);
            hand.decision_time_ms.push(6000);
        }
        data.event_count += data.hands.len();
        data.summary.events_written += data.hands.len() as u64;
        let partitions = DatasetPartitions::canonical_for_test(&data);
        let episode = TrainingEpisodeConfig::new(4, 3).unwrap();
        let mut actual = trainer();
        actual.optimization = HierarchicalOptimizationConfig::new(5).unwrap();
        let mut provider = |_: u64,
                            _: &crate::behavioural::HandId,
                            _: u32|
         -> Result<_, &'static str> { Ok(decision(600).1) };
        actual
            .train_blueprint_epoch(&data, &[42], &partitions, episode, &mut provider)
            .unwrap();
        let mut expected = actual.clone();
        let adapter =
            PlayerBaselineAdapter::new(expected.blueprint.clone(), expected.baseline_config)
                .unwrap();
        let mut state = adapter.initialize_player();
        let mut batch = GeneratorGradientBatch::new(&expected.generator);
        let mut total = 0.0;
        for index in 0..6 {
            if index == 4 {
                state = adapter.initialize_player();
            }
            let hand = data.hands[index].materialize(Position::Button);
            let observations =
                [0, 1].map(|row| (decode_decision(&hand, row).unwrap(), decision(600).1));
            let pre_hand = state.baseline().profile().clone();
            for (row, (observation, legal)) in observations.iter().enumerate() {
                total += batch
                    .accumulate_snapshot_encoded(&pre_hand, observation, legal)
                    .unwrap()
                    .total;
                if row == 1 {
                    adapter
                        .adapt_hand(&mut state, &expected.generator, index as u64, &observations)
                        .unwrap();
                }
                if batch.len() == 5 {
                    expected
                        .generator_adam
                        .apply_batch(&mut expected.generator, batch)
                        .unwrap();
                    batch = GeneratorGradientBatch::new(&expected.generator);
                }
            }
        }
        assert_eq!(state.baseline().observed_hands(), 2);
        assert_eq!(state.observed_decisions(), 4);
        assert_eq!(batch.len(), 2);
        expected
            .generator_adam
            .apply_batch(&mut expected.generator, batch)
            .unwrap();
        let report = actual
            .train_personalization_epoch(&data, &[42], &partitions, episode, &mut provider)
            .unwrap();
        assert_eq!(report.decisions, 12);
        assert_eq!(report.optimizer_steps, 3);
        assert_eq!(report.mean_objective, total / 12.0);
        assert_eq!(
            actual.generator.parameters(),
            expected.generator.parameters()
        );
        assert_eq!(
            actual.generator_adam.checkpoint_value(),
            expected.generator_adam.checkpoint_value()
        );
        // A second pass starts from a fresh Z0; no duplicate-hand error.
        assert_eq!(
            actual
                .train_personalization_epoch(&data, &[42], &partitions, episode, &mut provider)
                .unwrap()
                .decisions,
            12
        );
        assert_eq!(actual.completed_epochs(), (1, 2, 0));
    }

    #[test]
    fn locked_analyzer_preserves_blueprint_and_resumes_without_personalization() {
        let dataset = dataset();
        let partitions = DatasetPartitions::canonical_for_test(&dataset);
        let chronology = VerifiedHandChronology::verify(
            &json!({
                "format": "lechiffre.hand-chronology.v2",
                "sources": [{
                    "format": "pokernow-csv", "session_id": "fixture",
                    "source_fingerprint": "00000000000000000000000000000000",
                    "retained_hands": 9,
                }],
                "dataset_fingerprint": dataset.dataset_fingerprint(),
                "manifest_fingerprint": partitions.manifest_fingerprint(),
                "hands": (0..9).map(|i| json!({
                    "hand_id": format!("h{i}"), "hand_index": i,
                    "start_unix_ms": i * 100, "end_unix_ms": i * 100 + 10,
                })).collect::<Vec<_>>(),
            }),
            &dataset,
            &partitions,
        )
        .unwrap();
        let episode = TrainingEpisodeConfig::new(2, 1).unwrap();
        let mut source = trainer();
        let mut train_legal = |_, hand: &crate::behavioural::HandId, _| {
            assert!(matches!(
                hand.as_str(),
                "h0" | "h1" | "h2" | "h3" | "h4" | "h5"
            ));
            Ok::<_, &'static str>(decision(600).1)
        };
        let mut validation_legal = |_, hand: &crate::behavioural::HandId, _| {
            assert_eq!(hand.as_str(), "h6");
            Ok::<_, &'static str>(decision(600).1)
        };
        source
            .train_blueprint_epoch(&dataset, &[42], &partitions, episode, &mut train_legal)
            .unwrap();
        let reference = source
            .evaluate_blueprint(&dataset, &partitions, &mut validation_legal)
            .unwrap();
        let original_id = source.model_id().unwrap();
        let original_g = source.generator.checkpoint_value();
        let original_gopt = source.generator_adam.checkpoint_value();
        let original_a = source.analyzer.checkpoint_value();
        let original_z0 = source.blueprint.clone();
        let mut continuous = source.clone();
        continuous
            .train_locked_analyzer(&dataset, &partitions, &chronology, 2, &mut train_legal)
            .unwrap();
        let mut resumed = source.clone();
        let reports = resumed
            .train_locked_analyzer(&dataset, &partitions, &chronology, 1, &mut train_legal)
            .unwrap();
        assert_eq!(reports[0].decisions, 6);
        assert_eq!(reports[0].optimizer_steps, 2);
        assert_eq!(resumed.completed_epochs(), (1, 0, 1));
        assert_eq!(resumed.generator.checkpoint_value(), original_g);
        assert_eq!(resumed.generator_adam.checkpoint_value(), original_gopt);
        assert_eq!(resumed.blueprint, original_z0);
        assert_ne!(resumed.analyzer.checkpoint_value(), original_a);
        assert_ne!(resumed.model_id().unwrap(), original_id);
        let report = resumed
            .evaluate(
                &dataset,
                &[42],
                &partitions,
                EvaluationPartition::Validation,
                &mut validation_legal,
            )
            .unwrap();
        assert_eq!(report.history_hands, 0);
        assert_eq!(report.z0_action_accuracy, reference.action_accuracy);
        assert_eq!(report.z1_action_accuracy, reference.action_accuracy);
        assert_eq!(report.z0_predictive_nll, reference.predictive_nll);
        assert_eq!(report.z1_predictive_nll, reference.predictive_nll);
        assert_eq!(report.z0_components, reference.components);
        assert_eq!(report.z1_components, reference.components);
        assert!(report.z2_prior_marginal_nll.is_finite());
        assert!(
            resumed
                .evaluate_with_history(
                    &dataset,
                    &[42],
                    &partitions,
                    EvaluationPartition::Validation,
                    1,
                    &mut validation_legal,
                )
                .is_err()
        );
        assert!(
            resumed
                .train_momentary_epoch(&dataset, &[42], &partitions, episode, 0, &mut train_legal)
                .is_err()
        );
        let path =
            std::env::temp_dir().join(format!("lechiffre-locked-v13-{}.json", std::process::id()));
        resumed.save_checkpoint(&path).unwrap();
        let value: Value = serde_json::from_reader(File::open(&path).unwrap()).unwrap();
        assert_eq!(value["format"], json!(LOCKED_V13_CHECKPOINT));
        assert_eq!(
            value["locked_analyzer"]["source_model_id"],
            json!(original_id)
        );
        let mut restored = HierarchicalTrainer::load_checkpoint(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(restored.is_locked_analyzer());
        assert_eq!(
            restored.frozen_state_id().unwrap(),
            resumed.frozen_state_id().unwrap()
        );
        assert_eq!(restored.model_id().unwrap(), resumed.model_id().unwrap());
        assert_eq!(
            restored.locked_player_baseline().unwrap().observed_hands(),
            0
        );
        restored
            .train_locked_analyzer(&dataset, &partitions, &chronology, 1, &mut train_legal)
            .unwrap();
        assert_eq!(restored.completed_epochs(), (1, 0, 2));
        assert_eq!(restored.model_id().unwrap(), continuous.model_id().unwrap());
        assert_eq!(
            restored.analyzer_adam.checkpoint_value(),
            continuous.analyzer_adam.checkpoint_value()
        );
        assert_eq!(restored.noise.state, continuous.noise.state);
        assert_eq!(restored.generator.checkpoint_value(), original_g);
        assert_eq!(restored.generator_adam.checkpoint_value(), original_gopt);
        assert_eq!(restored.blueprint, original_z0);
        let mut invalid = value.clone();
        invalid["locked_analyzer"]["optimizer_steps"] = json!(9999);
        std::fs::write(&path, serde_json::to_vec(&invalid).unwrap()).unwrap();
        assert!(HierarchicalTrainer::load_checkpoint(&path).is_err());
        let mut invalid = value;
        invalid["locked_analyzer"]["frozen_state_id"] = json!("0".repeat(32));
        std::fs::write(&path, serde_json::to_vec(&invalid).unwrap()).unwrap();
        assert!(HierarchicalTrainer::load_checkpoint(&path).is_err());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn momentary_generator_uses_only_z2_gradients() {
        let mut actual = trainer();
        let adapter =
            PlayerBaselineAdapter::new(actual.blueprint.clone(), actual.baseline_config).unwrap();
        let state = adapter.initialize_player();
        let baseline = state.baseline();
        let decisions = [decision(600), decision(10000)];
        let mut expected = actual.clone();
        let mut noise = expected.noise;
        let mut batch = GeneratorGradientBatch::new(&expected.generator);
        for (observation, legal) in &decisions {
            let posterior = expected
                .analyzer
                .infer_encoded(observation, baseline)
                .unwrap();
            let prior_noise = noise.sample(expected.generator.latent_config().dimension());
            let post_noise = noise.sample(expected.generator.latent_config().dimension());
            let prior = posterior.prior().sample(&prior_noise).unwrap();
            let post = posterior.posterior().sample(&post_noise).unwrap();
            for profile in [&prior, &post] {
                batch
                    .accumulate_encoded(&expected.generator, profile, observation, legal)
                    .unwrap();
            }
        }
        expected
            .generator_adam
            .apply_batch(&mut expected.generator, batch)
            .unwrap();
        actual
            .train_momentary_decisions(baseline, &decisions)
            .unwrap();
        assert_eq!(
            actual.generator.checkpoint_value(),
            expected.generator.checkpoint_value()
        );
        assert_eq!(
            actual.generator_adam.checkpoint_value(),
            expected.generator_adam.checkpoint_value()
        );
    }

    #[test]
    fn momentary_training_updates_shared_a_and_g_without_mutating_z0_or_z1() {
        let mut trainer = trainer();
        let baseline = PlayerBaselineAdapter::new(
            trainer.blueprint().clone(),
            BaselineAdaptationConfig::new(0.2, 0.1).unwrap(),
        )
        .unwrap()
        .initialize_player();
        let original_baseline = baseline.baseline().clone();
        let original_blueprint = trainer.blueprint().clone();
        let original_a = trainer.analyzer.parameters().clone();
        let original_g = trainer.generator.parameters().clone();
        let (loss, kl) = trainer
            .train_momentary_decisions(baseline.baseline(), &[decision(500), decision(10000)])
            .unwrap();
        assert!(loss.is_finite() && kl.is_finite() && kl >= 0.0);
        assert_ne!(&original_a, trainer.analyzer.parameters());
        assert_ne!(&original_g, trainer.generator.parameters());
        assert_eq!(&original_blueprint, trainer.blueprint());
        assert_eq!(&original_baseline, baseline.baseline());
    }

    #[test]
    fn invalid_second_decision_is_atomic_for_both_models() {
        let mut trainer = trainer();
        let before_g = trainer.generator.parameters().clone();
        let before_a = trainer.analyzer.parameters().clone();
        let baseline = PlayerBaselineAdapter::new(
            trainer.blueprint().clone(),
            BaselineAdaptationConfig::new(0.2, 0.1).unwrap(),
        )
        .unwrap()
        .initialize_player();
        let (observation, mut bad_legal) = decision(500);
        bad_legal.check = false;
        let error = trainer
            .train_momentary_decisions(
                baseline.baseline(),
                &[decision(500), (observation, bad_legal)],
            )
            .unwrap_err();
        assert!(matches!(error, HierarchicalTrainingError::Generator(_)));
        assert_eq!(&before_g, trainer.generator.parameters());
        assert_eq!(&before_a, trainer.analyzer.parameters());
    }

    #[test]
    fn hierarchical_checkpoint_roundtrips_all_state_and_rejects_legacy() {
        let source = dataset();
        let partitions = DatasetPartitions::canonical_for_test(&source);
        let episode = TrainingEpisodeConfig::new(3, 3).unwrap();
        let mut trainer = trainer();
        let mut provider = |_: u64,
                            _: &crate::behavioural::HandId,
                            _: u32|
         -> Result<_, &'static str> { Ok(decision(600).1) };
        trainer
            .train_blueprint_epoch(&source, &[42], &partitions, episode, &mut provider)
            .unwrap();
        trainer
            .train_personalization_epoch(&source, &[42], &partitions, episode, &mut provider)
            .unwrap();
        trainer
            .train_momentary_epoch(&source, &[42], &partitions, episode, 2, &mut provider)
            .unwrap();
        let path = std::env::temp_dir().join(format!(
            "lechiffre-hierarchical-{}-{}.json",
            std::process::id(),
            trainer.model_id().unwrap()
        ));
        let _ = std::fs::remove_file(&path);
        trainer.save_checkpoint(&path).unwrap();
        assert!(matches!(
            trainer.save_checkpoint(&path),
            Err(HierarchicalTrainingError::CheckpointAlreadyExists(_))
        ));
        let mut restored = HierarchicalTrainer::load_checkpoint(&path).unwrap();
        assert_eq!(trainer.model_id().unwrap(), restored.model_id().unwrap());
        assert_eq!(trainer.completed_epochs(), restored.completed_epochs());
        assert_eq!(trainer.training_subjects(), restored.training_subjects());
        restored
            .train_momentary_epoch(&source, &[42], &partitions, episode, 2, &mut provider)
            .unwrap();
        assert_eq!(restored.completed_epochs(), (1, 1, 2));
        let mut obsolete: Value = serde_json::from_reader(File::open(&path).unwrap()).unwrap();
        let invalid_path = path.with_extension("obsolete.json");
        for obsolete_version in [
            "lechiffre.hierarchical.checkpoint.v1",
            "lechiffre.hierarchical.checkpoint.v2",
            "lechiffre.hierarchical.checkpoint.v3",
            "lechiffre.hierarchical.checkpoint.v4",
            "lechiffre.hierarchical.checkpoint.v5",
            "lechiffre.hierarchical.checkpoint.v6",
            "lechiffre.hierarchical.checkpoint.v7",
            "lechiffre.hierarchical.checkpoint.v8",
            "lechiffre.hierarchical.checkpoint.v9",
            "lechiffre.hierarchical.checkpoint.v10",
            "lechiffre.hierarchical.checkpoint.v10-shared-bb",
            "lechiffre.hierarchical.checkpoint.v11-crps-pot",
            "lechiffre.hierarchical.checkpoint.v11-cubic-bb-crps-pot",
            "lechiffre.hierarchical.checkpoint.v12-cubic-bb-crps-pot-gn",
            "lechiffre.hierarchical.checkpoint.v12.1-cubic-bb-crps-pot-sgn",
        ] {
            obsolete["format"] = json!(obsolete_version);
            std::fs::write(&invalid_path, serde_json::to_vec(&obsolete).unwrap()).unwrap();
            assert!(matches!(
                HierarchicalTrainer::load_checkpoint(&invalid_path),
                Err(HierarchicalTrainingError::InvalidCheckpoint(_))
            ));
        }
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(&invalid_path).unwrap();
    }

    #[test]
    fn sizing_exports_use_disjoint_partitions_and_preserve_model() {
        let mut data = dataset();
        // Fixture has six Train hands, one Validation hand and two Test hands.
        // Make the Validation hand an observed Bet; leave the identity unchanged.
        let categorical = data.hands[5].categorical_without_subject[0];
        let continuous = data.hands[5].continuous[0];
        data.hands[6].categorical_without_subject[0] = categorical;
        data.hands[6].continuous[0] = continuous;
        let partitions = DatasetPartitions::canonical_for_test(&data);
        let episode = TrainingEpisodeConfig::new(3, 3).unwrap();
        let mut trainer = trainer();
        let mut provider = |_: u64,
                            _: &crate::behavioural::HandId,
                            _: u32|
         -> Result<_, &'static str> { Ok(decision(600).1) };
        trainer
            .train_blueprint_epoch(&data, &[42], &partitions, episode, &mut provider)
            .unwrap();
        let model_id = trainer.model_id().unwrap();
        let mut train = Vec::new();
        assert_eq!(
            trainer
                .write_sizing_reference_train(&data, &partitions, &mut provider, &mut train)
                .unwrap(),
            (6, 3)
        );
        let train_rows = std::str::from_utf8(&train)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(train_rows.len(), 5);
        assert_eq!(train_rows[0]["partition"], "train");
        assert_eq!(train_rows[0]["model_id"], model_id.as_str());
        assert_eq!(train_rows[4]["wagers"], 3);
        for row in &train_rows[1..4] {
            assert!(partitions.contains_train(row["hand_index"].as_u64().unwrap()));
            assert_eq!(row["subject"], 42);
        }
        let mut validation = Vec::new();
        assert!(
            trainer
                .write_sizing_validation(&data, &partitions, 0, &mut provider, &mut validation)
                .is_err()
        );
        assert!(validation.is_empty());
        assert_eq!(
            trainer
                .write_sizing_validation(&data, &partitions, 2, &mut provider, &mut validation)
                .unwrap(),
            (1, 1)
        );
        let rows = std::str::from_utf8(&validation)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(rows.len(), 2);
        for (row, history) in rows.iter().zip([0, 2]) {
            assert_eq!(row["phase"], "B");
            assert_eq!(row["history"], history);
            assert_eq!(row["hand_index"], 6);
            assert_eq!(row["model_id"], model_id.as_str());
        }
        assert_eq!(trainer.model_id().unwrap(), model_id);
        assert_eq!(trainer.completed_epochs(), (1, 0, 0));
        trainer
            .train_personalization_epoch(&data, &[42], &partitions, episode, &mut provider)
            .unwrap();
        let mut personalized = Vec::new();
        assert_eq!(
            trainer
                .write_sizing_validation(&data, &partitions, 2, &mut provider, &mut personalized)
                .unwrap(),
            (1, 1)
        );
        for line in std::str::from_utf8(&personalized).unwrap().lines() {
            let row: Value = serde_json::from_str(line).unwrap();
            assert_eq!(row["phase"], "P");
        }
    }

    #[test]
    fn checkpoint_resume_rejects_replaced_dataset() {
        let source = dataset();
        let partitions = DatasetPartitions::canonical_for_test(&source);
        let episode = TrainingEpisodeConfig::new(3, 3).unwrap();
        let mut trainer = trainer();
        let mut provider = |_: u64,
                            _: &crate::behavioural::HandId,
                            _: u32|
         -> Result<_, &'static str> { Ok(decision(600).1) };
        trainer
            .train_blueprint_epoch(&source, &[42], &partitions, episode, &mut provider)
            .unwrap();
        let mut changed = dataset();
        changed.hands[0].continuous[0][0] += 1.0;
        assert!(matches!(
            trainer.train_blueprint_epoch(&changed, &[42], &partitions, episode, &mut provider),
            Err(HierarchicalTrainingError::DatasetChanged)
        ));
        assert_eq!(trainer.completed_epochs(), (1, 0, 0));
        let mut changed_legality = dataset();
        changed_legality
            .exact_legality
            .as_mut()
            .unwrap()
            .fingerprint = "00000000000000000000000000000002".into();
        assert!(matches!(
            trainer.train_blueprint_epoch(
                &changed_legality,
                &[42],
                &partitions,
                episode,
                &mut provider
            ),
            Err(HierarchicalTrainingError::TrainingPartitionChanged)
        ));
        let changed_episode = TrainingEpisodeConfig::new(2, 3).unwrap();
        assert!(matches!(
            trainer.train_blueprint_epoch(
                &source,
                &[42],
                &partitions,
                changed_episode,
                &mut provider
            ),
            Err(HierarchicalTrainingError::TrainingPartitionChanged)
        ));
    }
}
