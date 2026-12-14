//! Conservative action training and exact experiment-state persistence.
use super::*;
mod joint;
mod moments;
mod validation;
use joint::JointRequest;

#[derive(Clone, Copy)]
enum ConservativeRun<'a> {
    Action,
    Capacity,
    Joint(JointRequest<'a>),
}
use crate::behavioural::GeneratorDraws;
use crate::behavioural::{ActionKind, BehaviourPosterior};

const ACTIONS: [ActionKind; ACTION_COUNT] = [
    ActionKind::Fold,
    ActionKind::Check,
    ActionKind::Call,
    ActionKind::Bet,
    ActionKind::Raise,
];
fn checkpoint_fingerprint(data: &[u8]) -> String {
    let mut hash = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d_u128;
    const PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;
    for &byte in data {
        hash = (hash ^ u128::from(byte)).wrapping_mul(PRIME);
    }
    format!("{hash:032x}")
}

fn draws(noise: &mut NoiseStream) -> GeneratorDraws {
    GeneratorDraws {
        action: noise.uniform(),
        sizing: noise.uniform(),
        all_in: noise.uniform(),
        timing_1: noise.uniform(),
        timing_2: noise.uniform(),
    }
}

const INIT_SEED: u64 = 0x7d31_9c82_b55e_4211;
const TRAIN_SEED: u64 = 0x9ca5_16d4_02b7_35f1;

#[derive(Clone, Copy, Default)]
struct GainAdam {
    theta: f64,
    m: f64,
    v: f64,
    steps: u64,
}

impl GainAdam {
    fn update(&mut self, gradient: f64, rate: f64) -> Result<(), HierarchicalTrainingError> {
        let steps = self
            .steps
            .checked_add(1)
            .ok_or(HierarchicalTrainingError::CountOverflow)?;
        let m = 0.9 * self.m + 0.1 * gradient;
        let v = 0.999 * self.v + 0.001 * gradient * gradient;
        let theta = self.theta
            - rate * (m / (1.0 - 0.9_f64.powf(steps as f64)))
                / ((v / (1.0 - 0.999_f64.powf(steps as f64))).sqrt() + 1e-8);
        if ![m, v, theta, theta.exp()].iter().all(|x| x.is_finite()) || theta.exp() <= 0.0 {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        *self = Self { theta, m, v, steps };
        Ok(())
    }
}

fn latent_nll(distribution: &BehaviourPosterior, truth: &BehaviourProfile) -> f64 {
    truth
        .as_slice()
        .iter()
        .zip(distribution.mean())
        .zip(distribution.std())
        .map(|((&z, &mu), &std)| {
            std.ln()
                + 0.5 * (((f64::from(z) - mu) / std).powi(2) + (2.0 * std::f64::consts::PI).ln())
        })
        .sum::<f64>()
        / truth.dimension() as f64
}

fn offsets(eps: &[f64], sigma: f64) -> Vec<f64> {
    eps.iter().map(|x| sigma * x).collect()
}

fn cross_entropy(
    p: &[f64; ACTION_COUNT],
    q: &[f64; ACTION_COUNT],
) -> Result<f64, HierarchicalTrainingError> {
    let mut result = 0.0;
    for (&p, &q) in p.iter().zip(q) {
        if p > 0.0 {
            if !q.is_finite() || q <= 0.0 {
                return Err(HierarchicalTrainingError::NonFiniteUpdate);
            }
            result -= p * q.ln();
        }
    }
    Ok(result)
}

impl HierarchicalTrainer {
    fn frozen_state_id(&self) -> Result<String, HierarchicalTrainingError> {
        let data = serde_json::to_vec(&json!({
            "z0": self.blueprint.centre().as_slice(),
            "prior_std": self.blueprint.prior_std(),
            "generator": self.generator.checkpoint_value(),
            "generator_adam": self.generator_adam.checkpoint_value(),
        }))?;
        Ok(checkpoint_fingerprint(&data))
    }

    /// Train or resume the conservative experiment; zero additional epochs
    /// with a supplied experiment performs read-only Validation.
    #[allow(clippy::too_many_arguments)]
    pub fn train_z0_conservative_action_mirror<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        chronology: &VerifiedHandChronology,
        sigma: f64,
        previous: Option<&Value>,
        epochs: usize,
        gain_rate: f64,
        samples: usize,
        stride: usize,
        provider: &mut P,
    ) -> Result<Value, HierarchicalTrainingError> {
        self.run_conservative_action_mirror(
            dataset,
            partitions,
            chronology,
            sigma,
            previous,
            epochs,
            gain_rate,
            samples,
            stride,
            ConservativeRun::Action,
            provider,
        )
    }

    /// Read-only joint capacity of the action-preserving conditional contrast.
    #[allow(clippy::too_many_arguments)]
    pub fn diagnose_z0_conservative_joint_capacity<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        chronology: &VerifiedHandChronology,
        sigma: f64,
        previous: &Value,
        gain_rate: f64,
        samples: usize,
        stride: usize,
        provider: &mut P,
    ) -> Result<Value, HierarchicalTrainingError> {
        self.run_conservative_action_mirror(
            dataset,
            partitions,
            chronology,
            sigma,
            Some(previous),
            0,
            gain_rate,
            samples,
            stride,
            ConservativeRun::Capacity,
            provider,
        )
    }

    /// The action checkpoint is an immutable parent. Joint continuation has
    /// its own explicit gain, optimizer and history, bound to that parent.
    #[allow(clippy::too_many_arguments)]
    pub fn train_z0_conservative_joint_mirror<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        chronology: &VerifiedHandChronology,
        action_parent: &Value,
        previous: Option<&Value>,
        initial_joint_gain: f64,
        joint_rate: f64,
        epochs: usize,
        samples: usize,
        stride: usize,
        freeze_gain: bool,
        provider: &mut P,
    ) -> Result<Value, HierarchicalTrainingError> {
        let sigma = number(&action_parent["sigma"])
            .map_err(HierarchicalTrainingError::InvalidCheckpoint)?;
        let rate = number(&action_parent["state"]["gain_learning_rate"])
            .map_err(HierarchicalTrainingError::InvalidCheckpoint)?;
        self.run_conservative_action_mirror(
            dataset,
            partitions,
            chronology,
            sigma,
            Some(action_parent),
            0,
            rate,
            samples,
            stride,
            ConservativeRun::Joint(JointRequest {
                previous,
                initial_gain: initial_joint_gain,
                rate: joint_rate,
                epochs,
                freeze_gain,
                moment_particles: None,
                sobol_reference_particles: None,
            }),
            provider,
        )
    }

    /// Fixed joint law, conditional latent NLL integrated over Bayes moments.
    #[allow(clippy::too_many_arguments)]
    pub fn train_z0_conservative_joint_moments<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        chronology: &VerifiedHandChronology,
        action_parent: &Value,
        previous: &Value,
        initial_joint_gain: f64,
        joint_rate: f64,
        epochs: usize,
        moment_particles: usize,
        samples: usize,
        stride: usize,
        provider: &mut P,
    ) -> Result<Value, HierarchicalTrainingError> {
        let sigma = number(&action_parent["sigma"])
            .map_err(HierarchicalTrainingError::InvalidCheckpoint)?;
        let rate = number(&action_parent["state"]["gain_learning_rate"])
            .map_err(HierarchicalTrainingError::InvalidCheckpoint)?;
        self.run_conservative_action_mirror(
            dataset,
            partitions,
            chronology,
            sigma,
            Some(action_parent),
            0,
            rate,
            samples,
            stride,
            ConservativeRun::Joint(JointRequest {
                previous: Some(previous),
                initial_gain: initial_joint_gain,
                rate: joint_rate,
                epochs,
                freeze_gain: true,
                moment_particles: Some(moment_particles),
                sobol_reference_particles: None,
            }),
            provider,
        )
    }

    /// Train-only comparison of Gaussian and digitally shifted Sobol cubatures.
    #[allow(clippy::too_many_arguments)]
    pub fn diagnose_z0_conservative_joint_sobol<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        chronology: &VerifiedHandChronology,
        action_parent: &Value,
        previous: &Value,
        initial_joint_gain: f64,
        joint_rate: f64,
        reference_particles: usize,
        stride: usize,
        provider: &mut P,
    ) -> Result<Value, HierarchicalTrainingError> {
        let sigma = number(&action_parent["sigma"])
            .map_err(HierarchicalTrainingError::InvalidCheckpoint)?;
        let rate = number(&action_parent["state"]["gain_learning_rate"])
            .map_err(HierarchicalTrainingError::InvalidCheckpoint)?;
        self.run_conservative_action_mirror(
            dataset,
            partitions,
            chronology,
            sigma,
            Some(action_parent),
            0,
            rate,
            256,
            stride,
            ConservativeRun::Joint(JointRequest {
                previous: Some(previous),
                initial_gain: initial_joint_gain,
                rate: joint_rate,
                epochs: 0,
                freeze_gain: false,
                moment_particles: None,
                sobol_reference_particles: Some(reference_particles),
            }),
            provider,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_conservative_action_mirror<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        chronology: &VerifiedHandChronology,
        sigma: f64,
        previous: Option<&Value>,
        epochs: usize,
        gain_rate: f64,
        samples: usize,
        stride: usize,
        mode: ConservativeRun<'_>,
        provider: &mut P,
    ) -> Result<Value, HierarchicalTrainingError> {
        self.check_evaluation_dataset(dataset, partitions)?;
        chronology.check(dataset, partitions)?;
        if !NeuralBehaviourAnalyzer::supports_constant_std(sigma)
            || (previous.is_none() && epochs == 0)
            || !gain_rate.is_finite()
            || gain_rate <= 0.0
            || samples < 128
            || !samples.is_multiple_of(4)
            || stride == 0
        {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        let campaign = self
            .adaptive_campaign
            .as_ref()
            .ok_or(HierarchicalTrainingError::InvalidPhaseOrHistory)?;
        if !campaign.config.gain_protected
            || self.momentary_epochs != 0
            || self.analyzer_adam.steps() != 0
            || !campaign.matches_epochs((
                self.blueprint_epochs,
                self.personalization_epochs,
                self.momentary_epochs,
            ))
            || !campaign
                .matches_optimizer_steps(self.generator_adam.steps(), self.analyzer_adam.steps())
        {
            return Err(HierarchicalTrainingError::InvalidPhaseOrHistory);
        }
        if campaign.chronology != chronology.fingerprint {
            return Err(HierarchicalTrainingError::TrainingPartitionChanged);
        }
        let source_id = self.model_id()?;
        let frozen_id = self.frozen_state_id()?;
        let contract = checkpoint_fingerprint(&serde_json::to_vec(&json!({
            "source_model_id": source_id, "sigma": sigma,
            "law": "conservative_odd_action_coupling_v1",
        }))?);
        let baseline = PlayerBaseline::from_blueprint(&self.blueprint);
        let z0 = baseline.profile();
        let dim = z0.dimension();
        let prior = BehaviourPosterior::from_moments(
            z0.as_slice().iter().map(|&z| f64::from(z)).collect(),
            vec![sigma; dim],
        )?;
        let rate = number(&self.analyzer_adam.checkpoint_value()["learning_rate"])
            .map_err(HierarchicalTrainingError::InvalidCheckpoint)?;
        let metadata = json!({
            "format": "lechiffre.behavioural.conservative-action-mirror-experiment.v1",
            "source_model_id": source_id, "frozen_state_id": frozen_id,
            "dataset_fingerprint": dataset.dataset_fingerprint(),
            "manifest_fingerprint": partitions.manifest_fingerprint(),
            "legality_fingerprint": dataset.legality_fingerprint()?,
            "chronology_fingerprint": chronology.fingerprint,
            "history_hands": 0, "latent_dimension": dim,
            "sigma": sigma, "prior_contract_id": contract,
            "prior_covariance": "sigma_squared_times_identity",
            "law": "conservative_odd_action_coupling_v1",
            "specialized_components": ["action"],
            "reference_conditional_components": ["sizing", "timing"],
        });
        let (mut analyzer, mut adam, mut gain, mut noise, mut reports) = match previous {
            None => {
                let analyzer = NeuralBehaviourAnalyzer::initialize_fixed_prior(
                    self.generator.latent_config(),
                    self.analyzer.parameters().state.output_width(),
                    INIT_SEED,
                    z0,
                    sigma,
                    contract.clone(),
                )?;
                let adam = AnalyzerAdam::new(&analyzer, rate)?;
                (
                    analyzer,
                    adam,
                    GainAdam::default(),
                    NoiseStream::new(TRAIN_SEED)?,
                    Vec::new(),
                )
            }
            Some(previous) => {
                let invalid =
                    |message: &str| HierarchicalTrainingError::InvalidCheckpoint(message.into());
                let expected = metadata
                    .as_object()
                    .ok_or_else(|| invalid("invalid experiment metadata"))?;
                let actual = previous
                    .as_object()
                    .ok_or_else(|| invalid("invalid experiment object"))?;
                if actual.len() != expected.len() + 3
                    || expected
                        .iter()
                        .any(|(key, value)| actual.get(key) != Some(value))
                    || !actual.contains_key("validation")
                {
                    return Err(invalid("conservative experiment source/contract mismatch"));
                }
                let state = &previous["state"];
                exact_keys(
                    state,
                    &[
                        "analyzer",
                        "analyzer_adam",
                        "gain_log",
                        "gain_adam_m",
                        "gain_adam_v",
                        "gain_adam_steps",
                        "gain_learning_rate",
                        "training_rng_state",
                    ],
                )
                .map_err(HierarchicalTrainingError::InvalidCheckpoint)?;
                let analyzer =
                    NeuralBehaviourAnalyzer::from_fixed_prior_checkpoint(&state["analyzer"])
                        .map_err(HierarchicalTrainingError::InvalidCheckpoint)?;
                let adam = AnalyzerAdam::from_checkpoint(&state["analyzer_adam"], &analyzer)
                    .map_err(HierarchicalTrainingError::InvalidCheckpoint)?;
                let gain = GainAdam {
                    theta: number(&state["gain_log"])
                        .map_err(HierarchicalTrainingError::InvalidCheckpoint)?,
                    m: number(&state["gain_adam_m"])
                        .map_err(HierarchicalTrainingError::InvalidCheckpoint)?,
                    v: number(&state["gain_adam_v"])
                        .map_err(HierarchicalTrainingError::InvalidCheckpoint)?,
                    steps: unsigned(&state["gain_adam_steps"])
                        .map_err(HierarchicalTrainingError::InvalidCheckpoint)?,
                };
                let saved_rate = number(&state["gain_learning_rate"])
                    .map_err(HierarchicalTrainingError::InvalidCheckpoint)?;
                let a_rate = number(&state["analyzer_adam"]["learning_rate"])
                    .map_err(HierarchicalTrainingError::InvalidCheckpoint)?;
                if gain.v < 0.0
                    || !gain.theta.exp().is_finite()
                    || gain.theta.exp() <= 0.0
                    || gain.steps == 0
                    || gain.steps != adam.steps()
                    || saved_rate != gain_rate
                    || a_rate != rate
                    || analyzer.fixed_prior() != Some((sigma, contract.as_str()))
                    || analyzer.latent_config().dimension() != dim
                    || analyzer.parameters().state.output_width()
                        != self.analyzer.parameters().state.output_width()
                {
                    return Err(invalid(
                        "invalid conservative optimizer or Analyzer contract",
                    ));
                }
                let noise = NoiseStream::new(
                    unsigned(&state["training_rng_state"])
                        .map_err(HierarchicalTrainingError::InvalidCheckpoint)?,
                )?;
                let reports = previous["train_epochs"]
                    .as_array()
                    .filter(|v| !v.is_empty())
                    .ok_or_else(|| invalid("missing epoch history"))?
                    .clone();
                (analyzer, adam, gain, noise, reports)
            }
        };
        let reserve = data::reserved_hands(dataset, &campaign.config)?;
        let excluded = data::training_exclusions(dataset, chronology, &campaign.config, &reserve);
        let train = TrainSet::prepare(dataset, partitions, chronology, &excluded, provider)?;
        let population = train.population();
        if population.is_empty() {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        let steps_per_epoch = u64::try_from(
            population
                .len()
                .div_ceil(self.optimization.blueprint_batch_decisions),
        )
        .map_err(|_| HierarchicalTrainingError::CountOverflow)?;
        let invalid = || {
            HierarchicalTrainingError::InvalidCheckpoint(
                "inconsistent conservative epoch history".into(),
            )
        };
        for (index, report) in reports.iter().enumerate() {
            let epoch =
                u64::try_from(index + 1).map_err(|_| HierarchicalTrainingError::CountOverflow)?;
            let expected_steps = steps_per_epoch
                .checked_mul(epoch)
                .ok_or(HierarchicalTrainingError::CountOverflow)?;
            if report["epoch"].as_u64() != Some(epoch)
                || report["train_decisions"].as_u64() != Some(train.count as u64)
                || report["optimizer_steps_cumulative"].as_u64() != Some(expected_steps)
                || [
                    "gain",
                    "latent_nll_per_dimension",
                    "prior_latent_nll_per_dimension",
                    "latent_nll_gain_per_dimension",
                    "train_action_information_nats",
                ]
                .iter()
                .any(|key| report[*key].as_f64().is_none_or(|v| !v.is_finite()))
            {
                return Err(invalid());
            }
        }
        let completed = reports.len();
        let expected_steps = steps_per_epoch
            .checked_mul(
                u64::try_from(completed).map_err(|_| HierarchicalTrainingError::CountOverflow)?,
            )
            .ok_or(HierarchicalTrainingError::CountOverflow)?;
        if expected_steps != gain.steps {
            return Err(invalid());
        }
        if let Some(last) = reports.last() {
            let reported_gain = last["gain"].as_f64().ok_or_else(invalid)?;
            if (reported_gain - gain.theta.exp()).abs() > 1e-12 * gain.theta.exp() {
                return Err(invalid());
            }
        }
        if let ConservativeRun::Joint(request) = mode {
            let parent = previous.ok_or(HierarchicalTrainingError::InvalidConfiguration)?;
            return self.run_joint_mirror(
                dataset, partitions, &baseline, &prior, &train, metadata, parent, analyzer, adam,
                gain, noise, request, samples, stride, provider,
            );
        }
        let end_epoch = completed
            .checked_add(epochs)
            .ok_or(HierarchicalTrainingError::CountOverflow)?;
        for epoch in completed..end_epoch {
            let epoch = epoch + 1;
            let mut nll = 0.0;
            let mut prior_nll = 0.0;
            let mut train_information = 0.0;
            for batch_rows in population.chunks(self.optimization.blueprint_batch_decisions) {
                let mut batch = AnalyzerGradientBatch::new(&analyzer);
                let mut gradient = 0.0;
                for (observation, legal) in batch_rows.iter().copied() {
                    let eps = noise.sample(dim);
                    let truth = prior.sample(&eps)?;
                    let offset = offsets(&eps, sigma);
                    let (p, derivative) = self.generator.conservative_action_kernel(
                        z0,
                        &offset,
                        observation,
                        legal,
                        gain.theta,
                    )?;
                    let reference =
                        self.generator
                            .action_probabilities_encoded(z0, observation, legal)?;
                    train_information += cross_entropy(&p, &reference)? - cross_entropy(&p, &p)?;
                    let base_nll = latent_nll(&prior, &truth);
                    prior_nll += base_nll;
                    // Enumerate legal actions exactly. Other response fields are
                    // sampled from the unchanged conditional reference law.
                    let random = draws(&mut noise);
                    for (i, &kind) in ACTIONS.iter().enumerate() {
                        if p[i] == 0.0 {
                            continue;
                        }
                        let y = self.generator.sample_conditioned_action_encoded(
                            z0,
                            observation,
                            legal,
                            random,
                            kind,
                        )?;
                        let loss = batch.accumulate_weighted_fixed_prior_encoded(
                            &analyzer, &baseline, &y, &truth, p[i],
                        )?;
                        nll += p[i] * loss;
                        // Subtracting a latent-dependent, action-independent
                        // baseline leaves the exact action-summed gradient.
                        gradient += derivative[i] * (loss - base_nll);
                    }
                }
                let contexts = batch_rows.len() as f64;
                let scale = batch.len() as f64 / contexts;
                batch.scale_gradient(scale);
                adam.apply_decision_batch(&mut analyzer, batch)?;
                gain.update(gradient / contexts, gain_rate)?;
            }
            if ![nll, prior_nll, train_information]
                .iter()
                .all(|x| x.is_finite())
                || adam.steps() != gain.steps
            {
                return Err(HierarchicalTrainingError::NonFiniteUpdate);
            }
            let n = train.count as f64;
            reports.push(json!({
                "epoch": epoch, "train_decisions": train.count,
                "optimizer_steps_cumulative": gain.steps,
                "gain": gain.theta.exp(),
                "latent_nll_per_dimension": nll / n,
                "prior_latent_nll_per_dimension": prior_nll / n,
                "latent_nll_gain_per_dimension": (prior_nll - nll) / n,
                "train_action_information_nats": train_information / n,
            }));
        }
        let validation = if matches!(mode, ConservativeRun::Capacity) {
            self.evaluate_conservative_joint_capacity(
                dataset, partitions, &baseline, gain.theta, sigma, samples, stride, provider,
            )?
        } else {
            self.evaluate_conservative_action(
                dataset, partitions, &baseline, &prior, &analyzer, gain.theta, sigma, samples,
                stride, provider,
            )?
        };
        if self.frozen_state_id()? != frozen_id
            || self.model_id()? != source_id
            || analyzer.fixed_prior() != Some((sigma, contract.as_str()))
        {
            return Err(HierarchicalTrainingError::InvalidPhaseOrHistory);
        }
        let mut result = metadata;
        result["train_epochs"] = json!(reports);
        result["validation"] = validation;
        result["state"] = json!({
            "analyzer": analyzer.checkpoint_value(),
            "analyzer_adam": adam.checkpoint_value(),
            "gain_log": gain.theta, "gain_adam_m": gain.m,
            "gain_adam_v": gain.v, "gain_adam_steps": gain.steps,
            "gain_learning_rate": gain_rate, "training_rng_state": noise.state,
        });
        Ok(result)
    }
}
