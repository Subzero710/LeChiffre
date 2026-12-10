//! One initial campaign with a fixed G/A/Z0 snapshot throughout each episode.
use super::*;
use crate::behavioural::{
    BehaviourProfile, JointDistance, JointPrediction, JointProbe, ObjectiveGradient, ScalarStep, l2,
};
use data::{Decision, Episode, Hand, TrainSet};
use std::collections::BTreeSet;
use std::time::Instant;

mod calibration;
mod data;
mod metrics;
mod replay;
pub use data::VerifiedHandChronology;
pub use replay::AdaptiveReplayConfig;

const MAX_REPLAY_HANDS: usize = 100;

#[derive(Debug, Clone, PartialEq)]
pub struct AdaptiveBlueprintConfig {
    epochs: usize,
    held_out_subjects: Vec<u64>,
    training_end_unix_ms: Option<u64>,
    personalization_weight: f64,
    geometry_weight: f64,
    momentary_weight: f64,
    fisher_target: f64,
    split_fisher: bool,
    balanced_prediction: bool,
    gain_protected: bool,
    distortion_weight: f64,
    inter_player_weight: f64,
    geometry_epsilon: f64,
    meta_epsilon: f64,
    geometry_directions: usize,
    probe_count: usize,
    query_depths: Vec<usize>,
    geometry_seed: u64,
}

impl AdaptiveBlueprintConfig {
    pub fn from_value(value: &Value) -> Result<Self, HierarchicalTrainingError> {
        let invalid = HierarchicalTrainingError::InvalidAdaptiveCampaign;
        let mut keys = vec![
            "epochs",
            "held_out_subject_ids",
            "personalization_weight",
            "geometry_weight",
            "momentary_weight",
            "fisher_target",
            "distortion_weight",
            "inter_player_weight",
            "geometry_epsilon",
            "meta_epsilon",
            "geometry_directions",
            "probe_contexts",
            "query_depths",
            "geometry_seed",
        ];
        let training_end_unix_ms = if let Some(cutoff) = value.get("training_end_unix_ms") {
            keys.push("training_end_unix_ms");
            Some(unsigned(cutoff).map_err(invalid)?)
        } else {
            None // Original full-Train campaign schema, not a recovery path.
        };
        let split_fisher = match value.get("fisher_objective") {
            None => false, // Original schema: original directional target objective.
            Some(mode) if mode.as_str() == Some("shape_scale_v1") => {
                keys.push("fisher_objective");
                true
            }
            Some(_) => return Err(invalid("unknown fisher_objective".into())),
        };
        let (balanced_prediction, gain_protected) = match value.get("generator_objective") {
            None => (false, false),
            Some(mode) if mode.as_str() == Some("balanced_action_projected_v1") => {
                keys.push("generator_objective");
                (true, false)
            }
            Some(mode) if mode.as_str() == Some("gain_protected_v2") => {
                keys.push("generator_objective");
                (true, true)
            }
            Some(_) => return Err(invalid("unknown generator_objective".into())),
        };
        exact_keys(value, &keys).map_err(invalid)?;
        if training_end_unix_ms == Some(0) {
            return Err(invalid("causal training cutoff must be positive".into()));
        }
        let get_list = |name: &str| {
            value[name]
                .as_array()
                .filter(|list| list.iter().all(Value::is_u64))
                .ok_or_else(|| invalid(format!("{name} must be an array of unsigned integers")))
        };
        let cfg = Self {
            split_fisher,
            balanced_prediction,
            gain_protected,
            training_end_unix_ms,
            epochs: dimension(&value["epochs"]).map_err(invalid)?,
            held_out_subjects: get_list("held_out_subject_ids")?
                .iter()
                .map(unsigned)
                .collect::<Result<_, _>>()
                .map_err(invalid)?,
            personalization_weight: number(&value["personalization_weight"]).map_err(invalid)?,
            geometry_weight: number(&value["geometry_weight"]).map_err(invalid)?,
            momentary_weight: number(&value["momentary_weight"]).map_err(invalid)?,
            fisher_target: number(&value["fisher_target"]).map_err(invalid)?,
            distortion_weight: number(&value["distortion_weight"]).map_err(invalid)?,
            inter_player_weight: number(&value["inter_player_weight"]).map_err(invalid)?,
            geometry_epsilon: number(&value["geometry_epsilon"]).map_err(invalid)?,
            meta_epsilon: number(&value["meta_epsilon"]).map_err(invalid)?,
            geometry_directions: dimension(&value["geometry_directions"]).map_err(invalid)?,
            probe_count: dimension(&value["probe_contexts"]).map_err(invalid)?,
            query_depths: get_list("query_depths")?
                .iter()
                .map(dimension)
                .collect::<Result<_, _>>()
                .map_err(invalid)?,
            geometry_seed: unsigned(&value["geometry_seed"]).map_err(invalid)?,
        };
        if cfg.epochs == 0
            || cfg.held_out_subjects.iter().collect::<BTreeSet<_>>().len()
                != cfg.held_out_subjects.len()
            || cfg.personalization_weight < 0.0
            || cfg.geometry_weight < 0.0
            || cfg.momentary_weight < 0.0
            || (cfg.gain_protected != (cfg.momentary_weight == 0.0))
            || cfg.fisher_target <= 0.0
            || cfg.distortion_weight <= 0.0
            || cfg.inter_player_weight <= 0.0
            || !(0.0..=1.0).contains(&cfg.geometry_epsilon)
            || cfg.geometry_epsilon == 0.0
            || !(0.0..=1.0).contains(&cfg.meta_epsilon)
            || cfg.meta_epsilon == 0.0
            || cfg.geometry_directions == 0
            || (cfg.split_fisher && cfg.geometry_directions < 2)
            || (cfg.balanced_prediction && cfg.geometry_weight > 0.0 && !cfg.split_fisher)
            || (cfg.gain_protected && (!cfg.split_fisher || cfg.geometry_directions < 2))
            || cfg.probe_count == 0
            || cfg.query_depths.is_empty()
            || cfg
                .query_depths
                .iter()
                .any(|&d| d == 0 || d > MAX_REPLAY_HANDS)
            || cfg.query_depths.windows(2).any(|w| w[0] >= w[1])
            || cfg.geometry_seed == 0
        {
            return Err(invalid(
                "invalid adaptive campaign weights, depths or budgets".into(),
            ));
        }
        Ok(cfg)
    }

    fn value(&self) -> Value {
        let mut value = json!({
            "epochs": self.epochs,
            "held_out_subject_ids": self.held_out_subjects,
            "personalization_weight": self.personalization_weight,
            "geometry_weight": self.geometry_weight,
            "momentary_weight": self.momentary_weight,
            "fisher_target": self.fisher_target,
            "distortion_weight": self.distortion_weight,
            "inter_player_weight": self.inter_player_weight,
            "geometry_epsilon": self.geometry_epsilon,
            "meta_epsilon": self.meta_epsilon,
            "geometry_directions": self.geometry_directions,
            "probe_contexts": self.probe_count,
            "query_depths": self.query_depths,
            "geometry_seed": self.geometry_seed,
        });
        if self.split_fisher {
            value["fisher_objective"] = json!("shape_scale_v1");
        }
        if self.balanced_prediction {
            value["generator_objective"] = json!(if self.gain_protected {
                "gain_protected_v2"
            } else {
                "balanced_action_projected_v1"
            });
        }
        if let Some(cutoff) = self.training_end_unix_ms {
            value["training_end_unix_ms"] = json!(cutoff);
        }
        value
    }
}

#[derive(Debug, Clone)]
pub(super) struct AdaptiveCampaign {
    config: AdaptiveBlueprintConfig,
    chronology: String,
}

impl AdaptiveCampaign {
    pub(super) fn value(&self) -> Value {
        json!({"config": self.config.value(), "chronology_fingerprint": self.chronology})
    }

    pub(super) fn from_value(value: &Value) -> Result<Self, HierarchicalTrainingError> {
        let bad = HierarchicalTrainingError::InvalidCheckpoint;
        exact_keys(value, &["config", "chronology_fingerprint"]).map_err(bad)?;
        let chronology = value["chronology_fingerprint"]
            .as_str()
            .filter(|s| s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or_else(|| bad("invalid source chronology fingerprint".into()))?;
        Ok(Self {
            config: AdaptiveBlueprintConfig::from_value(&value["config"])?,
            chronology: chronology.to_owned(),
        })
    }

    pub(super) fn matches_chronology(&self, fingerprint: &str) -> bool {
        self.chronology == fingerprint
    }

    pub(super) fn matches_epochs(&self, epochs: (u64, u64, u64)) -> bool {
        let n = self.config.epochs as u64;
        epochs
            == (
                n,
                n * u64::from(self.config.personalization_weight > 0.0),
                n * u64::from(!self.config.gain_protected),
            )
    }

    pub(super) fn matches_optimizer_steps(&self, generator: u64, analyzer: u64) -> bool {
        generator > 0
            && analyzer
                == if self.config.gain_protected {
                    0
                } else {
                    generator
                }
    }
}

struct EpisodeTrace {
    states: Vec<PlayerBaselineState>,
    steps: Vec<ScalarStep>,
}

impl EpisodeTrace {
    fn run(
        trainer: &HierarchicalTrainer,
        support: &[Hand],
    ) -> Result<Self, HierarchicalTrainingError> {
        let adapter =
            PlayerBaselineAdapter::new(trainer.blueprint.clone(), trainer.baseline_config)?;
        let mut state = adapter.initialize_player();
        let mut states = vec![state.clone()];
        let mut steps = Vec::with_capacity(support.len());
        for hand in support {
            // The NLL and all its scores use the profile as it stood before
            // this hand. The same adapter commits the update once per hand.
            let (_, step) = adapter.adapt_scalar_hand(
                &mut state,
                &trainer.generator,
                hand.rank,
                &hand.decisions,
            )?;
            steps.push(step);
            states.push(state.clone());
        }
        Ok(Self { states, steps })
    }

    fn reverse(
        &self,
        trainer: &HierarchicalTrainer,
        support: &[Hand],
        seeds: &[Vec<f64>],
        epsilon: f64,
        gradient: &mut ObjectiveGradient,
    ) -> Result<Vec<f64>, HierarchicalTrainingError> {
        let std = trainer.blueprint.prior_std();
        let mut latent = vec![0.0; std.len()];
        let mut precision = 0.0;
        for i in (0..support.len()).rev() {
            axpy(&mut latent, &seeds[i + 1], 1.0);
            if precision == 0.0 && latent.iter().all(|x| *x == 0.0) {
                continue;
            }
            let (directions, input_precision) = self.steps[i].pullback(&latent, precision);
            precision = input_precision;
            for ((obs, legal), direction) in support[i].decisions.iter().zip(directions) {
                let norm = l2(&direction);
                if norm == 0.0 {
                    continue;
                }
                let current = self.states[i].baseline().profile();
                let shifted = |sign| {
                    offset_profile(
                        &trainer.generator,
                        current,
                        std,
                        &direction,
                        sign * epsilon / norm,
                    )
                };
                let plus = shifted(1.0)?;
                let minus = shifted(-1.0)?;
                if plus == minus {
                    return Err(HierarchicalTrainingError::InvalidAdaptiveCampaign(
                        "meta_epsilon does not resolve the latent at f32 precision".into(),
                    ));
                }
                let (positive, d_positive) =
                    trainer.generator.objective_gradient(&plus, obs, *legal)?;
                let (negative, d_negative) =
                    trainer.generator.objective_gradient(&minus, obs, *legal)?;
                let scale = norm / (2.0 * epsilon);
                gradient.add_scaled(&d_positive, scale);
                gradient.add_scaled(&d_negative, -scale);
                for (((z, &a), &b), &s) in latent
                    .iter_mut()
                    .zip(&positive.latent_gradient)
                    .zip(&negative.latent_gradient)
                    .zip(std)
                {
                    *z += scale * (f64::from(a) - f64::from(b)) * f64::from(s);
                }
            }
        }
        axpy(&mut latent, &seeds[0], 1.0);
        for (g, &s) in latent.iter_mut().zip(std) {
            *g /= f64::from(s);
        }
        Ok(latent)
    }
}

fn offset_profile(
    model: &NeuralBehaviourGenerator,
    profile: &BehaviourProfile,
    std: &[f32],
    direction: &[f64],
    scale: f64,
) -> Result<BehaviourProfile, HierarchicalTrainingError> {
    Ok(model.latent_config().profile(
        profile
            .as_slice()
            .iter()
            .zip(std)
            .zip(direction)
            .map(|((&z, &s), &v)| (f64::from(z) + scale * v * f64::from(s)) as f32)
            .collect(),
    )?)
}

fn axpy(target: &mut [f64], source: &[f64], scale: f64) {
    for (x, y) in target.iter_mut().zip(source) {
        *x += scale * y;
    }
}

fn latent_distance(a: &BehaviourProfile, b: &BehaviourProfile, std: &[f32]) -> f64 {
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .zip(std)
        .fold(0.0_f64, |norm, ((&a, &b), &s)| {
            norm.hypot((f64::from(a) - f64::from(b)) / f64::from(s))
        })
}

fn bounded_target(distance: f64, target: f64) -> f64 {
    -(-target * distance.powi(2) / 8.0).exp_m1()
}

// Resolution-normalized secants: a fixed positive reference scale at epsilon
// regularizes the relative loss continuously, including coincident profiles.
// Target and resolution are held fixed with the empirical anchor measure.
fn secant_residual_scale(target: f64, resolution: f64) -> f64 {
    1.0 / (target + resolution)
}

fn predictions(
    probes: &[JointProbe],
    model: &NeuralBehaviourGenerator,
    profile: &BehaviourProfile,
) -> Result<Vec<JointPrediction>, HierarchicalTrainingError> {
    probes
        .iter()
        .map(|probe| Ok(probe.prediction(model, profile)?))
        .collect()
}

fn mean_distance(
    probes: &[JointProbe],
    a: &[JointPrediction],
    b: &[JointPrediction],
) -> JointDistance {
    let mut result = JointDistance::default();
    for ((probe, a), b) in probes.iter().zip(a).zip(b) {
        result.add(probe.distance(a, b), 1.0 / probes.len() as f64);
    }
    result
}

struct Objective {
    value: f64,
    generator: ObjectiveGradient,
    centre: Vec<f64>,
}

impl Objective {
    fn zero(trainer: &HierarchicalTrainer) -> Self {
        Self {
            value: 0.0,
            generator: ObjectiveGradient::zero(&trainer.generator),
            centre: vec![0.0; trainer.blueprint.centre().dimension()],
        }
    }

    fn report(&self, weight: f64) -> Value {
        let g = self.generator.dot(&self.generator).sqrt();
        let z = l2(&self.centre);
        json!({"nll_or_penalty": self.value, "weighted_value": weight * self.value,
               "generator_gradient_norm": (weight > 0.0).then_some(g),
               "weighted_generator_gradient_norm": weight * g,
               "z0_gradient_norm": (weight > 0.0).then_some(z),
               "weighted_z0_gradient_norm": weight * z})
    }
}

fn action_balance_weights(
    rows: &[&Decision],
) -> Result<[f64; ACTION_COUNT], HierarchicalTrainingError> {
    let mut counts = [0usize; ACTION_COUNT];
    for (obs, _) in rows.iter().copied() {
        counts[usize::from(action_id(obs.observed.kind))] += 1;
    }
    if counts.contains(&0) {
        return Err(HierarchicalTrainingError::InvalidAdaptiveCampaign(
            "balanced Action objective requires all five actions in retained Train".into(),
        ));
    }
    Ok(counts.map(|n| rows.len() as f64 / (ACTION_COUNT as f64 * n as f64)))
}

// Geometry is only allowed in the orthogonal complement of the two active
// predictive gradients. Work in raw parameter-gradient coordinates, before
// Adam; this is not a guarantee about Adam's realized parameter update.
const GEOMETRY_PREDICTION_BUDGET: f64 = 0.25;

fn protected_geometry(
    trainer: &HierarchicalTrainer,
    pop: &ObjectiveGradient,
    pers: &ObjectiveGradient,
    geo: &ObjectiveGradient,
    config: &AdaptiveBlueprintConfig,
) -> Result<(ObjectiveGradient, Value), HierarchicalTrainingError> {
    let model = &trainer.generator;
    let mut basis: Vec<ObjectiveGradient> = Vec::new();
    let mut predictive = ObjectiveGradient::zero(model);
    for (source, weight) in [(pop, 1.0), (pers, config.personalization_weight)] {
        if weight == 0.0 {
            continue;
        }
        predictive.add_scaled(source, weight);
        let norm = source.dot(source).sqrt();
        if !norm.is_finite() {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        if norm == 0.0 {
            continue;
        }
        let mut orthogonal = ObjectiveGradient::zero(model);
        orthogonal.add_scaled(source, norm.recip());
        for _ in 0..2 {
            for q in &basis {
                let coefficient = orthogonal.dot(q);
                orthogonal.add_scaled(q, -coefficient);
            }
        }
        let residual = orthogonal.dot(&orthogonal).sqrt();
        if !residual.is_finite() {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        // Numerical rank threshold for the two normalized normals.
        if residual > 1e-10 {
            let mut unit = ObjectiveGradient::zero(model);
            unit.add_scaled(&orthogonal, residual.recip());
            basis.push(unit);
        }
    }
    let predictive_norm = predictive.dot(&predictive).sqrt();
    let mut projected = ObjectiveGradient::zero(model);
    projected.add_scaled(geo, config.geometry_weight);
    let raw_norm = projected.dot(&projected).sqrt();
    for _ in 0..2 {
        for q in &basis {
            let coefficient = projected.dot(q);
            projected.add_scaled(q, -coefficient);
        }
    }
    let projected_norm = projected.dot(&projected).sqrt();
    let budget = GEOMETRY_PREDICTION_BUDGET * predictive_norm;
    if ![predictive_norm, raw_norm, projected_norm, budget]
        .into_iter()
        .all(f64::is_finite)
    {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    let factor = if projected_norm > budget {
        budget / projected_norm
    } else {
        1.0
    };
    let mut applied = ObjectiveGradient::zero(model);
    applied.add_scaled(&projected, factor);
    let applied_norm = applied.dot(&applied).sqrt();
    let pop_dot = applied.dot(pop);
    let pers_dot = applied.dot(pers);
    let pop_bound = 1e-8 * raw_norm * pop.dot(pop).sqrt();
    let pers_bound = 1e-8 * raw_norm * pers.dot(pers).sqrt();
    if ![applied_norm, pop_dot, pers_dot, pop_bound, pers_bound]
        .into_iter()
        .all(f64::is_finite)
        || applied_norm > budget + 1e-12 * raw_norm
        || pop_dot.abs() > pop_bound
        || (config.personalization_weight > 0.0 && pers_dot.abs() > pers_bound)
    {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    Ok((
        applied,
        json!({
            "method": "predictive_span_orthogonal_before_adam_v1",
            "predictive_span_rank": basis.len(),
            "predictive_norm": predictive_norm,
            "raw_weighted_geometry_norm": raw_norm,
            "projected_geometry_norm": projected_norm,
            "applied_geometry_norm": applied_norm,
            "budget": budget,
            "applied_dot_population": pop_dot,
            "applied_dot_personalization": pers_dot,
            "population_dot_tolerance": pop_bound,
            "personalization_dot_tolerance": pers_bound,
        }),
    ))
}

fn population_objective(
    trainer: &HierarchicalTrainer,
    rows: &[&Decision],
    action_weights: Option<&[f64; ACTION_COUNT]>,
    pairwise: bool,
) -> Result<Objective, HierarchicalTrainingError> {
    let mut total = Objective::zero(trainer);
    for chunk in rows.chunks(trainer.optimization.blueprint_batch_decisions) {
        let mut batch = GeneratorGradientBatch::new(&trainer.generator);
        for (obs, legal) in chunk.iter().copied() {
            batch.accumulate_snapshot_encoded(trainer.blueprint.centre(), obs, legal)?;
        }
        let loss = batch.mean_loss()?;
        let weight = chunk.len() as f64 / rows.len() as f64;
        total.value += weight * loss.total;
        total
            .generator
            .add_scaled(&ObjectiveGradient::from_batch(&batch)?, weight);
        for (z, g) in total.centre.iter_mut().zip(loss.latent_gradient) {
            *z += weight * f64::from(g);
        }
    }
    if let Some(weights) = action_weights {
        let scale = 1.0 / rows.len() as f64;
        for (obs, legal) in rows.iter().copied() {
            let (loss, latent, gradient) = trainer.generator.balanced_action_objective(
                trainer.blueprint.centre(),
                obs,
                *legal,
                weights,
                pairwise,
            )?;
            total.value += scale * loss;
            total.generator.add_scaled(&gradient, scale);
            axpy(&mut total.centre, &latent, scale);
        }
    }
    Ok(total)
}

fn personalization_objective(
    trainer: &HierarchicalTrainer,
    episode: &Episode<'_>,
    trace: &EpisodeTrace,
    query: &[&Decision],
    config: &AdaptiveBlueprintConfig,
    action_weights: Option<&[f64; ACTION_COUNT]>,
) -> Result<Objective, HierarchicalTrainingError> {
    let mut objective = Objective::zero(trainer);
    let dim = trainer.blueprint.centre().dimension();
    let mut seeds = vec![vec![0.0; dim]; trace.states.len()];
    let scale = 1.0 / (query.len() as f64 * config.query_depths.len() as f64);
    for &depth in &config.query_depths {
        let profile = trace.states[depth].baseline().profile();
        for &(obs, legal) in query {
            if config.personalization_weight == 0.0 {
                objective.value += scale
                    * trainer
                        .generator
                        .score_observation_encoded(profile, obs, legal)?
                        .total;
                if let Some(weights) = action_weights {
                    let (loss, _, _) = trainer.generator.balanced_action_objective(
                        profile,
                        obs,
                        *legal,
                        weights,
                        config.gain_protected,
                    )?;
                    objective.value += scale * loss;
                }
                continue;
            }
            let (loss, gradient) = trainer.generator.objective_gradient(profile, obs, *legal)?;
            objective.value += scale * loss.total;
            objective.generator.add_scaled(&gradient, scale);
            for ((g, dz), &s) in seeds[depth]
                .iter_mut()
                .zip(loss.latent_gradient)
                .zip(trainer.blueprint.prior_std())
            {
                *g += scale * f64::from(dz) * f64::from(s);
            }
            if let Some(weights) = action_weights {
                let (loss, latent, gradient) = trainer.generator.balanced_action_objective(
                    profile,
                    obs,
                    *legal,
                    weights,
                    config.gain_protected,
                )?;
                objective.value += scale * loss;
                objective.generator.add_scaled(&gradient, scale);
                for ((g, dz), &std) in seeds[depth]
                    .iter_mut()
                    .zip(latent)
                    .zip(trainer.blueprint.prior_std())
                {
                    *g += scale * dz * f64::from(std);
                }
            }
        }
    }
    if config.personalization_weight > 0.0 {
        objective.centre = trace.reverse(
            trainer,
            episode.support,
            &seeds,
            config.meta_epsilon,
            &mut objective.generator,
        )?;
    }
    Ok(objective)
}

fn relative_objective(
    trainer: &HierarchicalTrainer,
    adapted: &Objective,
    baseline: &Objective,
) -> Objective {
    let mut result = Objective::zero(trainer);
    result.value = adapted.value - baseline.value;
    result.generator.add_scaled(&adapted.generator, 1.0);
    result.generator.add_scaled(&baseline.generator, -1.0);
    axpy(&mut result.centre, &adapted.centre, 1.0);
    axpy(&mut result.centre, &baseline.centre, -1.0);
    result
}

fn momentary_objective(
    trainer: &HierarchicalTrainer,
    trace: &EpisodeTrace,
    query: &[&Decision],
    noise: &mut NoiseStream,
) -> Result<(Objective, AnalyzerGradientBatch, f64), HierarchicalTrainingError> {
    let mut total = Objective::zero(trainer);
    // Condition the variational objective on the frozen episode's final Z1.
    // Only the explicit personalization term differentiates through Z1.
    let state = &trace.states[trace.steps.len()];
    let baseline = state.baseline();
    let dim = trainer.blueprint.centre().dimension();
    let mut batch = AnalyzerGradientBatch::new(&trainer.analyzer);
    let outer = 1.0 / query.len() as f64;
    let mut kl = 0.0;
    for &(obs, legal) in query {
        let pair = trainer.analyzer.infer_encoded(obs, baseline)?;
        let prior_noise = noise.sample(dim);
        let posterior_noise = noise.sample(dim);
        let prior = pair.prior().sample(&prior_noise)?;
        let posterior = pair.posterior().sample(&posterior_noise)?;
        let (p_loss, p_grad) = trainer.generator.objective_gradient(&prior, obs, *legal)?;
        let (q_loss, q_grad) = trainer
            .generator
            .objective_gradient(&posterior, obs, *legal)?;
        let conditional_kl = batch.accumulate_encoded(
            &trainer.analyzer,
            baseline,
            obs,
            &prior_noise,
            &posterior_noise,
            &p_loss.latent_gradient,
            &q_loss.latent_gradient,
            trainer.beta_kl,
        )?;
        total.value +=
            outer * (0.5 * (p_loss.total + q_loss.total) + trainer.beta_kl * conditional_kl);
        kl += outer * conditional_kl;
        total.generator.add_scaled(&p_grad, 0.5 * outer);
        total.generator.add_scaled(&q_grad, 0.5 * outer);
    }
    Ok((total, batch, kl))
}

fn add_distance_gradient(
    trainer: &HierarchicalTrainer,
    probes: &[JointProbe],
    left: &[JointPrediction],
    right: &[JointPrediction],
    objective: &mut Objective,
    scale: f64,
) -> Result<(), HierarchicalTrainingError> {
    let scale = scale / probes.len() as f64;
    for ((probe, a), b) in probes.iter().zip(left).zip(right) {
        let g = probe.distance_gradient(&trainer.generator, a, b)?;
        objective.generator.add_scaled(&g, scale);
        let g = probe.distance_gradient(&trainer.generator, b, a)?;
        objective.generator.add_scaled(&g, scale);
    }
    Ok(())
}

fn terminal_profile(
    trainer: &HierarchicalTrainer,
    support: &[Hand],
) -> Result<BehaviourProfile, HierarchicalTrainingError> {
    let adapter = PlayerBaselineAdapter::new(trainer.blueprint.clone(), trainer.baseline_config)?;
    let mut state = adapter.initialize_player();
    for hand in support {
        adapter.adapt_hand(&mut state, &trainer.generator, hand.rank, &hand.decisions)?;
    }
    Ok(state.baseline().profile().clone())
}

// For uniform unit directions u and exact mean m=tr(F)/d,
// (d+2)/2 * E[(u^T F u / m - 1)^2] = ||F/m-I||_F^2/d.
// Here both expectation and mean use the finite sampled directions at one
// anchor: a stochastic proxy, not the exact matrix loss. Differentiate the
// sample mean as well as each directional secant; do not detach the mean.
struct DirectionalFisherLoss {
    isotropy: f64,
    scale: f64,
    isotropy_gradient: Vec<f64>,
    scale_gradient: Vec<f64>,
}

fn directional_fisher_loss(
    q: &[f64],
    target: f64,
    dim: usize,
) -> Result<DirectionalFisherLoss, HierarchicalTrainingError> {
    if q.len() < 2
        || dim == 0
        || !target.is_finite()
        || target <= 0.0
        || q.iter().any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    let n = q.len() as f64;
    let mean = q.iter().sum::<f64>() / n;
    if !mean.is_finite() || mean <= 0.0 {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    let relative = q.iter().map(|v| v / mean - 1.0).collect::<Vec<_>>();
    let variance = relative.iter().map(|r| r.powi(2)).sum::<f64>() / n;
    let factor = (dim as f64 + 2.0) / 2.0;
    let log_scale = mean.ln() - target.ln();
    let isotropy = factor * variance;
    let scale = log_scale.powi(2);
    let isotropy_gradient = relative
        .iter()
        .map(|r| 2.0 * factor * (r - variance) / (n * mean))
        .collect::<Vec<_>>();
    let scale_gradient = vec![2.0 * log_scale / (n * mean); q.len()];
    if !isotropy.is_finite()
        || !scale.is_finite()
        || isotropy_gradient
            .iter()
            .chain(&scale_gradient)
            .any(|v| !v.is_finite())
    {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    Ok(DirectionalFisherLoss {
        isotropy,
        scale,
        isotropy_gradient,
        scale_gradient,
    })
}

fn fisher_eigendirections(
    model: &NeuralBehaviourGenerator,
    probes: &[JointProbe],
    profile: &BehaviourProfile,
    std: &[f32],
) -> Result<Vec<Vec<f64>>, HierarchicalTrainingError> {
    let dim = std.len();
    let mut parts = std::array::from_fn(|_| vec![vec![0.0; dim]; dim]);
    for probe in probes {
        let prediction = probe.prediction(model, profile)?;
        probe.accumulate_fisher(
            model,
            &prediction,
            std,
            1.0 / probes.len() as f64,
            &mut parts,
        );
    }
    let mut joint = parts[0].clone();
    for component in &parts[1..] {
        for (row, source) in joint.iter_mut().zip(component) {
            axpy(row, source, 1.0);
        }
    }
    let mut scale = 0.0_f64;
    for &v in joint.iter().flatten() {
        if !v.is_finite() {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        scale = scale.max(v.abs());
    }
    if scale <= 0.0 {
        return Err(HierarchicalTrainingError::InvalidFisherGeometry(
            "zero predictive Fisher in spectral objective",
        ));
    }
    for v in joint.iter_mut().flatten() {
        *v /= scale;
    }
    let (eigen, basis) = symmetric_eigensystem(joint)?;
    let tolerance = 64.0 * f64::EPSILON * dim as f64;
    if eigen.iter().any(|v| !v.is_finite() || *v < -tolerance) {
        return Err(HierarchicalTrainingError::InvalidFisherGeometry(
            "invalid spectral Fisher",
        ));
    }
    let mut order = (0..dim).collect::<Vec<_>>();
    order.sort_by(|&a, &b| eigen[a].total_cmp(&eigen[b]));
    Ok(order
        .into_iter()
        .map(|j| basis.iter().map(|row| row[j]).collect())
        .collect())
}

// Spectral log-shape penalty with explicit positive resolution k/1000.
// This resolves tiny eigenvalues rather than letting large eigenvalues
// dominate a squared relative residual. The loss is differentiated through
// the secants, holding the sampled exact eigendirections fixed.
fn spectral_secant_loss(
    q: &[f64],
    target: f64,
) -> Result<DirectionalFisherLoss, HierarchicalTrainingError> {
    if q.len() < 2
        || !target.is_finite()
        || target <= 0.0
        || q.iter().any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    let n = q.len() as f64;
    let resolution = target * 0.001;
    let mean = q.iter().sum::<f64>() / n;
    let base = mean + resolution;
    let residuals = q
        .iter()
        .map(|v| ((v + resolution) / base).ln())
        .collect::<Vec<_>>();
    let mean_r = residuals.iter().sum::<f64>() / n;
    let log_scale = (base / (target + resolution)).ln();
    let isotropy = residuals.iter().map(|v| v.powi(2)).sum::<f64>() / n;
    let scale = log_scale.powi(2);
    let isotropy_gradient = q
        .iter()
        .zip(&residuals)
        .map(|(v, r)| 2.0 / n * (r / (v + resolution) - mean_r / base))
        .collect::<Vec<_>>();
    let scale_gradient = vec![2.0 * log_scale / (n * base); q.len()];
    if !isotropy.is_finite()
        || !scale.is_finite()
        || isotropy_gradient
            .iter()
            .chain(&scale_gradient)
            .any(|v| !v.is_finite())
    {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    Ok(DirectionalFisherLoss {
        isotropy,
        scale,
        isotropy_gradient,
        scale_gradient,
    })
}

fn geometry_objective(
    trainer: &HierarchicalTrainer,
    trace: &EpisodeTrace,
    partner: &Episode<'_>,
    probes: &[JointProbe],
    noise: &mut NoiseStream,
    config: &AdaptiveBlueprintConfig,
    step_index: usize,
) -> Result<(Objective, Value), HierarchicalTrainingError> {
    let mut total = Objective::zero(trainer);
    let model = &trainer.generator;
    let std = trainer.blueprint.prior_std();
    let last = trace.steps.len();
    let anchors = BTreeSet::from([0, last / 2, last]);
    let epsilon = config.geometry_epsilon;
    let derivative_scale = 8.0 / epsilon.powi(2) / config.fisher_target;
    let weight = 1.0 / (anchors.len() as f64 * config.geometry_directions as f64);
    let mut locations = Vec::new();
    let mut fisher_iso = Objective::zero(trainer);
    let mut fisher_scale = Objective::zero(trainer);
    let anchor_weight = if config.gain_protected {
        1.0
    } else {
        1.0 / anchors.len() as f64
    };
    let secant_factor = 8.0 / epsilon.powi(2);
    let mut spectral_secants: Option<Vec<f64>> = None;
    // The empirical anchor measure is re-sampled from the current trajectories.
    // Hold that sampling measure fixed in the geometry gradient.
    let anchor_slot = step_index % anchors.len();
    for (slot, i) in anchors.into_iter().enumerate() {
        let centre = trace.states[i].baseline().profile();
        let mut directional = Vec::with_capacity(config.geometry_directions);
        let directions = if config.gain_protected {
            if slot == anchor_slot {
                fisher_eigendirections(model, probes, centre, std)?
            } else {
                Vec::new()
            }
        } else {
            (0..config.geometry_directions)
                .map(|_| noise.sample(std.len()))
                .collect::<Vec<_>>()
        };
        for direction in directions {
            let norm = l2(&direction);
            if !norm.is_finite() || norm == 0.0 {
                return Err(HierarchicalTrainingError::NonFiniteUpdate);
            }
            let left = offset_profile(model, centre, std, &direction, -0.5 * epsilon / norm)?;
            let right = offset_profile(model, centre, std, &direction, 0.5 * epsilon / norm)?;
            if left == right {
                return Err(HierarchicalTrainingError::InvalidAdaptiveCampaign(
                    "geometry_epsilon does not resolve the latent at f32 precision".into(),
                ));
            }
            let a = predictions(probes, model, &left)?;
            let b = predictions(probes, model, &right)?;
            let h2 = mean_distance(probes, &a, &b).squared();
            if config.split_fisher {
                directional.push((a, b, secant_factor * h2));
            } else {
                let residual = derivative_scale * h2 - 1.0;
                total.value += weight * residual.powi(2);
                add_distance_gradient(
                    trainer,
                    probes,
                    &a,
                    &b,
                    &mut total,
                    2.0 * weight * residual * derivative_scale,
                )?;
            }
        }
        if config.split_fisher && !directional.is_empty() {
            let q = directional.iter().map(|(_, _, v)| *v).collect::<Vec<_>>();
            if config.gain_protected {
                spectral_secants = Some(q.clone());
            }
            let loss = if config.gain_protected {
                spectral_secant_loss(&q, config.fisher_target)?
            } else {
                directional_fisher_loss(&q, config.fisher_target, std.len())?
            };
            fisher_iso.value += anchor_weight * loss.isotropy;
            fisher_scale.value += anchor_weight * loss.scale;
            for (((a, b, _), iso), scale) in directional
                .iter()
                .zip(&loss.isotropy_gradient)
                .zip(&loss.scale_gradient)
            {
                add_distance_gradient(
                    trainer,
                    probes,
                    a,
                    b,
                    &mut fisher_iso,
                    anchor_weight * secant_factor * iso,
                )?;
                add_distance_gradient(
                    trainer,
                    probes,
                    a,
                    b,
                    &mut fisher_scale,
                    anchor_weight * secant_factor * scale,
                )?;
            }
        }
        locations.push((centre, predictions(probes, model, centre)?));
    }
    if config.split_fisher {
        for term in [&fisher_iso, &fisher_scale] {
            total.value += term.value;
            total.generator.add_scaled(&term.generator, 1.0);
        }
    }
    let fisher = total;
    let mut intra = Objective::zero(trainer);
    let resolution = bounded_target(epsilon, config.fisher_target);
    if !resolution.is_finite() || resolution <= 0.0 {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    let pairs = locations.len() * (locations.len() - 1) / 2;
    let weight = config.distortion_weight / pairs as f64;
    for (i, (a, pa)) in locations.iter().enumerate() {
        for (b, pb) in &locations[i + 1..] {
            let target = bounded_target(latent_distance(a, b, std), config.fisher_target);
            let scale = secant_residual_scale(target, resolution);
            let residual = (mean_distance(probes, pa, pb).squared() - target) * scale;
            intra.value += weight * residual.powi(2);
            add_distance_gradient(
                trainer,
                probes,
                pa,
                pb,
                &mut intra,
                2.0 * weight * residual * scale,
            )?;
        }
    }
    // Build both profiles under this step's exact snapshot. The partner uses
    // only their preceding Train support and does not need a meta-gradient tape.
    let partner_profile = terminal_profile(trainer, partner.support)?;
    let partner_policy = predictions(probes, model, &partner_profile)?;
    let (own_profile, own_policy) = locations
        .last()
        .ok_or(HierarchicalTrainingError::EmptyTraining)?;
    let separation = latent_distance(own_profile, &partner_profile, std);
    let target = bounded_target(separation, config.fisher_target);
    let distance = mean_distance(probes, own_policy, &partner_policy);
    let scale = secant_residual_scale(target, resolution);
    let residual = (distance.squared() - target) * scale;
    let cross_penalty = config.inter_player_weight * residual.powi(2);
    let mut inter = Objective::zero(trainer);
    inter.value = cross_penalty;
    add_distance_gradient(
        trainer,
        probes,
        own_policy,
        &partner_policy,
        &mut inter,
        2.0 * config.inter_player_weight * residual * scale,
    )?;
    let mut total = Objective::zero(trainer);
    for term in [&fisher, &intra, &inter] {
        total.value += term.value;
        total.generator.add_scaled(&term.generator, 1.0);
    }
    let report = json!({
        "partner_subject_id": partner.subject,
        "partner_support_first": partner.support[0].index,
        "partner_support_last": partner.support[partner.support.len() - 1].index,
        "latent_distance_prior_units": separation,
        "behavioral_distance": distance.report(),
        "target_squared_hellinger": target,
        "penalty": cross_penalty,
        "secant_resolution": resolution,
        "spectral_anchor_slot": config.gain_protected.then_some(anchor_slot),
        "spectral_directions": config.gain_protected.then_some(std.len()),
        "spectral_secants": spectral_secants,
        "geometry_components": {
            "fisher": fisher.report(config.geometry_weight),
            "fisher_isotropy": config.split_fisher.then(|| fisher_iso.report(config.geometry_weight)),
            "fisher_scale": config.split_fisher.then(|| fisher_scale.report(config.geometry_weight)),
            "intra_player": intra.report(config.geometry_weight),
            "inter_player": inter.report(config.geometry_weight),
        },
    });
    Ok((total, report))
}

impl HierarchicalTrainer {
    pub fn is_adaptive_blueprint(&self) -> bool {
        self.adaptive_campaign.is_some()
    }

    /// Train only A with the complete baseline fixed at its initial Z0 state.
    /// All retained population Train decisions are used exactly once per epoch;
    /// the sealed adaptive campaign's identity and causal exclusions still apply.
    pub fn train_locked_analyzer<P: ExactLegalityProvider>(
        &mut self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        chronology: &VerifiedHandChronology,
        epochs: usize,
        provider: &mut P,
    ) -> Result<Vec<HierarchicalEpochReport>, HierarchicalTrainingError> {
        if epochs == 0
            || self.baseline_config.uses_isotropic_precision() != self.is_adaptive_blueprint()
        {
            return Err(HierarchicalTrainingError::InvalidPhaseOrHistory);
        }
        self.check_evaluation_dataset(dataset, partitions)?;
        chronology.check(dataset, partitions)?;
        selected_subjects(dataset, &self.last_subjects)?;
        let excluded = if let Some(campaign) = &self.adaptive_campaign {
            if !campaign.matches_chronology(&chronology.fingerprint) {
                return Err(HierarchicalTrainingError::TrainingPartitionChanged);
            }
            let reserve = data::reserved_hands(dataset, &campaign.config)?;
            data::training_exclusions(dataset, chronology, &campaign.config, &reserve)
        } else {
            BTreeSet::new()
        };
        let mut working = self.clone();
        if let Some(progress) = &working.locked_analyzer {
            if progress.chronology_fingerprint != chronology.fingerprint
                || progress.frozen_state_id != working.frozen_state_id()?
            {
                return Err(HierarchicalTrainingError::TrainingPartitionChanged);
            }
        } else {
            working.locked_analyzer = Some(LockedAnalyzerProgress {
                source_model_id: self.model_id()?,
                frozen_state_id: self.frozen_state_id()?,
                chronology_fingerprint: chronology.fingerprint.clone(),
                epochs: 0,
                optimizer_steps: 0,
            });
        }
        let train = TrainSet::prepare(dataset, partitions, chronology, &excluded, provider)?;
        let population = train.population();
        let baseline = working.locked_player_baseline()?;
        let mut reports = Vec::new();
        for _ in 0..epochs {
            let mut objective = 0.0;
            let mut kl = 0.0;
            let mut optimizer_steps = 0usize;
            let previous_steps = working.analyzer_adam.steps();
            for batch in population.chunks(working.optimization.blueprint_batch_decisions) {
                let (batch_objective, batch_kl) =
                    working.train_momentary_batch(&baseline, batch.iter().copied())?;
                objective += batch_objective;
                kl += batch_kl;
                optimizer_steps += 1;
            }
            if !objective.is_finite() || !kl.is_finite() {
                return Err(HierarchicalTrainingError::NonFiniteUpdate);
            }
            let steps = u64::try_from(optimizer_steps)
                .map_err(|_| HierarchicalTrainingError::CountOverflow)?;
            if working.analyzer_adam.steps().checked_sub(previous_steps) != Some(steps) {
                return Err(HierarchicalTrainingError::InvalidPhaseOrHistory);
            }
            working.momentary_epochs = working
                .momentary_epochs
                .checked_add(1)
                .ok_or(HierarchicalTrainingError::CountOverflow)?;
            let progress = working
                .locked_analyzer
                .as_mut()
                .ok_or(HierarchicalTrainingError::InvalidPhaseOrHistory)?;
            progress.epochs = progress
                .epochs
                .checked_add(1)
                .ok_or(HierarchicalTrainingError::CountOverflow)?;
            progress.optimizer_steps = progress
                .optimizer_steps
                .checked_add(steps)
                .ok_or(HierarchicalTrainingError::CountOverflow)?;
            reports.push(HierarchicalEpochReport {
                phase: HierarchicalPhase::Momentary,
                decisions: train.count,
                optimizer_steps,
                mean_objective: objective / train.count as f64,
                mean_conditional_kl: Some(kl / train.count as f64),
            });
        }
        if working.frozen_state_id()? != self.frozen_state_id()? {
            return Err(HierarchicalTrainingError::InvalidCheckpoint(
                "locked Analyzer changed Z0, G or G optimizer".into(),
            ));
        }
        *self = working;
        Ok(reports)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn train_adaptive_blueprint<P: ExactLegalityProvider, W: Write>(
        &mut self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        chronology: &VerifiedHandChronology,
        subjects: &[u64],
        episode: TrainingEpisodeConfig,
        config: &AdaptiveBlueprintConfig,
        provider: &mut P,
        writer: &mut W,
    ) -> Result<(), HierarchicalTrainingError> {
        if self.blueprint_epochs != 0
            || self.generator_adam.steps() != 0
            || self.analyzer_adam.steps() != 0
            || !self.baseline_config.uses_isotropic_precision()
            || episode.support_hands == 0
            || episode.query_hands == 0
            || episode.support_hands > MAX_REPLAY_HANDS
            || config.query_depths.last() != Some(&episode.support_hands)
            || (config.gain_protected
                && config.geometry_directions != self.blueprint.centre().dimension())
        {
            return Err(HierarchicalTrainingError::InvalidPhaseOrHistory);
        }
        let start = Instant::now();
        chronology.check(dataset, partitions)?;
        let mut trainer = self.clone();
        trainer.bind_training_context(dataset, subjects, partitions, episode)?;
        if subjects
            .iter()
            .any(|id| config.held_out_subjects.contains(id))
        {
            return Err(HierarchicalTrainingError::InvalidAdaptiveCampaign(
                "V14 training subjects overlap the reserved cohort".into(),
            ));
        }
        let reserve = data::reserved_hands(dataset, config)?;
        let excluded = data::training_exclusions(dataset, chronology, config, &reserve);
        let train = TrainSet::prepare(dataset, partitions, chronology, &excluded, provider)?;
        let population = train.population();
        let action_weights = if config.balanced_prediction {
            Some(action_balance_weights(&population)?)
        } else {
            None
        };
        let episodes = data::episodes(&train, subjects, episode)?;
        if episodes.is_empty() || train.count < episodes.len() {
            return Err(HierarchicalTrainingError::EmptyTraining);
        }
        let partners = if config.geometry_weight > 0.0 {
            Some(data::EpisodePartners::new(&episodes)?)
        } else {
            None
        };
        let probes = data::probe_ranks(population.len(), config.probe_count)?
            .into_iter()
            .map(|rank| {
                let (obs, legal) = population[rank];
                JointProbe::new(obs, *legal)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut prior_predictions =
            predictions(&probes, &trainer.generator, trainer.blueprint.centre())?;
        let mut geometry_noise = NoiseStream::new(config.geometry_seed)?;
        let mut noise = trainer.noise;
        metrics::line(
            writer,
            &json!({
                "record": "header",
                "format": "lechiffre.behavioural.adaptive-training.v1",
                "initial_model_id": trainer.model_id()?,
                "dataset_fingerprint": dataset.dataset_fingerprint(),
                "manifest_fingerprint": partitions.manifest_fingerprint(),
                "chronology_fingerprint": chronology.fingerprint,
                "legality_fingerprint": dataset.legality_fingerprint()?,
                "training_subject_ids": subjects,
                "latent_dimension": trainer.blueprint.centre().dimension(),
                "training_config": config.value(),
            "balanced_action_weights": action_weights,
            "action_auxiliary": if config.gain_protected { "proper_balanced_plus_pairwise_v2" } else { "proper_balanced_v1" },
            "meta_objective": if config.gain_protected { "adapted_minus_unadapted_query" } else { "absolute_query" },
            "generator_momentary_weight": config.momentary_weight,
            "analyzer_frozen": config.gain_protected,
            "geometry_gradient_budget_fraction": (config.balanced_prediction && !config.gain_protected).then_some(GEOMETRY_PREDICTION_BUDGET),
            "inner_adaptation_objective": "unchanged_joint_nll",
            "geometry_objective": if config.gain_protected { "exact_fisher_eigenvectors_log_secants_v2" } else if config.split_fisher { "shape_scale_v1_with_resolution_normalized_secants" } else { "resolution_normalized_secants_v1" },
                "support_hands": episode.support_hands,
                "query_hands": episode.query_hands,
                "training_decisions_per_epoch": train.count,
                "excluded_train_hands": reserve.iter().filter(|&&i| partitions.contains_train(i)).count(),
            "excluded_train_hands_total": excluded.iter().filter(|&&i| partitions.contains_train(i)).count(),
                "probe_contexts": probes.iter().map(JointProbe::context).collect::<Vec<_>>(),
            }),
        )?;
        for epoch in 0..config.epochs {
            let mut start_row = 0;
            let n = episodes.len();
            for (i, episode) in episodes.iter().enumerate() {
                let size = train.count / n + usize::from(i < train.count % n);
                let end = start_row + size;
                let batch_start = Instant::now();
                let trace = EpisodeTrace::run(&trainer, episode.support)?;
                let query = episode
                    .query
                    .iter()
                    .flat_map(|h| &h.decisions)
                    .collect::<Vec<_>>();
                let pop = population_objective(
                    &trainer,
                    &population[start_row..end],
                    action_weights.as_ref(),
                    config.gain_protected,
                )?;
                let pers = personalization_objective(
                    &trainer,
                    episode,
                    &trace,
                    &query,
                    config,
                    action_weights.as_ref(),
                )?;
                let (query_base, gain) =
                    if config.gain_protected && config.personalization_weight > 0.0 {
                        let baseline =
                            population_objective(&trainer, &query, action_weights.as_ref(), true)?;
                        let gain = relative_objective(&trainer, &pers, &baseline);
                        (baseline, gain)
                    } else {
                        (Objective::zero(&trainer), Objective::zero(&trainer))
                    };
                let (geo, cross_geometry) = if let Some(schedule) = &partners {
                    let other = &episodes[schedule.partner(i, epoch)];
                    let step_index = epoch * n + i;
                    if config.gain_protected {
                        let offset =
                            ((step_index as u128 * 7919 + u128::from(config.geometry_seed))
                                % population.len() as u128) as usize;
                        let ranks = data::probe_ranks(population.len(), config.probe_count)?
                            .into_iter()
                            .map(|r| (r + offset) % population.len())
                            .collect::<Vec<_>>();
                        let step_probes = ranks
                            .iter()
                            .map(|&r| {
                                let (obs, legal) = population[r];
                                JointProbe::new(obs, *legal)
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        let (objective, mut report) = geometry_objective(
                            &trainer,
                            &trace,
                            other,
                            &step_probes,
                            &mut geometry_noise,
                            config,
                            step_index,
                        )?;
                        report["train_probe_ranks"] = json!(ranks);
                        (objective, report)
                    } else {
                        geometry_objective(
                            &trainer,
                            &trace,
                            other,
                            &probes,
                            &mut geometry_noise,
                            config,
                            step_index,
                        )?
                    }
                } else {
                    (Objective::zero(&trainer), Value::Null)
                };
                let (mom, analyzer, kl) = if config.gain_protected {
                    (Objective::zero(&trainer), None, 0.0)
                } else {
                    let (mom, batch, kl) =
                        momentary_objective(&trainer, &trace, &query, &mut noise)?;
                    (mom, Some(batch), kl)
                };
                let contributions = [&pop, &pers, &geo, &mom];
                let weights = [
                    1.0,
                    config.personalization_weight,
                    config.geometry_weight,
                    config.momentary_weight,
                ];
                let mut combined = Objective::zero(&trainer);
                for (term, weight) in contributions.into_iter().zip(weights) {
                    combined.value += weight * term.value;
                    combined.generator.add_scaled(&term.generator, weight);
                    axpy(&mut combined.centre, &term.centre, weight);
                }
                let geometry_protection = if config.balanced_prediction
                    && !config.gain_protected
                    && config.geometry_weight > 0.0
                {
                    let (applied, report) = protected_geometry(
                        &trainer,
                        &pop.generator,
                        &pers.generator,
                        &geo.generator,
                        config,
                    )?;
                    // Construct directly to avoid subtracting two large gradients.
                    combined.generator = ObjectiveGradient::zero(&trainer.generator);
                    combined.generator.add_scaled(&pop.generator, 1.0);
                    combined
                        .generator
                        .add_scaled(&pers.generator, config.personalization_weight);
                    combined
                        .generator
                        .add_scaled(&mom.generator, config.momentary_weight);
                    combined.generator.add_scaled(&applied, 1.0);
                    report
                } else {
                    Value::Null
                };
                let dots =
                    contributions.map(|a| contributions.map(|b| a.generator.dot(&b.generator)));
                let a_norm = analyzer
                    .as_ref()
                    .map_or(0.0, AnalyzerGradientBatch::parameter_gradient_norm);
                if !combined.value.is_finite()
                    || !a_norm.is_finite()
                    || dots.iter().flatten().any(|v| !v.is_finite())
                    || contributions
                        .iter()
                        .any(|o| !o.value.is_finite() || !l2(&o.centre).is_finite())
                {
                    return Err(HierarchicalTrainingError::NonFiniteUpdate);
                }
                if config.gain_protected {
                    combined.value = pop.value
                        + config.personalization_weight * gain.value
                        + config.geometry_weight * geo.value;
                    combined.centre.clone_from(&pop.centre);
                    if !combined.value.is_finite() {
                        return Err(HierarchicalTrainingError::NonFiniteUpdate);
                    }
                }
                let centre = offset_profile(
                    &trainer.generator,
                    trainer.blueprint.centre(),
                    &vec![1.0; combined.centre.len()],
                    &combined.centre,
                    -trainer.blueprint_learning_rate,
                )?;
                trainer.blueprint =
                    BehaviourBlueprint::new(centre, trainer.blueprint.prior_std().to_vec())?;
                let realized_protection = if config.gain_protected {
                    trainer.generator_adam.apply_gain_protected(
                        &mut trainer.generator,
                        [
                            &pop.generator,
                            &query_base.generator,
                            &pers.generator,
                            &gain.generator,
                            &geo.generator,
                        ],
                        [config.personalization_weight, config.geometry_weight],
                    )?
                } else {
                    trainer
                        .generator_adam
                        .apply_objective(&mut trainer.generator, combined.generator)?;
                    Value::Null
                };
                if let Some(mut analyzer) = analyzer {
                    analyzer.scale_gradient(config.momentary_weight);
                    trainer
                        .analyzer_adam
                        .apply_decision_batch(&mut trainer.analyzer, analyzer)?;
                }
                let new_predictions =
                    predictions(&probes, &trainer.generator, trainer.blueprint.centre())?;
                let change = mean_distance(&probes, &prior_predictions, &new_predictions);
                prior_predictions = new_predictions;
                metrics::line(
                    writer,
                    &json!({
                        "record": "step",
                        "epoch": epoch + 1, "optimizer_step": trainer.generator_adam.steps(),
                        "subject_id": episode.subject, "train_population_decisions": size,
                        "support_hands": episode.support.len(), "query_hands": episode.query.len(),
                        "query_decisions": query.len(), "objective": combined.value,
                        "population": pop.report(1.0),
                        "personalization": pers.report(config.personalization_weight),
                        "geometry": geo.report(config.geometry_weight),
                    "geometry_protection": geometry_protection,
                    "realized_protection": realized_protection,
                    "relative_personalization": config.gain_protected.then(|| gain.report(config.personalization_weight)),
                    "unadapted_query": (config.gain_protected && config.personalization_weight > 0.0).then(|| query_base.report(1.0)),
                        "inter_player_geometry": cross_geometry,
                        "momentary": mom.report(config.momentary_weight),
                        "momentary_conditional_kl": kl,
                        "weighted_analyzer_gradient_norm": config.momentary_weight * a_norm,
                        "generator_objective_order": ["population", "personalization", "geometry", "momentary"],
                        "generator_objective_gradient_dot_products": dots,
                        "blueprint_distribution_change": change.report(),
                        "seconds": batch_start.elapsed().as_secs_f64(),
                    }),
                )?;
                start_row = end;
            }
        }
        trainer.noise = noise;
        trainer.blueprint_epochs = config.epochs as u64;
        trainer.personalization_epochs =
            trainer.blueprint_epochs * u64::from(config.personalization_weight > 0.0);
        trainer.momentary_epochs = trainer.blueprint_epochs * u64::from(!config.gain_protected);
        trainer.adaptive_campaign = Some(AdaptiveCampaign {
            config: config.clone(),
            chronology: chronology.fingerprint.clone(),
        });
        metrics::line(
            writer,
            &json!({
                "record": "summary",
                "model_id": trainer.model_id()?,
                "epochs": trainer.completed_epochs(),
                "optimizer_steps": trainer.generator_adam.steps(),
                "seconds": start.elapsed().as_secs_f64(),
                "process_peak_rss_kib": metrics::peak_rss_kib()?,
            }),
        )?;
        *self = trainer;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn exact_fisher_eigendirections_diagonalize_joint_metric() {
        let trainer = trainer();
        let (obs, legal) = decision(2);
        let probes = vec![JointProbe::new(&obs, legal).unwrap()];
        let z = trainer.blueprint.centre();
        let std = trainer.blueprint.prior_std();
        let d = std.len();
        let directions = fisher_eigendirections(&trainer.generator, &probes, z, std).unwrap();
        assert_eq!(directions.len(), d);
        let pred = probes[0].prediction(&trainer.generator, z).unwrap();
        let mut parts = std::array::from_fn(|_| vec![vec![0.0; d]; d]);
        probes[0].accumulate_fisher(&trainer.generator, &pred, std, 1.0, &mut parts);
        let mut joint = parts[0].clone();
        for component in &parts[1..] {
            for (row, src) in joint.iter_mut().zip(component) {
                axpy(row, src, 1.0);
            }
        }
        let max = joint
            .iter()
            .flatten()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        for (i, u) in directions.iter().enumerate() {
            for (j, v) in directions.iter().enumerate() {
                let dot = u.iter().zip(v).map(|(a, b)| a * b).sum::<f64>();
                assert!((dot - f64::from(u8::from(i == j))).abs() < 1e-10);
                if i != j {
                    let bilinear = u
                        .iter()
                        .zip(&joint)
                        .map(|(a, row)| a * row.iter().zip(v).map(|(b, c)| b * c).sum::<f64>())
                        .sum::<f64>();
                    assert!(bilinear.abs() < 1e-10 * max);
                }
            }
        }
    }

    #[test]
    fn spectral_log_penalty_resolves_weak_directions_and_has_correct_gradient() {
        let target = 0.4;
        let q = [0.0001, 0.02, 0.2, 0.5];
        let loss = spectral_secant_loss(&q, target).unwrap();
        assert!(loss.isotropy_gradient[0] < 0.0);
        for i in 0..q.len() {
            let mut a = q;
            let mut b = q;
            a[i] += 1e-8;
            b[i] -= 1e-8;
            let a = spectral_secant_loss(&a, target).unwrap();
            let b = spectral_secant_loss(&b, target).unwrap();
            for (numeric, analytic) in [
                ((a.isotropy - b.isotropy) / 2e-8, loss.isotropy_gradient[i]),
                ((a.scale - b.scale) / 2e-8, loss.scale_gradient[i]),
            ] {
                assert!((numeric - analytic).abs() <= 1e-5 * (1.0 + analytic.abs()));
            }
        }
        let ideal = spectral_secant_loss(&[target; 4], target).unwrap();
        assert!(ideal.isotropy.abs() < 1e-12 && ideal.scale.abs() < 1e-12);
    }

    use super::super::tests::{decision, trainer};
    use super::*;
    use crate::behavioural::DenseLayer;

    #[test]
    fn geometry_gradient_cannot_override_prediction() {
        let trainer = trainer();
        let config = AdaptiveBlueprintConfig::from_value(&json!({
            "epochs": 1, "held_out_subject_ids": [], "personalization_weight": 0.5,
            "geometry_weight": 0.2, "momentary_weight": 0.1, "fisher_target": 0.4,
            "distortion_weight": 1.0, "inter_player_weight": 1.0,
            "geometry_epsilon": 0.05, "meta_epsilon": 0.002,
            "geometry_directions": 4, "probe_contexts": 1, "query_depths": [1],
            "geometry_seed": 41, "fisher_objective": "shape_scale_v1",
            "generator_objective": "balanced_action_projected_v1",
        }))
        .unwrap();
        assert_eq!(
            config.value()["generator_objective"],
            "balanced_action_projected_v1"
        );
        let (obs, legal) = decision(2);
        let (_, pop) = trainer
            .generator
            .objective_gradient(trainer.blueprint.centre(), &obs, legal)
            .unwrap();
        let mut geo = ObjectiveGradient::zero(&trainer.generator);
        geo.add_scaled(&pop, -100.0);
        let (applied, report) = protected_geometry(&trainer, &pop, &pop, &geo, &config).unwrap();
        let norm = pop.dot(&pop).sqrt();
        assert!(norm > 0.0);
        assert!(applied.dot(&applied).sqrt() < 1e-8 * norm);
        assert_eq!(report["predictive_span_rank"], 1);
    }

    #[test]
    fn split_fisher_loss_has_correct_derivatives_and_scale_invariance() {
        let q = [0.02, 0.04, 0.06, 0.10];
        let k = 0.05;
        let loss = directional_fisher_loss(&q, k, 32).unwrap();
        let scaled = directional_fisher_loss(&q.map(|v| v * 3.0), k, 32).unwrap();
        assert!((loss.isotropy - scaled.isotropy).abs() < 1e-12);
        assert!((loss.scale - scaled.scale).abs() > 0.1);
        for i in 0..q.len() {
            let mut plus = q;
            let mut minus = q;
            let h = 1e-7;
            plus[i] += h;
            minus[i] -= h;
            let a = directional_fisher_loss(&plus, k, 32).unwrap();
            let b = directional_fisher_loss(&minus, k, 32).unwrap();
            assert!(
                ((a.isotropy - b.isotropy) / (2.0 * h) - loss.isotropy_gradient[i]).abs() < 1e-5
            );
            assert!(((a.scale - b.scale) / (2.0 * h) - loss.scale_gradient[i]).abs() < 1e-5);
        }
        let ideal = directional_fisher_loss(&[k; 4], k, 32).unwrap();
        assert_eq!(ideal.isotropy, 0.0);
        assert_eq!(ideal.scale, 0.0);
        assert!(directional_fisher_loss(&[0.0; 4], k, 32).is_err());
        assert!(directional_fisher_loss(&[k], k, 32).is_err());
    }

    #[test]
    fn normalized_secant_has_finite_zero_target_and_correct_derivative() {
        let resolution = bounded_target(0.05, 0.05);
        assert!(secant_residual_scale(0.0, resolution).is_finite());
        for target in [0.0, resolution, 0.001, 0.1] {
            let scale = secant_residual_scale(target, resolution);
            let observed = target + resolution * 0.25;
            let delta = resolution * 1e-4;
            let loss = |x: f64| ((x - target) * scale).powi(2);
            let numerical = (loss(observed + delta) - loss(observed - delta)) / (2.0 * delta);
            let analytic = 2.0 * (observed - target) * scale.powi(2);
            assert!((numerical - analytic).abs() <= 1e-6 * analytic.abs());
            assert_eq!(loss(target), 0.0);
        }
    }

    #[test]
    fn meta_gradient_tracks_repeated_production_updates_in_z0_and_g() {
        let mut trainer = trainer();
        trainer.baseline_config = BaselineAdaptationConfig::isotropic(0.3, 0.18).unwrap();
        let support = [
            Hand {
                index: 1,
                rank: 1,
                sequence_indexes: vec![0, 1],
                decisions: vec![decision(2), decision(4)],
            },
            Hand {
                index: 2,
                rank: 2,
                sequence_indexes: vec![0],
                decisions: vec![decision(8)],
            },
        ];
        let held_out = [Hand {
            index: 3,
            rank: 3,
            sequence_indexes: vec![0],
            decisions: vec![decision(3)],
        }];
        let episode = Episode {
            subject: 42,
            support: &support,
            query: &held_out,
        };
        let query = held_out[0].decisions.iter().collect::<Vec<_>>();
        let config = AdaptiveBlueprintConfig::from_value(&json!({
            "epochs": 1, "held_out_subject_ids": [], "personalization_weight": 1.0,
            "geometry_weight": 0.0, "momentary_weight": 1.0, "fisher_target": 0.05,
            "distortion_weight": 1.0, "inter_player_weight": 1.0, "geometry_epsilon": 0.05, "meta_epsilon": 0.002,
            "geometry_directions": 1, "probe_contexts": 1, "query_depths": [1, 2],
            "geometry_seed": 41,
        })).unwrap();
        let trace = EpisodeTrace::run(&trainer, &support).unwrap();
        let analytic =
            personalization_objective(&trainer, &episode, &trace, &query, &config, None).unwrap();
        let score = |t: &HierarchicalTrainer| {
            let trace = EpisodeTrace::run(t, &support).unwrap();
            [1, 2]
                .into_iter()
                .map(|i| {
                    t.generator
                        .score_observation_encoded(
                            trace.states[i].baseline().profile(),
                            &query[0].0,
                            &query[0].1,
                        )
                        .unwrap()
                        .total
                })
                .sum::<f64>()
                / 2.0
        };
        let epsilon = 0.002_f32;
        let shift_z0 = |delta| {
            let mut t = trainer.clone();
            let mut z = t.blueprint.centre().as_slice().to_vec();
            z[0] += delta;
            let centre = t.generator.latent_config().profile(z).unwrap();
            t.blueprint =
                BehaviourBlueprint::new(centre, t.blueprint.prior_std().to_vec()).unwrap();
            score(&t)
        };
        let finite_z0 = (shift_z0(epsilon) - shift_z0(-epsilon)) / f64::from(2.0 * epsilon);
        assert!(
            (analytic.centre[0] - finite_z0).abs() < 0.002,
            "{finite_z0} vs {}",
            analytic.centre[0]
        );

        let shift_action = |delta| {
            let mut t = trainer.clone();
            let mut p = t.generator.parameters().clone();
            let mut bias = p.action.biases().to_vec();
            bias[1] += delta;
            p.action = DenseLayer::new(
                p.action.input_width(),
                p.action.output_width(),
                p.action.weights().to_vec(),
                bias,
            )
            .unwrap();
            t.generator = NeuralBehaviourGenerator::new(t.generator.latent_config(), p).unwrap();
            score(&t)
        };
        let finite_g = (shift_action(epsilon) - shift_action(-epsilon)) / f64::from(2.0 * epsilon);
        let analytic_g = analytic.generator.action_bias(1);
        assert!(
            (analytic_g - finite_g).abs() < 0.002,
            "{finite_g} vs {analytic_g}"
        );
    }

    #[test]
    fn balanced_meta_gradient_tracks_repeated_production_updates_in_z0_and_g() {
        let mut trainer = trainer();
        trainer.baseline_config = BaselineAdaptationConfig::isotropic(0.3, 0.18).unwrap();
        let support = [
            Hand {
                index: 1,
                rank: 1,
                sequence_indexes: vec![0, 1],
                decisions: vec![decision(2), decision(4)],
            },
            Hand {
                index: 2,
                rank: 2,
                sequence_indexes: vec![0],
                decisions: vec![decision(8)],
            },
        ];
        let held_out = [Hand {
            index: 3,
            rank: 3,
            sequence_indexes: vec![0],
            decisions: vec![decision(3)],
        }];
        let episode = Episode {
            subject: 42,
            support: &support,
            query: &held_out,
        };
        let query = held_out[0].decisions.iter().collect::<Vec<_>>();
        let config = AdaptiveBlueprintConfig::from_value(&json!({
            "epochs": 1, "held_out_subject_ids": [], "personalization_weight": 1.0,
            "geometry_weight": 0.0, "momentary_weight": 1.0, "fisher_target": 0.05,
            "distortion_weight": 1.0, "inter_player_weight": 1.0, "geometry_epsilon": 0.05, "meta_epsilon": 0.002,
            "geometry_directions": 1, "probe_contexts": 1, "query_depths": [1, 2],
            "geometry_seed": 41,
        })).unwrap();
        let weights = [0.8, 1.0, 0.6, 2.0, 3.0];
        let trace = EpisodeTrace::run(&trainer, &support).unwrap();
        let analytic =
            personalization_objective(&trainer, &episode, &trace, &query, &config, Some(&weights))
                .unwrap();
        let score = |t: &HierarchicalTrainer| {
            let trace = EpisodeTrace::run(t, &support).unwrap();
            [1, 2]
                .into_iter()
                .map(|i| {
                    let profile = trace.states[i].baseline().profile();
                    t.generator
                        .score_observation_encoded(profile, &query[0].0, &query[0].1)
                        .unwrap()
                        .total
                        + t.generator
                            .balanced_action_objective(
                                profile,
                                &query[0].0,
                                query[0].1,
                                &weights,
                                false,
                            )
                            .unwrap()
                            .0
                })
                .sum::<f64>()
                / 2.0
        };
        let epsilon = 0.002_f32;
        let shift_z0 = |delta| {
            let mut t = trainer.clone();
            let mut z = t.blueprint.centre().as_slice().to_vec();
            z[0] += delta;
            let centre = t.generator.latent_config().profile(z).unwrap();
            t.blueprint =
                BehaviourBlueprint::new(centre, t.blueprint.prior_std().to_vec()).unwrap();
            score(&t)
        };
        let finite_z0 = (shift_z0(epsilon) - shift_z0(-epsilon)) / f64::from(2.0 * epsilon);
        assert!(
            (analytic.centre[0] - finite_z0).abs() < 0.002,
            "{finite_z0} vs {}",
            analytic.centre[0]
        );

        let shift_action = |delta| {
            let mut t = trainer.clone();
            let mut p = t.generator.parameters().clone();
            let mut bias = p.action.biases().to_vec();
            bias[1] += delta;
            p.action = DenseLayer::new(
                p.action.input_width(),
                p.action.output_width(),
                p.action.weights().to_vec(),
                bias,
            )
            .unwrap();
            t.generator = NeuralBehaviourGenerator::new(t.generator.latent_config(), p).unwrap();
            score(&t)
        };
        let finite_g = (shift_action(epsilon) - shift_action(-epsilon)) / f64::from(2.0 * epsilon);
        let analytic_g = analytic.generator.action_bias(1);
        assert!(
            (analytic_g - finite_g).abs() < 0.002,
            "{finite_g} vs {analytic_g}"
        );
    }

    #[test]
    fn relative_meta_gradient_tracks_repeated_production_updates_in_z0_and_g() {
        let mut trainer = trainer();
        trainer.baseline_config = BaselineAdaptationConfig::isotropic(0.3, 0.18).unwrap();
        let support = [
            Hand {
                index: 1,
                rank: 1,
                sequence_indexes: vec![0, 1],
                decisions: vec![decision(2), decision(4)],
            },
            Hand {
                index: 2,
                rank: 2,
                sequence_indexes: vec![0],
                decisions: vec![decision(8)],
            },
        ];
        let held_out = [Hand {
            index: 3,
            rank: 3,
            sequence_indexes: vec![0],
            decisions: vec![decision(3)],
        }];
        let episode = Episode {
            subject: 42,
            support: &support,
            query: &held_out,
        };
        let query = held_out[0].decisions.iter().collect::<Vec<_>>();
        let config = AdaptiveBlueprintConfig::from_value(&json!({
            "epochs": 1, "held_out_subject_ids": [], "personalization_weight": 1.0,
            "geometry_weight": 0.0, "momentary_weight": 0.0, "fisher_target": 0.05,
            "distortion_weight": 1.0, "inter_player_weight": 1.0, "geometry_epsilon": 0.05, "meta_epsilon": 0.002,
            "geometry_directions": 2, "probe_contexts": 1, "query_depths": [1, 2],
            "geometry_seed": 41, "generator_objective": "gain_protected_v2", "fisher_objective": "shape_scale_v1",
        })).unwrap();
        let campaign = AdaptiveCampaign {
            config: config.clone(),
            chronology: "00000000000000000000000000000000".into(),
        };
        assert!(campaign.matches_epochs((1, 1, 0)));
        assert!(!campaign.matches_epochs((1, 1, 1)));
        assert!(campaign.matches_optimizer_steps(3, 0));
        assert!(!campaign.matches_optimizer_steps(3, 3));
        let weights = [0.8, 1.0, 0.6, 2.0, 3.0];
        let trace = EpisodeTrace::run(&trainer, &support).unwrap();
        let analytic =
            personalization_objective(&trainer, &episode, &trace, &query, &config, Some(&weights))
                .unwrap();
        let base = population_objective(&trainer, &query, Some(&weights), true).unwrap();
        let analytic = relative_objective(&trainer, &analytic, &base);
        let score = |t: &HierarchicalTrainer| {
            let trace = EpisodeTrace::run(t, &support).unwrap();
            [1, 2]
                .into_iter()
                .map(|i| {
                    let profile = trace.states[i].baseline().profile();
                    t.generator
                        .score_observation_encoded(profile, &query[0].0, &query[0].1)
                        .unwrap()
                        .total
                        + t.generator
                            .balanced_action_objective(
                                profile,
                                &query[0].0,
                                query[0].1,
                                &weights,
                                true,
                            )
                            .unwrap()
                            .0
                })
                .sum::<f64>()
                / 2.0
                - population_objective(t, &query, Some(&weights), true)
                    .unwrap()
                    .value
        };
        let epsilon = 0.002_f32;
        let shift_z0 = |delta| {
            let mut t = trainer.clone();
            let mut z = t.blueprint.centre().as_slice().to_vec();
            z[0] += delta;
            let centre = t.generator.latent_config().profile(z).unwrap();
            t.blueprint =
                BehaviourBlueprint::new(centre, t.blueprint.prior_std().to_vec()).unwrap();
            score(&t)
        };
        let finite_z0 = (shift_z0(epsilon) - shift_z0(-epsilon)) / f64::from(2.0 * epsilon);
        assert!(
            (analytic.centre[0] - finite_z0).abs() < 0.002,
            "{finite_z0} vs {}",
            analytic.centre[0]
        );

        let shift_action = |delta| {
            let mut t = trainer.clone();
            let mut p = t.generator.parameters().clone();
            let mut bias = p.action.biases().to_vec();
            bias[1] += delta;
            p.action = DenseLayer::new(
                p.action.input_width(),
                p.action.output_width(),
                p.action.weights().to_vec(),
                bias,
            )
            .unwrap();
            t.generator = NeuralBehaviourGenerator::new(t.generator.latent_config(), p).unwrap();
            score(&t)
        };
        let finite_g = (shift_action(epsilon) - shift_action(-epsilon)) / f64::from(2.0 * epsilon);
        let analytic_g = analytic.generator.action_bias(1);
        assert!(
            (analytic_g - finite_g).abs() < 0.002,
            "{finite_g} vs {analytic_g}"
        );
    }
}
