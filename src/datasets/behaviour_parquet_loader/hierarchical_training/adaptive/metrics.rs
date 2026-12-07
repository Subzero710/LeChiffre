use super::*;
use crate::behavioural::{ActionKind, gradient_components};

use replay::{ReplaySelection, panel_name};

pub(super) fn peak_rss_kib() -> Result<u64, HierarchicalTrainingError> {
    let status = fs::read_to_string("/proc/self/status")?;
    status
        .lines()
        .find_map(|line| {
            line.strip_prefix("VmHWM:")
                .and_then(|value| value.trim().strip_suffix(" kB"))
                .and_then(|value| value.trim().parse().ok())
        })
        .ok_or_else(|| {
            HierarchicalTrainingError::InvalidAdaptiveCampaign(
                "Linux peak process RSS (VmHWM) unavailable".into(),
            )
        })
}

#[derive(Clone, Copy, Default)]
pub(super) struct Scores {
    decisions: usize,
    wagers: usize,
    nll: [f64; 4],
    confusion: [[u64; ACTION_COUNT]; ACTION_COUNT],
    corrected: u64,
    new_errors: u64,
}

impl Scores {
    pub(super) fn measure(
        model: &NeuralBehaviourGenerator,
        profile: &BehaviourProfile,
        query: &[&Decision],
        reference: &[usize],
    ) -> Result<(Self, Vec<usize>), HierarchicalTrainingError> {
        let mut total = Self::default();
        let mut predictions = Vec::with_capacity(query.len());
        for (i, &(obs, legal)) in query.iter().enumerate() {
            let (loss, probabilities) =
                model.score_observation_with_probabilities_encoded(profile, obs, legal)?;
            let target = usize::from(action_id(obs.observed.kind));
            let prediction = predicted_action(&probabilities);
            predictions.push(prediction);
            total.confusion[target][prediction] += 1;
            total.decisions += 1;
            total.wagers += usize::from(matches!(
                obs.observed.kind,
                ActionKind::Bet | ActionKind::Raise
            ));
            for (sum, v) in
                total
                    .nll
                    .iter_mut()
                    .zip([loss.action, loss.sizing, loss.timing, loss.total])
            {
                *sum += v;
            }
            if !reference.is_empty() {
                total.corrected += u64::from(reference[i] != target && prediction == target);
                total.new_errors += u64::from(reference[i] == target && prediction != target);
            }
        }
        if total.decisions == 0 {
            return Err(HierarchicalTrainingError::EmptyValidation);
        }
        if total.nll.iter().any(|v| !v.is_finite()) {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        Ok((total, predictions))
    }

    pub(super) fn add(&mut self, other: Self) {
        self.decisions += other.decisions;
        self.wagers += other.wagers;
        self.corrected += other.corrected;
        self.new_errors += other.new_errors;
        for (a, b) in self.nll.iter_mut().zip(other.nll) {
            *a += b;
        }
        for (a, b) in self.confusion.iter_mut().zip(other.confusion) {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
        }
    }

    pub(super) fn accuracy(self) -> f64 {
        let correct: u64 = self.confusion.iter().enumerate().map(|(i, r)| r[i]).sum();
        correct as f64 / self.decisions as f64
    }

    pub(super) fn joint(self) -> f64 {
        self.nll[3] / self.decisions as f64
    }

    pub(super) fn changes(self, previous: Self) -> Value {
        json!({
            "accuracy_gain": self.accuracy() - previous.accuracy(),
            "joint_nll_reduction": previous.joint() - self.joint(),
        })
    }

    pub(super) fn sum_value(self) -> Value {
        let correct: u64 = self.confusion.iter().enumerate().map(|(i, r)| r[i]).sum();
        json!({
            "decisions": self.decisions,
            "wager_decisions": self.wagers,
            "correct": correct,
            "accuracy": self.accuracy(),
            "nll_action_sum": self.nll[0],
            "nll_sizing_sum": self.nll[1],
            "nll_timing_sum": self.nll[2],
            "nll_joint_sum": self.nll[3],
            "confusion_target_by_prediction": self.confusion,
            "corrected_vs_z0": self.corrected,
            "new_errors_vs_z0": self.new_errors,
        })
    }

    pub(super) fn value(self) -> Value {
        let div = self.decisions as f64;
        json!({
            "accuracy": self.accuracy(),
            "decisions": self.decisions,
            "wager_decisions": self.wagers,
            "action_nll": self.nll[0] / div,
            "sizing_nll_given_wager": (self.wagers > 0).then(|| self.nll[1] / self.wagers as f64),
            "timing_nll_log1p_ms": self.nll[2] / div,
            "joint_nll": self.joint(),
            "confusion_target_by_prediction": self.confusion,
            "corrected_vs_z0": self.corrected,
            "new_errors_vs_z0": self.new_errors,
        })
    }
}

#[derive(Default)]
struct MomentaryMetrics {
    prior: Scores,
    posterior_sum: f64,
    kl_sum: f64,
}

impl MomentaryMetrics {
    fn record(&mut self, target: ActionKind, score: MomentaryScore, reference: usize) {
        self.prior.decisions += 1;
        self.prior.wagers += usize::from(matches!(target, ActionKind::Bet | ActionKind::Raise));
        let target = usize::from(action_id(target));
        let prediction = predicted_action(&score.probabilities);
        self.prior.confusion[target][prediction] += 1;
        self.prior.corrected += u64::from(reference != target && prediction == target);
        self.prior.new_errors += u64::from(reference == target && prediction != target);
        for (sum, loss) in self.prior.nll.iter_mut().zip([
            score.prior.action,
            score.prior.sizing,
            score.prior.timing,
            score.prior.total,
        ]) {
            *sum += loss;
        }
        self.posterior_sum += score.posterior_nll;
        self.kl_sum += score.kl;
    }

    fn add(&mut self, other: &Self) {
        self.prior.add(other.prior);
        self.posterior_sum += other.posterior_sum;
        self.kl_sum += other.kl_sum;
    }

    fn value(&self) -> Value {
        let n = self.prior.decisions as f64;
        json!({
            "prior_predictive": self.prior.value(),
            "posterior_reconstruction_nll": self.posterior_sum / n,
            "conditional_kl": self.kl_sum / n,
        })
    }
}

type Matrix = Vec<Vec<f64>>;
type Fisher = [Matrix; 3];

fn fisher_zero(dim: usize) -> Fisher {
    std::array::from_fn(|_| vec![vec![0.0; dim]; dim])
}

fn add_fisher(total: &mut Fisher, other: &Fisher, scale: f64) {
    for (a, b) in total.iter_mut().zip(other) {
        for (row, other_row) in a.iter_mut().zip(b) {
            axpy(row, other_row, scale);
        }
    }
}

pub(super) fn fisher_spectrum(matrix: &Matrix) -> Result<Value, HierarchicalTrainingError> {
    let mut scale = 0.0_f64;
    for &x in matrix.iter().flatten() {
        if !x.is_finite() {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        scale = scale.max(x.abs());
    }
    let mut spectrum = if scale > 0.0 {
        let normalized = matrix
            .iter()
            .map(|r| r.iter().map(|x| x / scale).collect())
            .collect();
        symmetric_eigensystem(normalized)?.0
    } else {
        // The exact zero matrix has a known spectrum and no anisotropy ratio.
        vec![0.0; matrix.len()]
    };
    // Only reject material negative values. Keep raw eigenvalues in the
    // export and expose the numerical rank tolerance used for derived ratios.
    let tolerance = 64.0 * f64::EPSILON * matrix.len() as f64;
    if spectrum.iter().any(|&x| x < -tolerance || !x.is_finite()) {
        return Err(HierarchicalTrainingError::InvalidFisherGeometry(
            "Fisher is not positive semidefinite",
        ));
    }
    spectrum.sort_by(f64::total_cmp);
    let low = spectrum[0];
    let high = spectrum[spectrum.len() - 1];
    let trace = spectrum.iter().sum::<f64>();
    let square_sum = spectrum.iter().map(|x| x * x).sum::<f64>();
    let rank = spectrum.iter().filter(|&&x| x > tolerance).count();
    Ok(json!({
        "eigenvalues_ascending": spectrum.iter().map(|x| x * scale).collect::<Vec<_>>(),
        "rank_tolerance": tolerance * scale,
        "numerical_rank": rank,
        "minimum_sensitivity": (low * scale).max(0.0).sqrt(),
        "maximum_sensitivity": (high * scale).max(0.0).sqrt(),
        "anisotropy_max_over_min": (low > tolerance).then(|| high / low),
        "effective_dimension_participation_ratio": (square_sum > 0.0).then(|| trace.powi(2) / square_sum),
    }))
}

fn fisher_value(fisher: &Fisher, k: f64) -> Result<Value, HierarchicalTrainingError> {
    let mut joint = fisher[0].clone();
    for component in &fisher[1..] {
        for (row, src) in joint.iter_mut().zip(component) {
            axpy(row, src, 1.0);
        }
    }
    let mut squared_error = 0.0;
    for (i, row) in joint.iter().enumerate() {
        for (j, &element) in row.iter().enumerate() {
            let difference = element / k - f64::from(u8::from(i == j));
            squared_error += difference.powi(2);
        }
    }
    if !squared_error.is_finite() {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    Ok(json!({
        "action": fisher_spectrum(&fisher[0])?,
        "sizing_given_action": fisher_spectrum(&fisher[1])?,
        "timing_given_action_and_sizing": fisher_spectrum(&fisher[2])?,
        "joint": fisher_spectrum(&joint)?,
        "relative_joint_frobenius_error": (squared_error / joint.len() as f64).sqrt(),
    }))
}

#[derive(Default)]
struct Distortion {
    count: u64,
    latent_mean: f64,
    behavior_mean: f64,
    latent_variance_sum: f64,
    behavior_variance_sum: f64,
    covariance_sum: f64,
    error_sum_squared: f64,
}

impl Distortion {
    fn record(&mut self, latent: f64, dist: JointDistance, k: f64) -> Value {
        let squared = dist.squared();
        let behavior = squared.sqrt();
        let target = bounded_target(latent, k);
        let error = behavior - target.sqrt();
        self.count += 1;
        let dx = latent - self.latent_mean;
        let dy = behavior - self.behavior_mean;
        self.latent_mean += dx / self.count as f64;
        self.behavior_mean += dy / self.count as f64;
        self.latent_variance_sum += dx * (latent - self.latent_mean);
        self.behavior_variance_sum += dy * (behavior - self.behavior_mean);
        self.covariance_sum += dx * (behavior - self.behavior_mean);
        self.error_sum_squared += error * error;
        json!({
            "latent_distance_prior_units": latent,
            "behavioral_distance": dist.report(),
            "target_squared_hellinger": target,
            "hellinger_distortion": error,
        })
    }

    fn value(&self) -> Value {
        let variance = self.latent_variance_sum * self.behavior_variance_sum;
        json!({
            "pairs": self.count,
            "pearson_latent_vs_hellinger": (variance > 0.0)
                .then(|| self.covariance_sum / variance.sqrt()),
            "rms_hellinger_distortion": (self.count > 0)
                .then(|| (self.error_sum_squared / self.count as f64).sqrt()),
        })
    }
}

struct GlobalPanel {
    fisher: Fisher,
    behavior: [f64; 3],
}

impl GlobalPanel {
    fn new(dim: usize) -> Self {
        Self {
            fisher: fisher_zero(dim),
            behavior: [0.0; 3],
        }
    }

    fn add(&mut self, step: &PanelStep, average: f64) {
        add_fisher(&mut self.fisher, &step.fisher, average);
        axpy(&mut self.behavior, &step.behavior, average);
    }

    fn value(&self, k: f64) -> Result<Value, HierarchicalTrainingError> {
        let [step, net, path_length] = self.behavior;
        Ok(json!({
            "mean_behavior_step": step, "mean_behavior_net": net, "mean_behavior_path_length": path_length,
            "predictive_fisher": fisher_value(&self.fisher, k)?,
        }))
    }
}

struct GlobalPrefix {
    scores: Scores,
    geometry: [GlobalPanel; 2],
    component_gradients: [Vec<f64>; 3],
    component_norms: [f64; 3],
    latent: Vec<f64>,
    precision: Vec<f64>,
    uncertainty: Vec<f64>,
    latent_motion: [f64; 3],
    adapt_seconds: f64,
    limited: usize,
}

impl GlobalPrefix {
    fn new(dim: usize) -> Self {
        Self {
            scores: Scores::default(),
            geometry: std::array::from_fn(|_| GlobalPanel::new(dim)),
            component_gradients: std::array::from_fn(|_| vec![0.0; dim]),
            component_norms: [0.0; 3],
            latent: vec![0.0; dim],
            precision: vec![0.0; dim],
            uncertainty: vec![0.0; dim],
            latent_motion: [0.0; 3],
            adapt_seconds: 0.0,
            limited: 0,
        }
    }
}

struct PanelStep {
    fisher: Fisher,
    behavior: [f64; 3],
    report: Value,
}

struct PanelTrajectory<'a> {
    probes: &'a [JointProbe],
    origin: &'a [JointPrediction],
    previous: Vec<JointPrediction>,
    path_length: f64,
}

impl<'a> PanelTrajectory<'a> {
    fn new(
        model: &NeuralBehaviourGenerator,
        centre: &BehaviourProfile,
        probes: &'a [JointProbe],
        origin: &'a [JointPrediction],
    ) -> Result<Self, HierarchicalTrainingError> {
        Ok(Self {
            probes,
            origin,
            previous: predictions(probes, model, centre)?,
            path_length: 0.0,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn measure(
        &mut self,
        trainer: &HierarchicalTrainer,
        profile: &BehaviourProfile,
        used_hands: usize,
        latent_step: f64,
        latent_net: f64,
        k: f64,
        distortion: &mut Distortion,
        export_distribution: bool,
    ) -> Result<PanelStep, HierarchicalTrainingError> {
        let current = predictions(self.probes, &trainer.generator, profile)?;
        let joint_step = mean_distance(self.probes, &self.previous, &current);
        let joint_net = mean_distance(self.probes, self.origin, &current);
        if used_hands == 0 && (joint_step.squared() != 0.0 || joint_net.squared() != 0.0) {
            return Err(HierarchicalTrainingError::InvalidAdaptiveCampaign(
                "initial Z1 panel predictions differ from Z0".into(),
            ));
        }
        let step = joint_step.squared().sqrt();
        let net = joint_net.squared().sqrt();
        self.path_length += step;
        let mut fisher = fisher_zero(profile.dimension());
        let std = trainer.blueprint.prior_std();
        for (probe, policy) in self.probes.iter().zip(&current) {
            probe.accumulate_fisher(
                &trainer.generator,
                policy,
                std,
                1.0 / self.probes.len() as f64,
                &mut fisher,
            );
        }
        let mut report = json!({
            "behavior_step": joint_step.report(), "behavior_net": joint_net.report(),
            "behavior_path_length": self.path_length,
            "net_hellinger_distortion": net - bounded_target(latent_net, k).sqrt(),
            "step_distortion": (used_hands > 0).then(|| distortion.record(latent_step, joint_step, k)),
            "predictive_fisher": fisher_value(&fisher, k)?,
        });
        if export_distribution {
            report["joint_distributions"] = json!(
                self.probes
                    .iter()
                    .zip(&current)
                    .map(|(probe, policy)| probe.distribution(policy))
                    .collect::<Vec<_>>()
            );
        }
        self.previous = current;
        Ok(PanelStep {
            fisher,
            behavior: [step, net, self.path_length],
            report,
        })
    }

    fn convergence(
        &self,
        trainer: &HierarchicalTrainer,
        history: &[BehaviourProfile],
        final_profile: &BehaviourProfile,
        k: f64,
    ) -> Result<Value, HierarchicalTrainingError> {
        let mut to_final = Vec::with_capacity(history.len());
        let mut distortion = Distortion::default();
        for earlier in history {
            let current = predictions(self.probes, &trainer.generator, earlier)?;
            to_final.push(distortion.record(
                latent_distance(earlier, final_profile, trainer.blueprint.prior_std()),
                mean_distance(self.probes, &current, &self.previous),
                k,
            ));
        }
        Ok(json!({
            "distance_to_final_by_prefix": to_final,
            "distortion_to_final": distortion.value(),
        }))
    }
}

fn hand_gradients(
    trainer: &HierarchicalTrainer,
    profile: &BehaviourProfile,
    hand: &Hand,
) -> Result<[Vec<f64>; 3], HierarchicalTrainingError> {
    let dim = profile.dimension();
    let mut gradients = std::array::from_fn(|_| vec![0.0; dim]);
    for (obs, legal) in &hand.decisions {
        for (g, d) in gradients.iter_mut().zip(
            trainer
                .generator
                .diagnostic_component_gradients(profile, obs, legal)?,
        ) {
            for ((v, d), &s) in g.iter_mut().zip(d).zip(trainer.blueprint.prior_std()) {
                *v += d * f64::from(s) / hand.decisions.len() as f64;
            }
        }
    }
    if gradients.iter().flatten().any(|g| !g.is_finite()) {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    Ok(gradients)
}

pub(super) fn line(
    writer: &mut impl Write,
    value: &Value,
) -> Result<(), HierarchicalTrainingError> {
    serde_json::to_writer(&mut *writer, value)?;
    writer.write_all(b"\n")?;
    Ok(())
}

impl HierarchicalTrainer {
    /// Score fixed prefixes of Train support on the explicit common replay selection.
    #[allow(clippy::too_many_arguments)]
    pub fn write_adaptive_replay<P: ExactLegalityProvider, W: Write>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        chronology: &VerifiedHandChronology,
        config: &AdaptiveBlueprintConfig,
        replay: &AdaptiveReplayConfig,
        provider: &mut P,
        writer: &mut W,
    ) -> Result<(), HierarchicalTrainingError> {
        let start = Instant::now();
        let bad = HierarchicalTrainingError::InvalidAdaptiveCampaign;
        if replay.historical() && !self.is_adaptive_blueprint() {
            return Err(bad(
                "V13 B100 has no certified exclusion of historical query hands".into(),
            ));
        }
        self.check_replay_model(dataset, partitions, chronology, config)?;
        let plan =
            ReplaySelection::prepare(dataset, partitions, chronology, config, replay, provider)?;
        let adapter = PlayerBaselineAdapter::new(self.blueprint.clone(), self.baseline_config)?;
        let dim = self.blueprint.centre().dimension();
        let std = self.blueprint.prior_std();
        let z0 = self.blueprint.centre();
        let k = config.fisher_target;
        let train_probes = &plan.panels[0].probes;
        let heldout_probes = &plan.panels[1].probes;
        let train_origin = predictions(train_probes, &self.generator, z0)?;
        let heldout_origin = predictions(heldout_probes, &self.generator, z0)?;
        let reference_id = self.model_id()?;
        line(
            writer,
            &json!({
                "record": "header",
                "format": "lechiffre.behavioural.adaptive-replay.v2",
                "checkpoint": reference_id,
                "epochs": self.completed_epochs(),
                "declared_training_subject_ids": self.training_subjects(),
                "cohort_training_exposure": plan.model_exposure(self),
                "selection_fingerprint": plan.fingerprint,
                "selection": plan.report,
                "adaptation": adaptation_description(self.baseline_config, dim),
                "z2_prior_samples": (self.is_adaptive_blueprint() && self.momentary_epochs > 0).then_some(Z2_PRIOR_MARGINAL_SAMPLES),
                "fisher_target": k,
                "action_id_order": ["fold", "check", "call", "bet", "raise"],
                "units": {"timing": "normal_density_in_log1p_ms", "latent_distance": "prior_std_units"},
            }),
        )?;
        let mut global = (0..=plan.max_prefix)
            .map(|_| GlobalPrefix::new(dim))
            .collect::<Vec<_>>();
        let mut final_profiles = Vec::new();
        let mut total_momentary = MomentaryMetrics::default();
        let mut noise = NoiseStream::new(VALIDATION_NOISE_SEED)?;
        let mut trajectory_distortion = std::array::from_fn::<_, 2, _>(|_| Distortion::default());
        let average = 1.0 / plan.subjects.len() as f64;
        for subject in &plan.subjects {
            let id = subject.id;
            let subject_start = Instant::now();
            let query = subject
                .query
                .iter()
                .flat_map(|h| &h.decisions)
                .collect::<Vec<_>>();
            let (reference, reference_predictions) =
                Scores::measure(&self.generator, z0, &query, &[])?;
            let mut previous_score = reference;
            let mut state = adapter.initialize_player();
            let mut profile_trajectory = Vec::with_capacity(plan.max_prefix + 1);
            let mut panels = [
                PanelTrajectory::new(&self.generator, z0, train_probes, &train_origin)?,
                PanelTrajectory::new(&self.generator, z0, heldout_probes, &heldout_origin)?,
            ];
            let mut latent_path = 0.0;
            let mut limited_count = 0;
            for (n, global) in global.iter_mut().enumerate() {
                let prefix_start = Instant::now();
                let prior = state.baseline().profile().clone();
                let (hand_index, prequential, components, limited, adapt_seconds) = if n == 0 {
                    (None, None, None, None, 0.0)
                } else {
                    let hand = &subject.support[n - 1];
                    let rows = hand.decisions.iter().collect::<Vec<_>>();
                    let (prequential, _) = Scores::measure(&self.generator, &prior, &rows, &[])?;
                    let components = hand_gradients(self, &prior, hand)?;
                    let instant = Instant::now();
                    let step = adapter.adapt_hand(
                        &mut state,
                        &self.generator,
                        hand.rank,
                        &hand.decisions,
                    )?;
                    let seconds = instant.elapsed().as_secs_f64();
                    limited_count += usize::from(step.step_limited);
                    global.limited += usize::from(step.step_limited);
                    (
                        Some(hand.index),
                        Some(prequential.value()),
                        Some(components),
                        Some(step.step_limited),
                        seconds,
                    )
                };
                let profile = state.baseline().profile();
                let latent_step = latent_distance(&prior, profile, std);
                let latent_net = latent_distance(z0, profile, std);
                latent_path += latent_step;
                let (score, _) =
                    Scores::measure(&self.generator, profile, &query, &reference_predictions)?;
                if n == 0
                    && (profile != z0
                        || score.nll != reference.nll
                        || score.confusion != reference.confusion)
                {
                    return Err(bad("initial Z1 query predictions differ from Z0".into()));
                }
                let mut geometry = serde_json::Map::new();
                for (i, panel) in panels.iter_mut().enumerate() {
                    let step = panel.measure(
                        self,
                        profile,
                        n,
                        latent_step,
                        latent_net,
                        k,
                        &mut trajectory_distortion[i],
                        i == 0,
                    )?;
                    global.geometry[i].add(&step, average);
                    geometry.insert(panel_name(i).into(), step.report);
                }
                line(
                    writer,
                    &json!({
                        "record": "subject_prefix", "subject_id": id, "observed_hands": n,
                        "last_support_hand_index": hand_index, "observed_decisions": state.observed_decisions(),
                        "prequential_on_new_hand": prequential,
                        "query": score.value(), "query_gain_over_previous_prefix": score.changes(previous_score),
                        "z1": profile.as_slice(),
                        "precision": state.precision(), "uncertainty_std": state.baseline().uncertainty_std(),
                        "latent_step": latent_step, "latent_net": latent_net, "latent_path_length": latent_path,
                        "geometry": geometry,
                        "step_limited": limited, "limited_count": limited_count,
                        "limit_frequency": (n > 0).then(|| limited_count as f64 / n as f64),
                        "observed_gradient_components": components.as_ref().map(gradient_components),
                        "adapt_seconds": adapt_seconds, "prefix_seconds": prefix_start.elapsed().as_secs_f64(),
                    }),
                )?;
                global.scores.add(score);
                global.adapt_seconds += average * adapt_seconds;
                axpy(&mut global.precision, state.precision(), average);
                for (mean, &z) in global.latent.iter_mut().zip(profile.as_slice()) {
                    *mean += average * f64::from(z);
                }
                for (s, &v) in global
                    .uncertainty
                    .iter_mut()
                    .zip(state.baseline().uncertainty_std())
                {
                    *s += average * f64::from(v);
                }
                axpy(
                    &mut global.latent_motion,
                    &[latent_step, latent_net, latent_path],
                    average,
                );
                if let Some(components) = components {
                    for ((mean, norm), g) in global
                        .component_gradients
                        .iter_mut()
                        .zip(&mut global.component_norms)
                        .zip(components)
                    {
                        axpy(mean, &g, average);
                        *norm += average * l2(&g);
                    }
                }
                profile_trajectory.push(profile.clone());
                previous_score = score;
            }
            let final_profile = state.baseline().profile();
            line(
                writer,
                &json!({
                    "record": "subject_convergence", "subject_id": id,
                    "geometry": {
                        "train_reference": panels[0].convergence(self, &profile_trajectory, final_profile, k)?,
                        "heldout": panels[1].convergence(self, &profile_trajectory, final_profile, k)?,
                    },
                    "seconds": subject_start.elapsed().as_secs_f64(),
                    "process_peak_rss_kib_at_subject": peak_rss_kib()?,
                }),
            )?;
            if self.is_adaptive_blueprint() && self.momentary_epochs > 0 {
                let mut momentary = MomentaryMetrics::default();
                for (&(obs, legal), &reference) in query.iter().zip(&reference_predictions) {
                    let score =
                        self.score_momentary_decision(state.baseline(), obs, legal, &mut noise)?;
                    momentary.record(obs.observed.kind, score, reference);
                }
                line(
                    writer,
                    &json!({
                        "record": "subject_z2_final", "subject_id": id, "observed_hands": plan.max_prefix,
                        "scores": momentary.value(),
                    }),
                )?;
                total_momentary.add(&momentary);
            }
            final_profiles.push((id, final_profile.clone()));
        }

        let mut previous = global[0].scores;
        for (n, prefix) in global.into_iter().enumerate() {
            let [latent_step, latent_net, latent_path] = prefix.latent_motion;
            line(
                writer,
                &json!({
                    "record": "global_prefix", "observed_hands": n, "query": prefix.scores.value(),
                    "query_gain_over_previous_prefix": prefix.scores.changes(previous),
                    "mean_precision": prefix.precision, "mean_uncertainty_std": prefix.uncertainty,
                    "mean_latent_step": latent_step, "mean_latent_net": latent_net, "mean_latent_path_length": latent_path,
                    "mean_adapt_seconds": prefix.adapt_seconds,
                    "limit_frequency": (n > 0).then_some(prefix.limited as f64 * average),
                    "geometry": {
                        "train_reference": prefix.geometry[0].value(k)?,
                        "heldout": prefix.geometry[1].value(k)?,
                    },
                    "mean_z1": prefix.latent,
                    "mean_norms_of_player_gradient_components": (n > 0).then_some(prefix.component_norms),
                    "mean_observed_gradient_components": (n > 0).then(|| gradient_components(&prefix.component_gradients)),
                }),
            )?;
            previous = prefix.scores;
        }
        let mut between_players = std::array::from_fn::<_, 2, _>(|_| Distortion::default());
        for (i, (left, a)) in final_profiles.iter().enumerate() {
            let train_a = predictions(train_probes, &self.generator, a)?;
            let heldout_a = predictions(heldout_probes, &self.generator, a)?;
            for (right, b) in &final_profiles[i + 1..] {
                let latent = latent_distance(a, b, std);
                let train_b = predictions(train_probes, &self.generator, b)?;
                let heldout_b = predictions(heldout_probes, &self.generator, b)?;
                let train = between_players[0].record(
                    latent,
                    mean_distance(train_probes, &train_a, &train_b),
                    k,
                );
                let heldout = between_players[1].record(
                    latent,
                    mean_distance(heldout_probes, &heldout_a, &heldout_b),
                    k,
                );
                line(
                    writer,
                    &json!({
                        "record": "final_profile_pair", "subjects": [left, right],
                        "geometry": {"train_reference": train, "heldout": heldout},
                    }),
                )?;
            }
        }
        if self.model_id()? != reference_id {
            return Err(bad("the shared model changed during replay".into()));
        }
        line(
            writer,
            &json!({
                "record": "summary",
                "geometry": {
                    "train_reference": {"trajectory_distortion": trajectory_distortion[0].value(),
                                        "between_players_distortion": between_players[0].value()},
                    "heldout": {"trajectory_distortion": trajectory_distortion[1].value(),
                                "between_players_distortion": between_players[1].value()},
                },
                "z2_at_final_prefix": (self.is_adaptive_blueprint() && self.momentary_epochs > 0).then(|| total_momentary.value()),
                "seconds": start.elapsed().as_secs_f64(),
                "process_peak_rss_kib": peak_rss_kib()?,
            }),
        )
    }
}

pub(super) fn adaptation_description(config: BaselineAdaptationConfig, dimension: usize) -> Value {
    let radius = config.max_step_prior_std();
    let scalar = config.uses_isotropic_precision();
    let l2_supremum = if scalar {
        radius
    } else {
        radius * (dimension as f64).sqrt()
    };
    json!({
        "policy": if scalar { "scalar_precision_l2" } else { "diagonal_precision_coordinate_clip" },
        "learning_rate": config.learning_rate(),
        "configured_limit_prior_units": radius,
        "dimension": dimension,
        "theoretical_l2_step_supremum_prior_units": l2_supremum,
    })
}
