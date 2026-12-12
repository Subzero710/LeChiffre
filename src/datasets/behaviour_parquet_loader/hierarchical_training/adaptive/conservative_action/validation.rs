//! Validation of the conservative action experiment.
use super::*;

const QUANTILES: [f64; 3] = [0.6744897501960817, 1.2815515655446004, 1.959963984540054];

#[derive(Clone, Default)]
struct Calibration {
    count: usize,
    nll: f64,
    residual: f64,
    squared: f64,
    covered: [usize; 3],
}

impl Calibration {
    fn add(&mut self, z: f64, mu: f64, std: f64) -> Result<(), HierarchicalTrainingError> {
        let r = (z - mu) / std;
        let nll = std.ln() + 0.5 * (r * r + (2.0 * std::f64::consts::PI).ln());
        if !r.is_finite() || !nll.is_finite() {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        self.count += 1;
        self.nll += nll;
        self.residual += r;
        self.squared += r * r;
        for (covered, threshold) in self.covered.iter_mut().zip(QUANTILES) {
            *covered += usize::from(r.abs() <= threshold);
        }
        Ok(())
    }

    fn report(&self) -> Result<Value, HierarchicalTrainingError> {
        if self.count == 0 {
            return Ok(json!({"coordinate_count": 0}));
        }
        if ![self.nll, self.residual, self.squared]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        let n = self.count as f64;
        Ok(json!({
            "coordinate_count": self.count,
            "latent_nll_per_dimension": self.nll / n,
            "standardized_residual_mean": self.residual / n,
            "standardized_residual_second_moment": self.squared / n,
            "central_coverage": self.covered.map(|v| v as f64 / n),
        }))
    }
}

struct LatentCalibration {
    pooled: Calibration,
    dimensions: Vec<Calibration>,
    actions: [Calibration; ACTION_COUNT],
}

impl LatentCalibration {
    fn new(dim: usize) -> Self {
        Self {
            pooled: Calibration::default(),
            dimensions: vec![Calibration::default(); dim],
            actions: std::array::from_fn(|_| Calibration::default()),
        }
    }

    fn add(
        &mut self,
        truth: &BehaviourProfile,
        distribution: &BehaviourPosterior,
        action: usize,
    ) -> Result<(), HierarchicalTrainingError> {
        if truth.dimension() != self.dimensions.len()
            || distribution.mean().len() != self.dimensions.len()
            || distribution.std().len() != self.dimensions.len()
        {
            return Err(HierarchicalTrainingError::LatentDimensionMismatch);
        }
        for (coordinate, ((&z, &mu), &std)) in self.dimensions.iter_mut().zip(
            truth
                .as_slice()
                .iter()
                .zip(distribution.mean())
                .zip(distribution.std()),
        ) {
            let z = f64::from(z);
            coordinate.add(z, mu, std)?;
            self.pooled.add(z, mu, std)?;
            self.actions[action].add(z, mu, std)?;
        }
        Ok(())
    }

    fn report(&self) -> Result<Value, HierarchicalTrainingError> {
        Ok(json!({
            "pooled": self.pooled.report()?,
            "by_dimension": self.dimensions.iter().map(Calibration::report).collect::<Result<Vec<_>, _>>()?,
            "by_first_action": self.actions.iter().map(Calibration::report).collect::<Result<Vec<_>, _>>()?,
        }))
    }
}

#[derive(Default)]
struct Scores {
    count: usize,
    wagers: usize,
    joint: f64,
    action: f64,
    sizing: f64,
    timing: f64,
}

impl Scores {
    fn add(&mut self, score: ScoringLoss, wager: bool) {
        self.count += 1;
        self.wagers += usize::from(wager);
        self.joint += score.total;
        self.action += score.action;
        self.sizing += score.sizing;
        self.timing += score.timing;
    }

    fn report(&self) -> Result<Value, HierarchicalTrainingError> {
        if self.count == 0
            || ![self.joint, self.action, self.sizing, self.timing]
                .iter()
                .all(|x| x.is_finite())
        {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        let n = self.count as f64;
        Ok(
            json!({"decisions": self.count, "wager_decisions": self.wagers,
                "joint_nll": self.joint / n, "action_nll": self.action / n,
                "sizing_nll_given_wager": (self.wagers > 0).then(|| self.sizing / self.wagers as f64),
                "timing_nll_log1p_ms": self.timing / n,
            }),
        )
    }
}

fn is_wager(observation: &GeneratorObservation) -> bool {
    matches!(
        observation.observed.kind,
        crate::behavioural::ActionKind::Bet | crate::behavioural::ActionKind::Raise
    )
}

const VALID_SEED: u64 = 0x4ab9_216d_3f08_e5c7;
const PARTICLE_SEED: u64 = 0x2ad5_47c1_80e9_b613;
const POSTERIOR_SEED: u64 = 0x56aa_f026_0cb9_31d5;

#[derive(Default)]
struct Budget {
    contexts: usize,
    information: f64,
    repeat_information: f64,
    max_tv: f64,
    component_tv: f64,
}

impl Budget {
    fn add(
        &mut self,
        reference: &[f64; ACTION_COUNT],
        kernels: &[[f64; ACTION_COUNT]],
    ) -> Result<(), HierarchicalTrainingError> {
        if kernels.is_empty() {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        let n = kernels.len() as f64;
        let mut mixture = [0.0; ACTION_COUNT];
        let mut joint = [[0.0; ACTION_COUNT]; ACTION_COUNT];
        let mut info = 0.0;
        let mut tv = 0.0;
        for kernel in kernels {
            info += cross_entropy(kernel, reference)? - cross_entropy(kernel, kernel)?;
            for (i, (&p, &r)) in kernel.iter().zip(reference).enumerate() {
                mixture[i] += p / n;
                tv += (p - r).abs() * 0.5 / n;
                for (j, &q) in kernel.iter().enumerate() {
                    joint[i][j] += p * q / n;
                }
            }
        }
        let marginal_tv = mixture
            .iter()
            .zip(reference)
            .map(|(p, q)| (p - q).abs())
            .sum::<f64>()
            * 0.5;
        if marginal_tv > 1e-10 {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        let mut repeat_info = 0.0;
        for (i, row) in joint.iter().enumerate() {
            for (j, &p) in row.iter().enumerate() {
                if p > 0.0 {
                    repeat_info += p * (p / (reference[i] * reference[j])).ln();
                }
            }
        }
        if ![info, repeat_info, tv].iter().all(|x| x.is_finite()) {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        self.contexts += 1;
        self.information += info / n;
        self.repeat_information += repeat_info;
        self.max_tv = self.max_tv.max(marginal_tv);
        self.component_tv += tv;
        Ok(())
    }

    fn report(&self, particles: usize) -> Result<Value, HierarchicalTrainingError> {
        if self.contexts == 0 {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        let n = self.contexts as f64;
        Ok(json!({
            "contexts": self.contexts, "particles": particles,
            "action_information_nats": self.information / n,
            "bayes_repeat_action_gain_nats": self.repeat_information / n,
            "max_marginal_action_tv": self.max_tv,
            "mean_component_action_tv": self.component_tv / n,
        }))
    }
}

const AGGREGATE_DRAWS_PER_ACTION: usize = 8;
const AGGREGATE_SEED: u64 = 0x7d12_18c5_ee49_07a3;

#[derive(Default)]
struct AggregateGeometry {
    contexts: usize,
    center_squared: f64,
    covariance_error: f64,
    relative_anisotropy: f64,
}

impl AggregateGeometry {
    fn add(
        &mut self,
        mean: &[f64],
        second: &[f64],
        sigma: f64,
    ) -> Result<(), HierarchicalTrainingError> {
        let dim = mean.len();
        if dim == 0 || second.len() != dim * dim {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        let variance = sigma * sigma;
        let mut covariance = second.to_vec();
        for (i, &mu_i) in mean.iter().enumerate() {
            for (j, &mu_j) in mean.iter().enumerate() {
                covariance[i * dim + j] -= mu_i * mu_j;
            }
        }
        let trace = (0..dim).map(|i| covariance[i * dim + i]).sum::<f64>();
        let isotropic_variance = trace / dim as f64;
        if !isotropic_variance.is_finite() || isotropic_variance <= 0.0 {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        let mut deviation = 0.0;
        let mut anisotropy = 0.0;
        for (i, row) in covariance.chunks_exact(dim).enumerate() {
            for (j, &value) in row.iter().enumerate() {
                deviation += (value - if i == j { variance } else { 0.0 }).powi(2);
                anisotropy += (value - if i == j { isotropic_variance } else { 0.0 }).powi(2);
            }
        }
        let center_squared = mean.iter().map(|x| x * x).sum::<f64>();
        let covariance_error = deviation.sqrt() / (variance * (dim as f64).sqrt());
        let relative_anisotropy = anisotropy.sqrt() / (isotropic_variance * (dim as f64).sqrt());
        if ![center_squared, covariance_error, relative_anisotropy]
            .iter()
            .all(|x| x.is_finite())
        {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        self.contexts += 1;
        self.center_squared += center_squared;
        self.covariance_error += covariance_error;
        self.relative_anisotropy += relative_anisotropy;
        Ok(())
    }

    fn report(&self) -> Result<Value, HierarchicalTrainingError> {
        if self.contexts == 0 {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        let n = self.contexts as f64;
        Ok(json!({
            "contexts": self.contexts,
            "conditional_draws_per_legal_action": AGGREGATE_DRAWS_PER_ACTION,
            "rms_conditional_center_displacement_from_z0": (self.center_squared / n).sqrt(),
            "mean_relative_frobenius_covariance_error_vs_prior": self.covariance_error / n,
            "mean_relative_frobenius_anisotropy": self.relative_anisotropy / n,
            "seed": AGGREGATE_SEED,
        }))
    }
}

impl HierarchicalTrainer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate_conservative_action<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        baseline: &PlayerBaseline,
        prior: &BehaviourPosterior,
        analyzer: &NeuralBehaviourAnalyzer,
        theta: f64,
        sigma: f64,
        samples: usize,
        stride: usize,
        provider: &mut P,
    ) -> Result<Value, HierarchicalTrainingError> {
        selected_subjects(dataset, &self.last_subjects)?;
        let z0 = baseline.profile();
        let dim = z0.dimension();
        let mut simulation = NoiseStream::new(VALID_SEED)?;
        let mut integration = NoiseStream::new(PARTICLE_SEED)?;
        let mut posterior_noise = NoiseStream::new(POSTERIOR_SEED)?;
        let mut aggregate_noise = NoiseStream::new(AGGREGATE_SEED)?;
        let mut aggregate = AggregateGeometry::default();
        let mut half = Budget::default();
        let mut full = Budget::default();
        let mut half_limit = Budget::default();
        let mut full_limit = Budget::default();
        let mut prior_calibration = LatentCalibration::new(dim);
        let mut posterior_calibration = LatentCalibration::new(dim);
        let mut human_z0 = Scores::default();
        let mut human_reconstruction = Scores::default();
        let mut correct = 0usize;
        let mut prior_repeat = 0.0;
        let mut posterior_repeat = 0.0;
        let mut bayes_repeat = 0.0;
        let mut bayes_latent_nll = 0.0;
        let mut conditional_kl = 0.0;
        let mut scanned = 0usize;
        let mut count = 0usize;
        for &id in &self.last_subjects {
            let memberships = dataset
                .subjects
                .get(&id)
                .ok_or(HierarchicalTrainingError::UnknownSubject(id))?;
            let mut subject_scanned = 0usize;
            for membership in memberships {
                let hand = &dataset.hands[membership.hand_slot];
                if !partitions.contains_evaluation(EvaluationPartition::Validation, hand.hand_index)
                {
                    continue;
                }
                let observed = hand.materialize(membership.subject_position);
                for row in subject_decisions(&observed) {
                    let selected = subject_scanned.is_multiple_of(stride);
                    subject_scanned += 1;
                    scanned += 1;
                    if !selected {
                        continue;
                    }
                    let real = decode_decision(&observed, row)?;
                    let legal = lookup(provider, id, &observed, row)?;
                    let (base_score, base) = self
                        .generator
                        .score_observation_with_probabilities_encoded(z0, &real, &legal)?;
                    human_z0.add(base_score, is_wager(&real));
                    let best = predicted_action(&base);
                    let actual = usize::from(action_id(real.observed.kind));
                    correct += usize::from(best == actual);
                    let real_pair = analyzer.infer_encoded(&real, baseline)?;
                    let real_offset = real_pair
                        .posterior()
                        .mean()
                        .iter()
                        .zip(z0.as_slice())
                        .map(|(&mu, &z)| mu - f64::from(z))
                        .collect::<Vec<_>>();
                    let (reconstructed, _) = self.generator.conservative_action_kernel(
                        z0,
                        &real_offset,
                        &real,
                        &legal,
                        theta,
                    )?;
                    let action_loss = -reconstructed[actual].ln();
                    human_reconstruction.add(
                        ScoringLoss {
                            total: action_loss + base_score.sizing + base_score.timing,
                            action: action_loss,
                            sizing: base_score.sizing,
                            timing: base_score.timing,
                        },
                        is_wager(&real),
                    );
                    // Aggregate A on independent reference responses; weight
                    // each action exactly, with no recentering or covariance fix.
                    let mut mean = vec![0.0; dim];
                    let mut second = vec![0.0; dim * dim];
                    for (i, &kind) in ACTIONS.iter().enumerate() {
                        if base[i] == 0.0 {
                            continue;
                        }
                        let weight = base[i] / AGGREGATE_DRAWS_PER_ACTION as f64;
                        for _ in 0..AGGREGATE_DRAWS_PER_ACTION {
                            let synthetic = self.generator.sample_conditioned_action_encoded(
                                z0,
                                &real,
                                &legal,
                                draws(&mut aggregate_noise),
                                kind,
                            )?;
                            let inferred = analyzer.infer_encoded(&synthetic, baseline)?;
                            let q = inferred.posterior();
                            let delta = q
                                .mean()
                                .iter()
                                .zip(z0.as_slice())
                                .map(|(&mu, &z)| mu - f64::from(z))
                                .collect::<Vec<_>>();
                            for (i, (&d, &std)) in delta.iter().zip(q.std()).enumerate() {
                                mean[i] += weight * d;
                                for (j, &other) in delta.iter().enumerate() {
                                    second[i * dim + j] +=
                                        weight * (d * other + if i == j { std * std } else { 0.0 });
                                }
                            }
                        }
                    }
                    aggregate.add(&mean, &second, sigma)?;
                    let mut kernels = Vec::with_capacity(samples);
                    let mut limits = Vec::with_capacity(samples);
                    for _ in 0..samples / 2 {
                        let offset = offsets(&integration.sample(dim), sigma);
                        let reflected = offset.iter().map(|x| -x).collect::<Vec<_>>();
                        for offset in [&offset, &reflected] {
                            let (current, limit) =
                                self.generator.conservative_action_kernel_and_limit(
                                    z0, offset, &real, &legal, theta,
                                )?;
                            kernels.push(current);
                            limits.push(limit);
                        }
                    }
                    half.add(&base, &kernels[..samples / 2])?;
                    full.add(&base, &kernels)?;
                    half_limit.add(&base, &limits[..samples / 2])?;
                    full_limit.add(&base, &limits)?;

                    let eps = simulation.sample(dim);
                    let truth = prior.sample(&eps)?;
                    let (p, _) = self.generator.conservative_action_kernel(
                        z0,
                        &offsets(&eps, sigma),
                        &real,
                        &legal,
                        theta,
                    )?;
                    let random = draws(&mut simulation);
                    let mut cumulative = 0.0;
                    let first = p
                        .iter()
                        .enumerate()
                        .find(|&(_, &v)| {
                            cumulative += v;
                            random.action < cumulative
                        })
                        .ok_or(HierarchicalTrainingError::NonFiniteUpdate)?
                        .0;
                    let y = self.generator.sample_conditioned_action_encoded(
                        z0,
                        &real,
                        &legal,
                        random,
                        ACTIONS[first],
                    )?;
                    let pair = analyzer.infer_encoded(&y, baseline)?;
                    if pair.prior() != prior {
                        return Err(HierarchicalTrainingError::InvalidPhaseOrHistory);
                    }
                    let q = pair.posterior();
                    prior_calibration.add(&truth, prior, first)?;
                    posterior_calibration.add(&truth, q, first)?;
                    conditional_kl += q.kl_to(prior)?;
                    // Bayes conditions only on the action: the conditional
                    // sizing/timing law is identical for every latent.
                    bayes_latent_nll +=
                        latent_nll(prior, &truth) - (p[first] / base[first]).ln() / dim as f64;
                    let mut oracle_prediction = [0.0; ACTION_COUNT];
                    for kernel in &kernels {
                        let weight = kernel[first] / (samples as f64 * base[first]);
                        for (dst, &v) in oracle_prediction.iter_mut().zip(kernel) {
                            *dst += weight * v;
                        }
                    }
                    bayes_repeat += cross_entropy(&p, &oracle_prediction)?;
                    let mut prediction = [0.0; ACTION_COUNT];
                    for _ in 0..samples {
                        let e = posterior_noise.sample(dim);
                        let offset = q
                            .mean()
                            .iter()
                            .zip(q.std())
                            .zip(z0.as_slice())
                            .zip(e)
                            .map(|(((&mu, &std), &z), e)| mu - f64::from(z) + std * e)
                            .collect::<Vec<_>>();
                        let (probabilities, _) = self
                            .generator
                            .conservative_action_kernel(z0, &offset, &real, &legal, theta)?;
                        for (dst, v) in prediction.iter_mut().zip(probabilities) {
                            *dst += v / samples as f64;
                        }
                    }
                    // Integrate the second action given the sampled truth,
                    // rather than adding a second categorical draw's noise.
                    prior_repeat += cross_entropy(&p, &base)?;
                    posterior_repeat += cross_entropy(&p, &prediction)?;
                    count += 1;
                }
            }
        }
        if count == 0
            || ![
                prior_repeat,
                posterior_repeat,
                bayes_repeat,
                bayes_latent_nll,
                conditional_kl,
            ]
            .iter()
            .all(|x| x.is_finite())
        {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        let n = count as f64;
        let mut reference = human_z0.report()?;
        reference["action_accuracy"] = json!(correct as f64 / n);
        Ok(json!({
            "partition": "validation", "decisions": count,
            "scanned_validation_decisions": scanned, "stride": stride,
            "half": half.report(samples / 2)?, "full": full.report(samples)?,
            "saturation": {
                "definition": "analytic_infinite_gain_limit_same_odd_direction_same_particles",
                "gain": theta.exp(),
                "half_limit": half_limit.report(samples / 2)?,
                "full_limit": full_limit.report(samples)?,
                "remaining_action_information_nats": (full_limit.information - full.information) / n,
                "remaining_bayes_repeat_action_gain_nats": (full_limit.repeat_information - full.repeat_information) / n,
                "remaining_mean_component_action_tv": (full_limit.component_tv - full.component_tv) / n,
            },
            "human_z0": reference, "human_prior_marginal": reference,
            "human_prior_marginal_derivation": "analytic_conservation_of_reference_law",
            "human_posterior_mean_reconstruction": human_reconstruction.report()?,
            "latent_calibration": {
                "prior": prior_calibration.report()?,
                "posterior": posterior_calibration.report()?,
            },
            "mean_conditional_kl_nats": conditional_kl / n,
            "posterior_aggregate_geometry": aggregate.report()?,
            "prior_repeat_expected_action_nll": prior_repeat / n,
            "posterior_repeat_expected_action_nll": posterior_repeat / n,
            "student_repeat_action_gain_nats": (prior_repeat - posterior_repeat) / n,
            "bayes_repeat_expected_action_nll": bayes_repeat / n,
            "bayes_repeat_action_gain_same_synthetic_observations_nats": (prior_repeat - bayes_repeat) / n,
            "bayes_latent_nll_per_dimension": bayes_latent_nll / n,
            "simulation_seed": VALID_SEED, "particle_seed": PARTICLE_SEED,
            "posterior_seed": POSTERIOR_SEED,
        }))
    }
}

// Read-only capacity diagnostic; no Analyzer inference or optimizer update.
#[derive(Default)]
struct JointCapacity {
    pairs: usize,
    sum: [f64; 4],
    max_tv: f64,
    max_action_error: f64,
}

impl JointCapacity {
    fn add(&mut self, values: [f64; 6]) {
        self.pairs += 1;
        for (sum, value) in self.sum.iter_mut().zip(values) {
            *sum += value;
        }
        self.max_tv = self.max_tv.max(values[4]);
        self.max_action_error = self.max_action_error.max(values[5]);
    }

    fn report(
        &self,
        contexts: usize,
        particles: usize,
    ) -> Result<Value, HierarchicalTrainingError> {
        if contexts == 0 || contexts.checked_mul(particles / 2) != Some(self.pairs) {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        let [action, action_size, joint, overflow] = self.sum.map(|v| v / self.pairs as f64);
        if ![action, action_size, joint, overflow]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        Ok(json!({
            "contexts": contexts, "particles": particles,
            "action_information_nats": action,
            "action_sizing_information_nats": action_size,
            "joint_cell_information_nats": joint,
            "conditional_sizing_information_nats": action_size - action,
            "conditional_timing_cell_information_nats": joint - action_size,
            "additional_joint_cell_information_nats": joint - action,
            "antithetic_information_upper_bound_nats": std::f64::consts::LN_2,
            "additional_information_upper_bound_nats": std::f64::consts::LN_2 - action,
            "reference_timing_overflow_mass": overflow,
            "max_joint_pair_conservation_tv": self.max_tv,
            "max_per_sign_action_mass_error": self.max_action_error,
        }))
    }
}

impl HierarchicalTrainer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate_conservative_joint_capacity<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        baseline: &PlayerBaseline,
        theta: f64,
        sigma: f64,
        samples: usize,
        stride: usize,
        provider: &mut P,
    ) -> Result<Value, HierarchicalTrainingError> {
        selected_subjects(dataset, &self.last_subjects)?;
        let z0 = baseline.profile();
        let mut integration = NoiseStream::new(PARTICLE_SEED)?;
        let mut half = JointCapacity::default();
        let mut full = JointCapacity::default();
        let mut contexts = 0usize;
        let mut scanned = 0usize;
        for &id in &self.last_subjects {
            let memberships = dataset
                .subjects
                .get(&id)
                .ok_or(HierarchicalTrainingError::UnknownSubject(id))?;
            let mut subject_scanned = 0usize;
            for membership in memberships {
                let hand = &dataset.hands[membership.hand_slot];
                if !partitions.contains_evaluation(EvaluationPartition::Validation, hand.hand_index)
                {
                    continue;
                }
                let observed = hand.materialize(membership.subject_position);
                for row in subject_decisions(&observed) {
                    let selected = subject_scanned.is_multiple_of(stride);
                    subject_scanned += 1;
                    scanned += 1;
                    if !selected {
                        continue;
                    }
                    let real = decode_decision(&observed, row)?;
                    let legal = lookup(provider, id, &observed, row)?;
                    for pair in 0..samples / 2 {
                        let offset = offsets(&integration.sample(z0.dimension()), sigma);
                        let values = self
                            .generator
                            .conservative_joint_capacity_pair(z0, &offset, &real, &legal, theta)?;
                        full.add(values);
                        if pair < samples / 4 {
                            half.add(values);
                        }
                    }
                    contexts += 1;
                }
            }
        }
        Ok(json!({
            "partition": "validation", "decisions": contexts,
            "scanned_validation_decisions": scanned, "stride": stride,
            "particle_seed": PARTICLE_SEED, "action_gain": theta.exp(),
            "definition": "saturated_centered_joint_conditional_contrast_preserving_C2_action",
            "sizing_partition": "every_executable_0.1_BB_bin_and_all_in_atom",
            "timing_partition": "rounded_reference_median_lower_or_equal_upper_and_u32_overflow",
            "overflow_is_error_event_not_observed_action": true,
            "overflow_conditional_mass_per_action_preserved": true,
            "half": half.report(contexts, samples / 2)?,
            "full": full.report(contexts, samples)?,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregate_geometry_detects_center_and_covariance_errors() {
        let mut geometry = AggregateGeometry::default();
        geometry
            .add(&[0.0, 0.0], &[0.25, 0.0, 0.0, 0.25], 0.5)
            .unwrap();
        assert_eq!(geometry.center_squared, 0.0);
        assert_eq!(geometry.covariance_error, 0.0);
        assert_eq!(geometry.relative_anisotropy, 0.0);
        geometry
            .add(&[0.5, 0.0], &[0.5, 0.0, 0.0, 0.5], 0.5)
            .unwrap();
        assert_eq!(geometry.center_squared, 0.25);
        assert!(geometry.covariance_error > 0.0);
        assert!(geometry.relative_anisotropy > 0.0);
    }

    #[test]
    fn exact_action_pair_information() {
        let base = [0.5, 0.5, 0.0, 0.0, 0.0];
        let kernels = [[0.9, 0.1, 0.0, 0.0, 0.0], [0.1, 0.9, 0.0, 0.0, 0.0]];
        let mut budget = Budget::default();
        budget.add(&base, &kernels).unwrap();
        assert!(budget.max_tv < 1e-12);
        assert!(budget.information > 0.35);
        assert!(budget.repeat_information > 0.2);
        assert!(budget.add(&base, &kernels[..1]).is_err());
    }
}
