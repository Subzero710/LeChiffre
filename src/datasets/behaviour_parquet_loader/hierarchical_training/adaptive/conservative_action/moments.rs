//! Conditional latent likelihood on Train with the joint law frozen.
use super::validation::representation::moment_matched_offsets;
use super::*;
mod sobol;
use sobol::qmc_seed;

const AUDIT_STRIDE: usize = 128;
const LOG_2PI: f64 = 1.8378770664093453;

#[derive(Default)]
pub(super) struct MomentAudit {
    contexts: usize,
    audited: usize,
    mean_squared: f64,
    mean_difference_squared: f64,
    variance_squared: f64,
    variance_difference_squared: f64,
    full_information: f64,
    half_information: f64,
    max_norm2: f64,
    max_second_moment_error: f64,
}

struct Response {
    observation: GeneratorObservation,
    cell: usize,
    weight: f64,
}

struct Targets {
    means: Vec<Vec<f64>>,
    information: f64,
    second_moment_error: f64,
    max_norm2: f64,
}

pub(super) fn valid_budget(particles: usize, dim: usize) -> bool {
    dim > 0 && particles.is_multiple_of(4) && particles / 4 >= dim
}

#[allow(clippy::too_many_arguments)]
fn targets(
    generator: &NeuralBehaviourGenerator,
    z0: &BehaviourProfile,
    observation: &GeneratorObservation,
    legal: &LegalActionSpace,
    action_theta: f64,
    joint_theta: f64,
    sigma: f64,
    reference: &[f64],
    responses: &[Response],
    raw: &[Vec<f64>],
) -> Result<Targets, HierarchicalTrainingError> {
    let (nodes, error) = moment_matched_offsets(raw, sigma)?;
    let dim = z0.dimension();
    let mut means = vec![vec![0.0; dim]; responses.len()];
    let mut information = 0.0;
    let n = nodes.len() as f64;
    for node in &nodes {
        let kernel = generator.conservative_joint_kernel(
            z0,
            node,
            observation,
            legal,
            action_theta,
            joint_theta,
        )?;
        let (r, _, _) = kernel.cell_distributions();
        if r.as_slice() != reference {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        let (plus, minus) = kernel.cell_likelihood_ratios()?;
        if plus.len() != reference.len() || minus.len() != reference.len() {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        for (&r, (&p, &m)) in reference.iter().zip(plus.iter().zip(&minus)) {
            for ratio in [p, m] {
                if r > 0.0 && ratio > 0.0 {
                    information += r * ratio * ratio.ln() / (2.0 * n);
                }
            }
        }
        for (mean, response) in means.iter_mut().zip(responses) {
            let weight = (plus[response.cell] - minus[response.cell]) / (2.0 * n);
            for (dst, &x) in mean.iter_mut().zip(node) {
                *dst += weight * (x / sigma);
            }
        }
    }
    let mut max_norm2 = 0.0_f64;
    for mean in &means {
        let norm2 = mean.iter().map(|m| m * m).sum::<f64>();
        if !norm2.is_finite() || norm2 >= 1.0 {
            eprintln!(
                "[joint-moments] invalid conditional mean norm2={norm2:e} pairs={}",
                nodes.len()
            );
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        max_norm2 = max_norm2.max(norm2);
    }
    if !(-1e-10..=std::f64::consts::LN_2 + 1e-10).contains(&information) {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    Ok(Targets {
        means,
        information,
        second_moment_error: error,
        max_norm2,
    })
}

impl MomentAudit {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn accumulate(
        &mut self,
        generator: &NeuralBehaviourGenerator,
        analyzer: &NeuralBehaviourAnalyzer,
        batch: &mut AnalyzerGradientBatch,
        baseline: &PlayerBaseline,
        observation: &GeneratorObservation,
        legal: &LegalActionSpace,
        action_theta: f64,
        joint_theta: f64,
        sigma: f64,
        particles: usize,
        noise: &mut NoiseStream,
    ) -> Result<(f64, f64, f64), HierarchicalTrainingError> {
        let z0 = baseline.profile();
        let dim = z0.dimension();
        if !valid_budget(particles, dim) {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        // At zero offset the executable law is the reference marginal exactly.
        let centre = generator.conservative_joint_kernel(
            z0,
            &vec![0.0; dim],
            observation,
            legal,
            action_theta,
            joint_theta,
        )?;
        let (reference, _, _) = centre.cell_distributions();
        let (plus, minus) = centre.cell_likelihood_ratios()?;
        if plus.len() != reference.len()
            || minus.len() != reference.len()
            || reference
                .iter()
                .zip(plus.iter().zip(&minus))
                .any(|(&r, (&p, &m))| {
                    r > 0.0 && ((p - 1.0).abs() > 1e-10 || (m - 1.0).abs() > 1e-10)
                })
        {
            eprintln!(
                "[joint-moments] reference centre mismatch context={}",
                self.contexts
            );
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        let mut responses = Vec::new();
        for (i, &kind) in ACTIONS.iter().enumerate() {
            let weight = centre.action_probabilities()[i];
            if weight == 0.0 {
                continue;
            }
            let (y, _) = centre.sample_conditioned(
                observation,
                legal,
                kind,
                noise.uniform(),
                noise.uniform(),
            )?;
            let cell = centre.cell_index(&y, legal)?;
            if reference
                .get(cell)
                .is_none_or(|&r| !r.is_finite() || r <= 0.0)
            {
                return Err(HierarchicalTrainingError::NonFiniteUpdate);
            }
            responses.push(Response {
                observation: y,
                cell,
                weight,
            });
        }
        let weight_sum = responses.iter().map(|r| r.weight).sum::<f64>();
        if responses.is_empty() || !weight_sum.is_finite() || (weight_sum - 1.0).abs() > 1e-10 {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        let raw = (0..particles / 2)
            .map(|_| offsets(&noise.sample(dim), sigma))
            .collect::<Vec<_>>();
        let full = targets(
            generator,
            z0,
            observation,
            legal,
            action_theta,
            joint_theta,
            sigma,
            &reference,
            &responses,
            &raw,
        )
        .inspect_err(|error| {
            eprintln!(
                "[joint-moments] context={} particles={particles} error={error:?}",
                self.contexts
            )
        })?;
        self.max_norm2 = self.max_norm2.max(full.max_norm2);
        self.max_second_moment_error = self.max_second_moment_error.max(full.second_moment_error);
        if self.contexts.is_multiple_of(AUDIT_STRIDE) {
            let half = targets(
                generator,
                z0,
                observation,
                legal,
                action_theta,
                joint_theta,
                sigma,
                &reference,
                &responses,
                &raw[..raw.len() / 2],
            )
            .inspect_err(|error| {
                eprintln!(
                    "[joint-moments] context={} particles={} error={error:?}",
                    self.contexts,
                    particles / 2
                )
            })?;
            self.max_norm2 = self.max_norm2.max(half.max_norm2);
            self.max_second_moment_error =
                self.max_second_moment_error.max(half.second_moment_error);
            self.audited += 1;
            self.full_information += full.information;
            self.half_information += half.information;
            for ((f, h), r) in full.means.iter().zip(&half.means).zip(&responses) {
                for (&a, &b) in f.iter().zip(h) {
                    let w = r.weight / dim as f64;
                    self.mean_squared += w * a * a;
                    self.mean_difference_squared += w * (a - b).powi(2);
                    self.variance_squared += w * (1.0 - a * a).powi(2);
                    self.variance_difference_squared += w * (a * a - b * b).powi(2);
                }
            }
        }
        let mut loss = 0.0;
        for (mean, r) in full.means.iter().zip(&responses) {
            let target_mean = z0
                .as_slice()
                .iter()
                .zip(mean)
                .map(|(&z, &u)| f64::from(z) + sigma * u)
                .collect::<Vec<_>>();
            let target_variance = mean
                .iter()
                .map(|&u| sigma * sigma * (1.0 - u * u))
                .collect::<Vec<_>>();
            loss += r.weight
                * batch.accumulate_weighted_fixed_prior_moments_encoded(
                    analyzer,
                    baseline,
                    &r.observation,
                    &target_mean,
                    &target_variance,
                    r.weight,
                )?;
        }
        self.contexts += 1;
        let prior_nll = sigma.ln() + 0.5 * (1.0 + LOG_2PI);
        Ok((loss, prior_nll, full.information))
    }

    pub(super) fn report(&self, particles: usize) -> Result<Value, HierarchicalTrainingError> {
        if self.audited == 0
            || ![
                self.mean_squared,
                self.mean_difference_squared,
                self.variance_squared,
                self.variance_difference_squared,
                self.full_information,
                self.half_information,
                self.max_norm2,
                self.max_second_moment_error,
            ]
            .iter()
            .all(|v| v.is_finite())
            || self.variance_squared <= 0.0
        {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        let n = self.audited as f64;
        Ok(
            json!({"contexts":self.contexts,"audited_contexts":self.audited,"audit_stride":AUDIT_STRIDE,
            "full_particles":particles,"half_particles":particles/2,
            "full_information_nats":self.full_information/n,"half_information_nats":self.half_information/n,
            "full_standardized_mean_rms":(self.mean_squared/n).sqrt(),
            "standardized_mean_difference_rms":(self.mean_difference_squared/n).sqrt(),
            "relative_mean_rms_difference":if self.mean_squared>0.0 { Some((self.mean_difference_squared/self.mean_squared).sqrt()) } else { None },
            "relative_variance_rms_difference":(self.variance_difference_squared/self.variance_squared).sqrt(),
            "max_conditional_mean_norm2":self.max_norm2,"max_cubature_second_moment_error":self.max_second_moment_error}),
        )
    }
}

// Count both signs of every antithetic pair.
const QMC_BUDGETS: [usize; 4] = [256, 512, 1024, 2048];
const QMC_REPLICATES: usize = 4;
const QMC_SEEDS: [u64; 5] = [
    0x8be4_1072_6aca_1943, // response sampling only
    0xb48a_70d1_ae32_56ef, // Gaussian candidate rules
    0x31a5_4d89_06ef_c217, // digital shifts of Sobol rules
    0x9fe0_a72b_c5d1_3487, // reference 1
    0x5d31_74bc_8ea0_f296, // reference 2
];
#[derive(Clone, Copy)]
enum QmcRule {
    GaussianMatched,
    SobolMatched,
}
impl QmcRule {
    fn name(self) -> &'static str {
        match self {
            Self::GaussianMatched => "gaussian_antithetic_moment_matched",
            Self::SobolMatched => "sobol_digital_shift_antithetic_moment_matched",
        }
    }
}
const QMC_RULES: [QmcRule; 2] = [QmcRule::GaussianMatched, QmcRule::SobolMatched];

fn diagnostic_nodes(
    rule: QmcRule,
    particles: usize,
    sigma: f64,
    seed: u64,
) -> Result<(Vec<Vec<f64>>, f64), HierarchicalTrainingError> {
    match rule {
        QmcRule::GaussianMatched => {
            let mut noise = NoiseStream::new(seed)?;
            let mut raw = (0..particles / 2)
                .map(|_| noise.sample(32))
                .collect::<Vec<_>>();
            if raw
                .iter()
                .any(|r| r.len() != 32 || r.iter().any(|v| !v.is_finite()))
            {
                return Err(HierarchicalTrainingError::NonFiniteUpdate);
            }
            for row in &mut raw {
                for x in row {
                    *x *= sigma;
                }
            }
            moment_matched_offsets(&raw, sigma)
        }
        QmcRule::SobolMatched => sobol::sobol_offsets(particles, sigma, seed),
    }
}

struct QmcEstimate {
    means: Vec<Vec<f64>>,
    second_moment_error: f64,
}

// Both rules use the same likelihood evaluation and response cells.
// Estimates outside the theoretical bound are recorded, not corrected.
#[allow(clippy::too_many_arguments)]
fn qmc_estimate(
    generator: &NeuralBehaviourGenerator,
    centre: &BehaviourProfile,
    observation: &GeneratorObservation,
    legal: &LegalActionSpace,
    action_theta: f64,
    joint_theta: f64,
    sigma: f64,
    reference: &[f64],
    responses: &[Response],
    particles: usize,
    rule: QmcRule,
    seed: u64,
) -> Result<QmcEstimate, HierarchicalTrainingError> {
    let dim = centre.dimension();
    let (nodes, error) = diagnostic_nodes(rule, particles, sigma, seed)?;
    let mut means = vec![vec![0.0; dim]; responses.len()];
    let n = nodes.len() as f64;
    for node in &nodes {
        let kernel = generator.conservative_joint_kernel(
            centre,
            node,
            observation,
            legal,
            action_theta,
            joint_theta,
        )?;
        let (r, _, _) = kernel.cell_distributions();
        let (plus, minus) = kernel.cell_likelihood_ratios()?;
        if r.as_slice() != reference
            || plus.len() != reference.len()
            || minus.len() != reference.len()
        {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        for (mean, response) in means.iter_mut().zip(responses) {
            let p = plus[response.cell];
            let m = minus[response.cell];
            if !p.is_finite() || !m.is_finite() || p < 0.0 || m < 0.0 || (p + m - 2.0).abs() > 1e-10
            {
                return Err(HierarchicalTrainingError::NonFiniteUpdate);
            }
            let weight = (p - m) / (2.0 * n);
            for (dst, &x) in mean.iter_mut().zip(node) {
                *dst += weight * (x / sigma);
            }
        }
    }
    if !error.is_finite() || means.iter().flatten().any(|v| !v.is_finite()) {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    Ok(QmcEstimate {
        means,
        second_moment_error: error,
    })
}

fn qmc_distance(a: &[Vec<f64>], b: &[Vec<f64>], responses: &[Response], dim: usize) -> f64 {
    a.iter()
        .zip(b)
        .zip(responses)
        .map(|((a, b), r)| {
            r.weight * a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>() / dim as f64
        })
        .sum()
}

#[derive(Default)]
struct QmcAudit {
    errors: [f64; QMC_REPLICATES],
    pairwise_difference: f64,
    seconds: f64,
    max_norm2: f64,
    above_bound: usize,
    at_least_one: usize,
    above_bound_weight: f64,
    at_least_one_weight: f64,
    max_second_moment_error: f64,
}
impl QmcAudit {
    fn record(
        &mut self,
        rules: &[QmcEstimate],
        reference: &[Vec<f64>],
        responses: &[Response],
        dim: usize,
    ) {
        for (i, estimate) in rules.iter().enumerate() {
            self.errors[i] += qmc_distance(&estimate.means, reference, responses, dim);
            self.max_second_moment_error = self
                .max_second_moment_error
                .max(estimate.second_moment_error);
            for (mean, r) in estimate.means.iter().zip(responses) {
                let norm2 = mean.iter().map(|v| v * v).sum::<f64>();
                self.max_norm2 = self.max_norm2.max(norm2);
                if norm2 > 2.0 / std::f64::consts::PI {
                    self.above_bound += 1;
                    self.above_bound_weight += r.weight;
                }
                if norm2 >= 1.0 {
                    self.at_least_one += 1;
                    self.at_least_one_weight += r.weight;
                }
            }
            for other in &rules[..i] {
                self.pairwise_difference +=
                    qmc_distance(&estimate.means, &other.means, responses, dim);
            }
        }
    }

    fn report(&self, power: f64, contexts: usize, particles: usize, rule: QmcRule) -> Value {
        let repetitions = QMC_REPLICATES as f64;
        let comparisons = (QMC_REPLICATES * (QMC_REPLICATES - 1) / 2) as f64;
        json!({
            "rule": rule.name(), "particles": particles, "replicates": QMC_REPLICATES,
            "relative_rms_vs_reference": (self.errors.iter().sum::<f64>() / (power * repetitions)).sqrt(),
            "replicate_relative_rms_vs_reference": self.errors.map(|e| (e / power).sqrt()),
            "replicate_pairwise_relative_rms_difference": (self.pairwise_difference / (power * comparisons)).sqrt(),
            "max_conditional_mean_norm2": self.max_norm2,
            "norm2_above_2_over_pi": self.above_bound,
            "norm2_at_least_one": self.at_least_one,
            "reference_response_weight_fraction_above_2_over_pi": self.above_bound_weight / (contexts as f64 * repetitions),
            "reference_response_weight_fraction_at_least_one": self.at_least_one_weight / (contexts as f64 * repetitions),
            "max_empirical_second_moment_error": self.max_second_moment_error,
            "seconds_all_replicates": self.seconds,
            "seconds_per_context_pass": self.seconds / repetitions,
            "seconds_per_context": self.seconds / (contexts as f64 * repetitions),
        })
    }
}

/// Train-only comparison using common reference response draws for all rules.
/// Randomizations are separate from the independent reference quadratures.
#[allow(clippy::too_many_arguments)]
pub(super) fn diagnose_sobol(
    generator: &NeuralBehaviourGenerator,
    centre: &BehaviourProfile,
    train: &TrainSet,
    action_theta: f64,
    joint_theta: f64,
    sigma: f64,
    reference_particles: usize,
    stride: usize,
) -> Result<Value, HierarchicalTrainingError> {
    use std::time::Instant;
    let dim = centre.dimension();
    if dim != 32
        || !valid_budget(reference_particles, dim)
        || reference_particles <= 2048
        || stride == 0
    {
        return Err(HierarchicalTrainingError::InvalidConfiguration);
    }
    let [
        response_seed,
        gaussian_seed,
        sobol_seed,
        reference_a_seed,
        reference_b_seed,
    ] = QMC_SEEDS;
    let mut response_noise = NoiseStream::new(response_seed)?;
    let mut gaussian_noise = gaussian_seed;
    let mut sobol_noise = sobol_seed;
    let mut reference_a_noise = reference_a_seed;
    let mut reference_b_noise = reference_b_seed;
    let population = train.population();
    let total_contexts = population.len().div_ceil(stride);
    let mut audits: [[QmcAudit; QMC_RULES.len()]; QMC_BUDGETS.len()] =
        std::array::from_fn(|_| std::array::from_fn(|_| QmcAudit::default()));
    let mut count = 0usize;
    let mut reference_power = 0.0;
    let mut reference_difference = 0.0;
    let mut reference_max_norm2 = 0.0_f64;
    let mut reference_above_bound = 0usize;
    let mut reference_second_moment_error = 0.0_f64;
    let mut reference_seconds = 0.0;
    let mut setup_seconds = 0.0;
    let mut response_count = 0usize;
    let zero = vec![0.0; dim];
    for (observation, legal) in population.iter().copied().step_by(stride) {
        let start = Instant::now();
        let kernel = generator.conservative_joint_kernel(
            centre,
            &zero,
            observation,
            legal,
            action_theta,
            joint_theta,
        )?;
        let (reference, _, _) = kernel.cell_distributions();
        let mut responses = Vec::new();
        for (i, &kind) in ACTIONS.iter().enumerate() {
            let weight = kernel.action_probabilities()[i];
            if weight == 0.0 {
                continue;
            }
            let (y, _) = kernel.sample_conditioned(
                observation,
                legal,
                kind,
                response_noise.uniform(),
                response_noise.uniform(),
            )?;
            let cell = kernel.cell_index(&y, legal)?;
            if reference
                .get(cell)
                .is_none_or(|r| !r.is_finite() || *r <= 0.0)
            {
                return Err(HierarchicalTrainingError::NonFiniteUpdate);
            }
            responses.push(Response {
                observation: y,
                cell,
                weight,
            });
        }
        if responses.is_empty()
            || (responses.iter().map(|r| r.weight).sum::<f64>() - 1.0).abs() > 1e-10
        {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        response_count += responses.len();
        let gs: [u64; QMC_REPLICATES] = std::array::from_fn(|_| qmc_seed(&mut gaussian_noise));
        let ss: [u64; QMC_REPLICATES] = std::array::from_fn(|_| qmc_seed(&mut sobol_noise));
        setup_seconds += start.elapsed().as_secs_f64();
        let start = Instant::now();
        let mut refs = Vec::with_capacity(2);
        for noise in [&mut reference_a_noise, &mut reference_b_noise] {
            refs.push(qmc_estimate(
                generator,
                centre,
                observation,
                legal,
                action_theta,
                joint_theta,
                sigma,
                &reference,
                &responses,
                reference_particles,
                QmcRule::GaussianMatched,
                qmc_seed(noise),
            )?);
        }
        let mean = refs[0]
            .means
            .iter()
            .zip(&refs[1].means)
            .map(|(a, b)| {
                a.iter()
                    .zip(b)
                    .map(|(x, y)| (x + y) * 0.5)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        reference_difference += qmc_distance(&refs[0].means, &refs[1].means, &responses, dim);
        reference_power += mean
            .iter()
            .zip(&responses)
            .map(|(m, r)| r.weight * m.iter().map(|v| v * v).sum::<f64>() / dim as f64)
            .sum::<f64>();
        for m in &mean {
            let norm2 = m.iter().map(|v| v * v).sum::<f64>();
            reference_max_norm2 = reference_max_norm2.max(norm2);
            if norm2 > 2.0 / std::f64::consts::PI {
                reference_above_bound += 1;
            }
        }
        for r in &refs {
            reference_second_moment_error =
                reference_second_moment_error.max(r.second_moment_error);
        }
        reference_seconds += start.elapsed().as_secs_f64();
        for (&particles, budget_audits) in QMC_BUDGETS.iter().zip(&mut audits) {
            for (&rule, audit) in QMC_RULES.iter().zip(budget_audits) {
                let mut estimates = Vec::with_capacity(QMC_REPLICATES);
                for (&g, &s) in gs.iter().zip(&ss) {
                    let seed = match rule {
                        QmcRule::GaussianMatched => g,
                        QmcRule::SobolMatched => s,
                    };
                    let start = Instant::now();
                    let estimate = qmc_estimate(
                        generator,
                        centre,
                        observation,
                        legal,
                        action_theta,
                        joint_theta,
                        sigma,
                        &reference,
                        &responses,
                        particles,
                        rule,
                        seed,
                    )
                    .inspect_err(|error| {
                        eprintln!(
                            "[sobol] context={count} rule={} particles={particles} error={error:?}",
                            rule.name()
                        )
                    })?;
                    audit.seconds += start.elapsed().as_secs_f64();
                    estimates.push(estimate);
                }
                audit.record(&estimates, &mean, &responses, dim);
            }
        }
        count += 1;
        let candidate_seconds: f64 = audits.iter().flatten().map(|a| a.seconds).sum();
        eprintln!(
            "[sobol] Train contexts={count}/{total_contexts} candidate_seconds={candidate_seconds:.3} reference_seconds={reference_seconds:.3}"
        );
    }
    if count == 0
        || count != total_contexts
        || !reference_power.is_finite()
        || reference_power <= 0.0
        || !reference_difference.is_finite()
    {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    let rows = QMC_BUDGETS
        .iter()
        .zip(&audits)
        .flat_map(|(&particles, budget_audits)| {
            QMC_RULES
                .iter()
                .zip(budget_audits)
                .map(move |(&rule, audit)| audit.report(reference_power, count, particles, rule))
        })
        .collect::<Vec<_>>();
    Ok(json!({
        "partition": "train", "contexts": count, "train_decisions": train.count,
        "stride": stride, "latent_dimension": dim,
        "response_cells": response_count, "responses_per_rule": response_count * QMC_REPLICATES,
        "budgets": QMC_BUDGETS, "replicates": QMC_REPLICATES, "seeds": QMC_SEEDS,
        "candidate_stream_relation": "separate_seed_streams_independent_replicates_within_rule",
        "sobol_randomization": "independent_52_bit_digital_xor_shifts_joe_kuo_d6",
        "coverage": "gaussian_and_sobol_moment_matched_256_512_1024_2048",
        "normal_transform": "acklam_inverse_normal_open_interval_midpoints",
        "budget_relation": "same_replicate_seed_by_budget_separate_moment_matching",
        "reference_definition": "average_of_two_independent_gaussian_moment_matched_rules_not_exact_truth",
        "reference_particles_per_independent_rule": reference_particles,
        "reference_rules": 2,
        "reference_standardized_mean_rms": (reference_power / count as f64).sqrt(),
        "independent_reference_relative_rms_difference": (reference_difference / reference_power).sqrt(),
        "reference_max_conditional_mean_norm2": reference_max_norm2,
        "reference_norm2_above_2_over_pi": reference_above_bound,
        "reference_max_empirical_second_moment_error": reference_second_moment_error,
        "reference_seconds": reference_seconds, "setup_seconds": setup_seconds,
        "results": rows,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn budgets_require_enough_pairs_in_both_rules() {
        assert!(valid_budget(128, 32));
        assert!(valid_budget(256, 32));
        assert!(!valid_budget(64, 32));
        assert!(!valid_budget(130, 32));
        assert!(!valid_budget(128, 0));
    }
}
