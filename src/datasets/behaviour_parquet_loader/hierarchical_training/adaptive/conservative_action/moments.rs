//! Conditional latent likelihood on Train with the joint law frozen.
use super::validation::representation::moment_matched_offsets;
use super::*;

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
