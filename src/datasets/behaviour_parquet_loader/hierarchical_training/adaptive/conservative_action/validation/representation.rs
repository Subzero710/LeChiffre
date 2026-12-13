//! Read-only projection of the joint antithetic Bayes posterior.
use super::*;

const PROJECTION_SEED: u64 = 0x4bd8_9a51_f7e2_6c03;
const LOG_2PI: f64 = 1.8378770664093453;

macro_rules! oracle_error {
    ($($arg:tt)*) => {{
        eprintln!("[representation-oracle] {}", format_args!($($arg)*));
        HierarchicalTrainingError::NonFiniteUpdate
    }};
}

// Standardized offset u=(Z-Z0)/sigma. Its conditional second moment is I
// exactly, not an empirical second moment of the integration particles.
struct Projection {
    mean: Vec<f64>,
    norm2: f64,
    variance: Vec<f64>,
}

impl Projection {
    fn new(mean: Vec<f64>) -> Result<Self, HierarchicalTrainingError> {
        let norm2 = mean.iter().map(|m| m * m).sum::<f64>();
        if mean.is_empty() || !norm2.is_finite() || norm2 >= 1.0 {
            return Err(oracle_error!(
                "projection covariance not positive definite norm2={norm2:e} dim={}",
                mean.len()
            ));
        }
        let variance = mean.iter().map(|m| 1.0 - m * m).collect();
        Ok(Self {
            mean,
            norm2,
            variance,
        })
    }

    fn log_det(&self, complete: bool) -> f64 {
        if complete {
            (-self.norm2).ln_1p()
        } else {
            self.mean.iter().map(|m| (-m * m).ln_1p()).sum()
        }
    }

    fn optimal_nll(&self, sigma: f64, complete: bool) -> f64 {
        sigma.ln() + 0.5 * (1.0 + LOG_2PI + self.log_det(complete) / self.mean.len() as f64)
    }

    fn heldout_nll(&self, truth: &[f64], sigma: f64, complete: bool) -> f64 {
        let residual = truth.iter().zip(&self.mean).map(|(z, m)| z - m);
        let quadratic = if complete {
            let norm = residual.clone().map(|r| r * r).sum::<f64>();
            let dot = residual.zip(&self.mean).map(|(r, m)| r * m).sum::<f64>();
            norm + dot * dot / (1.0 - self.norm2)
        } else {
            residual.zip(&self.variance).map(|(r, v)| r * r / v).sum()
        };
        sigma.ln() + 0.5 * (LOG_2PI + (self.log_det(complete) + quadratic) / self.mean.len() as f64)
    }

    fn sample(&self, eps: &[f64], sigma: f64, complete: bool) -> Vec<f64> {
        // Symmetric rank-one square root of I-mm^T, including m=0.
        let dot = if complete {
            self.mean.iter().zip(eps).map(|(m, e)| m * e).sum::<f64>()
                / (1.0 + (1.0 - self.norm2).sqrt())
        } else {
            0.0
        };
        self.mean
            .iter()
            .zip(&self.variance)
            .zip(eps)
            .map(|((&m, &v), &e)| sigma * (m + if complete { e - m * dot } else { v.sqrt() * e }))
            .collect()
    }
}

// A positive, equal-weight antithetic cubature with exact standardized
// second moment. Two-pass modified Gram-Schmidt of the coordinate columns
// is independent of the observation and of every likelihood. Each budget
// has its own cubature; the raw Gaussian nodes are shared by prefix.
pub(in super::super) fn moment_matched_offsets(
    raw: &[Vec<f64>],
    sigma: f64,
) -> Result<(Vec<Vec<f64>>, f64), HierarchicalTrainingError> {
    let dim = raw
        .first()
        .ok_or(HierarchicalTrainingError::InvalidConfiguration)?
        .len();
    let n = raw.len();
    if dim == 0
        || n < dim
        || !sigma.is_finite()
        || sigma <= 0.0
        || raw
            .iter()
            .any(|row| row.len() != dim || row.iter().any(|v| !v.is_finite()))
    {
        return Err(HierarchicalTrainingError::InvalidConfiguration);
    }
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(dim);
    for i in 0..dim {
        let mut col = raw.iter().map(|row| row[i] / sigma).collect::<Vec<_>>();
        for _ in 0..2 {
            for previous in &basis {
                let dot = col.iter().zip(previous).map(|(a, b)| a * b).sum::<f64>();
                for (a, b) in col.iter_mut().zip(previous) {
                    *a -= dot * b;
                }
            }
        }
        let norm = col.iter().map(|v| v * v).sum::<f64>().sqrt();
        if !norm.is_finite() || norm <= 0.0 {
            return Err(oracle_error!(
                "cubature rank failure dimension={i} norm={norm:e} pairs={n}"
            ));
        }
        for v in &mut col {
            *v /= norm;
        }
        basis.push(col);
    }
    let scale = sigma * (n as f64).sqrt();
    let nodes = (0..n)
        .map(|i| basis.iter().map(|col| scale * col[i]).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let mut error = 0.0_f64;
    for (i, _) in basis.iter().enumerate() {
        for j in 0..=i {
            let moment = nodes
                .iter()
                .map(|row| (row[i] / sigma) * (row[j] / sigma))
                .sum::<f64>()
                / n as f64;
            if !moment.is_finite() {
                return Err(oracle_error!(
                    "cubature nonfinite second moment i={i} j={j}"
                ));
            }
            error = error.max((moment - f64::from(u8::from(i == j))).abs());
        }
    }
    if error > 1e-10 {
        return Err(oracle_error!(
            "cubature second moment error={error:e} pairs={n}"
        ));
    }
    Ok((nodes, error))
}

fn means(
    reference: &[f64],
    particles: &[Vec<f64>],
    positive_offsets: &[Vec<f64>],
    sigma: f64,
) -> Result<Vec<Vec<f64>>, HierarchicalTrainingError> {
    if particles.is_empty()
        || particles.len() != 2 * positive_offsets.len()
        || !sigma.is_finite()
        || sigma <= 0.0
    {
        return Err(HierarchicalTrainingError::InvalidConfiguration);
    }
    let dim = positive_offsets[0].len();
    let mut result = vec![vec![0.0; dim]; reference.len()];
    for (pair, offset) in particles.as_chunks::<2>().0.iter().zip(positive_offsets) {
        if pair[0].len() != reference.len()
            || pair[1].len() != reference.len()
            || offset.len() != dim
        {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        for (i, &r) in reference.iter().enumerate() {
            let p = pair[0][i];
            let m = pair[1][i];
            if ![r, p, m].iter().all(|v| v.is_finite() && *v >= 0.0) {
                return Err(oracle_error!(
                    "invalid reference or ratio cell={i} reference={r:e} plus={p:e} minus={m:e}"
                ));
            }
            if r == 0.0 {
                continue; // zero represented reference mass has no weight in this integral
            }
            if (p + m - 2.0).abs() > 1e-10 {
                return Err(oracle_error!(
                    "pair ratio conservation cell={i} reference={r:e} plus={p:e} minus={m:e}"
                ));
            }
            // p and m are likelihood ratios, not rounded joint probabilities.
            let weight = (p - m) / particles.len() as f64;
            for (dst, &z) in result[i].iter_mut().zip(offset) {
                *dst += weight * (z / sigma);
            }
        }
    }
    Ok(result)
}

// Compute the expected second-cell score in the reference-relative measure.
// A positive mixture probability may be smaller than the minimum f64 even
// when the ratio is well resolved. Never materialize it before taking ln.
fn relative_cell_cross_entropy(
    truth: &[f64],
    reference: &[f64],
    ratios: &[f64],
) -> Result<f64, HierarchicalTrainingError> {
    if truth.len() != reference.len() || truth.len() != ratios.len() || truth.is_empty() {
        return Err(HierarchicalTrainingError::InvalidConfiguration);
    }
    let mut mass = 0.0;
    let mut result = 0.0;
    for (i, ((&p, &r), &ratio)) in truth.iter().zip(reference).zip(ratios).enumerate() {
        if ![p, r, ratio].iter().all(|v| v.is_finite() && *v >= 0.0) {
            return Err(oracle_error!(
                "relative predictive score invalid cell={i} truth={p:e} reference={r:e} ratio={ratio:e}"
            ));
        }
        mass += r * ratio;
        if p > 0.0 {
            if r <= 0.0 || ratio <= 0.0 {
                return Err(oracle_error!(
                    "relative predictive support mismatch cell={i} truth={p:e} reference={r:e} ratio={ratio:e}"
                ));
            }
            result -= p * (r.ln() + ratio.ln());
        }
    }
    if !result.is_finite() || !mass.is_finite() || (mass - 1.0).abs() > 1e-9 {
        return Err(oracle_error!(
            "relative predictive normalization mass={mass:e} score={result:e}"
        ));
    }
    Ok(result)
}

#[derive(Default)]
struct ProjectionBudget {
    count: usize,
    expected: [f64; 2],
    heldout: [f64; 2],
    repeat: [f64; 2],
    conditional_amortization: f64,
    cubature_information: f64,
    max_cubature_second_moment_error: f64,
    max_conditional_mean_norm2: f64,
    full_geometry: AggregateGeometry,
    diagonal_geometry: AggregateGeometry,
}

impl ProjectionBudget {
    #[allow(clippy::too_many_arguments)]
    fn add(
        &mut self,
        generator: &NeuralBehaviourGenerator,
        z0: &BehaviourProfile,
        observation: &GeneratorObservation,
        legal: &LegalActionSpace,
        action_theta: f64,
        joint_theta: f64,
        sigma: f64,
        reference: &[f64],
        positive_offsets: &[Vec<f64>],
        first_cell: usize,
        truth: &[f64],
        truth_cells: &[f64],
        q: &BehaviourPosterior,
        draws: &[Vec<f64>],
    ) -> Result<(), HierarchicalTrainingError> {
        let dim = z0.dimension();
        let (nodes, moment_error) = moment_matched_offsets(positive_offsets, sigma)?;
        self.max_cubature_second_moment_error =
            self.max_cubature_second_moment_error.max(moment_error);
        let mut particles = Vec::with_capacity(2 * nodes.len());
        for offset in &nodes {
            let kernel = generator.conservative_joint_kernel(
                z0,
                offset,
                observation,
                legal,
                action_theta,
                joint_theta,
            )?;
            let (r, _, _) = kernel.cell_distributions();
            if r.as_slice() != reference {
                return Err(oracle_error!(
                    "cubature reference mismatch context={}",
                    self.count
                ));
            }
            let (plus, minus) = kernel.cell_likelihood_ratios()?;
            for ratio in [&plus, &minus] {
                for (&weight, &v) in reference.iter().zip(ratio) {
                    if weight > 0.0 && v > 0.0 {
                        self.cubature_information += weight * v * v.ln() / (2 * nodes.len()) as f64;
                    }
                }
            }
            particles.push(plus);
            particles.push(minus);
        }
        let conditional_means = means(reference, &particles, &nodes, sigma)?;
        if draws.len() != particles.len()
            || first_cell >= reference.len()
            || reference[first_cell] <= 0.0
            || truth.len() != dim
            || q.mean().len() != dim
            || q.std().len() != dim
        {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        // Exact cell weighting (including the explicit error cell). Only the
        // conditional means are approximated by integration particles.
        let mut mean = vec![0.0; dim];
        let mut full_second = vec![0.0; dim * dim];
        let mut diagonal_second = vec![0.0; dim * dim];
        let variance = sigma * sigma;
        for (cell, (&weight, m)) in reference.iter().zip(&conditional_means).enumerate() {
            if weight == 0.0 {
                continue;
            }
            let projection = Projection::new(m.clone()).inspect_err(|_error| {
                eprintln!("[representation-oracle] moments context={} particles={} cell={cell} reference={weight:e}", self.count, particles.len());
            })?;
            self.max_conditional_mean_norm2 = self.max_conditional_mean_norm2.max(projection.norm2);
            self.expected[0] += weight * projection.optimal_nll(sigma, true);
            self.expected[1] += weight * projection.optimal_nll(sigma, false);
            for (i, &mi) in m.iter().enumerate() {
                mean[i] += weight * sigma * mi;
                full_second[i * dim + i] += weight * variance;
                for (j, &mj) in m.iter().enumerate() {
                    diagonal_second[i * dim + j] +=
                        weight * variance * if i == j { 1.0 } else { mi * mj };
                }
            }
        }
        self.full_geometry
            .add(&mean, &full_second, sigma)
            .inspect_err(|_error| {
                eprintln!(
                    "[representation-oracle] full geometry context={} particles={}",
                    self.count,
                    particles.len()
                );
            })?;
        self.diagonal_geometry
            .add(&mean, &diagonal_second, sigma)
            .inspect_err(|_error| {
                eprintln!(
                    "[representation-oracle] diagonal geometry context={} particles={}",
                    self.count,
                    particles.len()
                );
            })?;
        let projection = Projection::new(conditional_means[first_cell].clone())?;
        // Conditional cross-entropy excess of A over the fitted diagonal
        // projection, computed with the same estimated conditional moments.
        for (i, (&mu, &std)) in q.mean().iter().zip(q.std()).enumerate() {
            let u = (mu - f64::from(z0.as_slice()[i])) / sigma;
            let v = (std / sigma).powi(2);
            let target = projection.variance[i];
            if !v.is_finite() || v <= 0.0 {
                return Err(oracle_error!(
                    "student variance context={} dimension={i} variance={v:e}",
                    self.count
                ));
            }
            self.conditional_amortization += 0.5
                * ((target + (u - projection.mean[i]).powi(2)) / v - 1.0 + (v / target).ln())
                / dim as f64;
        }
        for (index, complete) in [true, false].into_iter().enumerate() {
            self.heldout[index] += projection.heldout_nll(truth, sigma, complete);
            let mut prediction = vec![0.0; reference.len()];
            for eps in draws {
                let offset = projection.sample(eps, sigma, complete);
                let kernel = generator.conservative_joint_kernel(
                    z0,
                    &offset,
                    observation,
                    legal,
                    action_theta,
                    joint_theta,
                )?;
                let (r, _, _) = kernel.cell_distributions();
                if r.as_slice() != reference {
                    return Err(oracle_error!(
                        "projection reference mismatch context={} complete={complete}",
                        self.count
                    ));
                }
                let (ratios, _) = kernel.cell_likelihood_ratios()?;
                for (dst, v) in prediction.iter_mut().zip(ratios) {
                    *dst += v / draws.len() as f64;
                }
            }
            self.repeat[index] += relative_cell_cross_entropy(truth_cells,reference,&prediction).inspect_err(|_error| {
                eprintln!("[representation-oracle] repeat context={} particles={} complete={complete}", self.count, particles.len());
            })?;
        }
        self.count += 1;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn report(
        &self,
        samples: usize,
        information: f64,
        sigma: f64,
        prior_repeat: f64,
        prior_latent: f64,
        bayes_latent: f64,
        student_latent: f64,
        bayes_repeat: f64,
        student_repeat: f64,
    ) -> Result<Value, HierarchicalTrainingError> {
        if self.count == 0 {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        let n = self.count as f64;
        let expected = self.expected.map(|x| x / n);
        let heldout = self.heldout.map(|x| x / n);
        let repeat = self.repeat.map(|x| x / n);
        let prior_entropy = sigma.ln() + 0.5 * (1.0 + LOG_2PI);
        let amortization = self.conditional_amortization / n;
        if expected
            .iter()
            .chain(&heldout)
            .chain(&repeat)
            .chain([&amortization, &information])
            .any(|v| !v.is_finite())
        {
            return Err(oracle_error!(
                "nonfinite projection report samples={samples} expected={expected:?} heldout={heldout:?} repeat={repeat:?} amortization={amortization:e} information={information:e}"
            ));
        }
        Ok(json!({"particles":samples,"contexts":self.count,
            "prior_expected_entropy_per_dimension":prior_entropy,
                        "joint_information_nats":information,
            "moment_cubature_information_nats":self.cubature_information/n,
            "max_cubature_second_moment_error":self.max_cubature_second_moment_error,
            "max_conditional_mean_norm2":self.max_conditional_mean_norm2,
            "plugin_expected_optimal_nll_per_dimension":{"full_gaussian":expected[0],"diagonal_gaussian":expected[1]},
            "plugin_diagonal_minus_full_nats_per_dimension":expected[1]-expected[0],
            "plugin_student_minus_diagonal_conditional_nats_per_dimension":amortization,
            "heldout_latent_nll_per_dimension":{"prior":prior_latent,"bayes":bayes_latent,"full_gaussian":heldout[0],"diagonal_gaussian":heldout[1],"student":student_latent},
            "heldout_gaps_nats_per_dimension":{"full_minus_bayes":heldout[0]-bayes_latent,"diagonal_minus_full":heldout[1]-heldout[0],"student_minus_diagonal":student_latent-heldout[1]},
            "repeat_expected_cell_nll":{"prior":prior_repeat,"bayes":bayes_repeat,"full_gaussian":repeat[0],"diagonal_gaussian":repeat[1],"student":student_repeat},
            "repeat_gain_nats":{"bayes":prior_repeat-bayes_repeat,"full_gaussian":prior_repeat-repeat[0],"diagonal_gaussian":prior_repeat-repeat[1],"student":prior_repeat-student_repeat},
            "aggregate_geometry":{"full_gaussian":projection_geometry(&self.full_geometry)?,"diagonal_gaussian":projection_geometry(&self.diagonal_geometry)?}}))
    }
}

fn projection_geometry(geometry: &AggregateGeometry) -> Result<Value, HierarchicalTrainingError> {
    let mut report = geometry.report()?;
    let object = report
        .as_object_mut()
        .ok_or(HierarchicalTrainingError::InvalidConfiguration)?;
    object.remove("conditional_draws_per_legal_action");
    object.remove("seed");
    Ok(report)
}

pub(super) struct RepresentationOracle {
    full: ProjectionBudget,
    half: ProjectionBudget,
    noise: NoiseStream,
}

impl RepresentationOracle {
    pub(super) fn new() -> Result<Self, HierarchicalTrainingError> {
        Ok(Self {
            full: ProjectionBudget::default(),
            half: ProjectionBudget::default(),
            noise: NoiseStream::new(PROJECTION_SEED)?,
        })
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn add(
        &mut self,
        generator: &NeuralBehaviourGenerator,
        z0: &BehaviourProfile,
        observation: &GeneratorObservation,
        legal: &LegalActionSpace,
        action_theta: f64,
        joint_theta: f64,
        sigma: f64,
        reference: &[f64],
        positive_offsets: &[Vec<f64>],
        first_cell: usize,
        truth: &BehaviourProfile,
        truth_cells: &[f64],
        q: &BehaviourPosterior,
    ) -> Result<(), HierarchicalTrainingError> {
        let standardized = truth
            .as_slice()
            .iter()
            .zip(z0.as_slice())
            .map(|(&z, &c)| (f64::from(z) - f64::from(c)) / sigma)
            .collect::<Vec<_>>();
        let draws = (0..2 * positive_offsets.len())
            .map(|_| self.noise.sample(z0.dimension()))
            .collect::<Vec<_>>();
        self.full.add(
            generator,
            z0,
            observation,
            legal,
            action_theta,
            joint_theta,
            sigma,
            reference,
            positive_offsets,
            first_cell,
            &standardized,
            truth_cells,
            q,
            &draws,
        )?;
        self.half.add(
            generator,
            z0,
            observation,
            legal,
            action_theta,
            joint_theta,
            sigma,
            reference,
            &positive_offsets[..positive_offsets.len() / 2],
            first_cell,
            &standardized,
            truth_cells,
            q,
            &draws[..draws.len() / 2],
        )?;
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn report(
        &self,
        samples: usize,
        dim: usize,
        sigma: f64,
        full_info: f64,
        half_info: f64,
        prior_repeat: f64,
        prior_latent: f64,
        bayes_latent: f64,
        student_latent: f64,
        full_bayes_repeat: f64,
        half_bayes_repeat: f64,
        full_student_repeat: f64,
        half_student_repeat: f64,
    ) -> Result<Value, HierarchicalTrainingError> {
        let mut full = self.full.report(
            samples,
            full_info,
            sigma,
            prior_repeat,
            prior_latent,
            bayes_latent,
            student_latent,
            full_bayes_repeat,
            full_student_repeat,
        )?;
        let mut half = self.half.report(
            samples / 2,
            half_info,
            sigma,
            prior_repeat,
            prior_latent,
            bayes_latent,
            student_latent,
            half_bayes_repeat,
            half_student_repeat,
        )?;
        for report in [&mut full, &mut half] {
            let info = report["joint_information_nats"]
                .as_f64()
                .ok_or(HierarchicalTrainingError::NonFiniteUpdate)?;
            let cubature_info = report["moment_cubature_information_nats"]
                .as_f64()
                .ok_or(HierarchicalTrainingError::NonFiniteUpdate)?;
            let prior_entropy = sigma.ln() + 0.5 * (1.0 + LOG_2PI);
            let bayes_entropy = prior_entropy - info / dim as f64;
            let full_nll = report["plugin_expected_optimal_nll_per_dimension"]["full_gaussian"]
                .as_f64()
                .ok_or(HierarchicalTrainingError::NonFiniteUpdate)?;
            report["bayes_expected_entropy_per_dimension"] = json!(bayes_entropy);
            report["plugin_full_minus_bayes_nats_per_dimension"] = json!(full_nll - bayes_entropy);
            report["plugin_full_minus_cubature_information_reference_nats_per_dimension"] =
                json!(full_nll - (prior_entropy - cubature_info / dim as f64));
        }
        Ok(
            json!({"definition":"antithetic_moment_matched_cubature_independent_truth_projection_oracle_v2",
            "latent_dimension":dim,"projection_noise_seed":PROJECTION_SEED,
            "moments":"equal_weight_moment_matched_antithetic_cubature_reevaluated_likelihoods_exact_conditional_second_moment",
            "moment_budget_relation":"shared_raw_gaussian_prefix_separately_orthogonalized_nodes_not_nested",
            "bayes_information_reference":"ordinary_gaussian_antithetic_mc_unchanged",
            "cubature_information_reference":"finite_cubature_information_gaussian_prior_entropy_plugin_not_discrete_entropy",
            "plugin_expected_scores":"reference_cell_weighted_in_sample_moments_not_unbiased_bounds",
            "heldout_scores":"same_independent_synthetic_truth_and_first_observation_as_student_and_bayes",
            "aggregate_geometry":"reference_cell_weighted_including_error_cell_no_recentering",
            "full":full,"half":half}),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn antithetic_mean_and_projection_covariance() {
        let r = [0.5, 0.5];
        let p = vec![vec![1.5, 0.5], vec![0.5, 1.5]];
        let offsets = vec![vec![0.15, 0.075]];
        let m = means(&r, &p, &offsets, 0.15).unwrap();
        assert_eq!(m, vec![vec![0.5, 0.25], vec![-0.5, -0.25]]);
        let g = Projection::new(m[0].clone()).unwrap();
        let a = g.sample(&[1.0, 0.0], 1.0, true);
        let b = g.sample(&[0.0, 1.0], 1.0, true);
        for i in 0..2 {
            for j in 0..2 {
                let cov = (a[i] - g.mean[i]) * (a[j] - g.mean[j])
                    + (b[i] - g.mean[i]) * (b[j] - g.mean[j]);
                let target = (if i == j { 1.0 } else { 0.0 }) - g.mean[i] * g.mean[j];
                assert!((cov - target).abs() < 1e-14);
            }
        }
        assert!(g.optimal_nll(0.15, true) < g.optimal_nll(0.15, false));
        assert!(Projection::new(vec![1.0, 0.0]).is_err());
    }

    #[test]
    fn relative_predictive_score_preserves_subnormal_support() {
        let tiny = f64::from_bits(1);
        assert_eq!(tiny / 512.0, 0.0);
        assert_eq!(tiny * 0.25, 0.0);
        let p = [1.0, tiny];
        let r = [1.0, tiny];
        let score = relative_cell_cross_entropy(&p, &r, &[1.0, 0.25]).unwrap();
        assert!(score.is_finite() && score > 0.0);
        assert!(relative_cell_cross_entropy(&p, &r, &[1.0, 0.0]).is_err());
        let m = means(&[tiny], &[vec![1.5], vec![0.5]], &[vec![0.15]], 0.15).unwrap();
        assert_eq!(m, vec![vec![0.5]]);
    }

    #[test]
    fn moment_matched_cubature_keeps_projection_positive() {
        let raw = vec![
            vec![3.0, 1.0],
            vec![2.0, -1.0],
            vec![1.0, 2.0],
            vec![3.0, 2.0],
        ];
        let ratios = (0..raw.len())
            .flat_map(|_| [vec![1.99, 0.01], vec![0.01, 1.99]])
            .collect::<Vec<_>>();
        let before = means(&[0.5, 0.5], &ratios, &raw, 1.0).unwrap();
        assert!(Projection::new(before[0].clone()).is_err());
        let (nodes, error) = moment_matched_offsets(&raw, 1.0).unwrap();
        assert!(error < 1e-14);
        let after = means(&[0.5, 0.5], &ratios, &nodes, 1.0).unwrap();
        assert!(Projection::new(after[0].clone()).is_ok());
        assert!(moment_matched_offsets(&raw[..1], 1.0).is_err());
    }

    #[test]
    fn zero_mean_projection_is_prior() {
        let p = Projection::new(vec![0.0; 2]).unwrap();
        assert_eq!(
            p.sample(&[0.25, -0.5], 0.15, true),
            p.sample(&[0.25, -0.5], 0.15, false)
        );
        assert_eq!(
            p.heldout_nll(&[0.25, -0.5], 0.15, true),
            p.heldout_nll(&[0.25, -0.5], 0.15, false)
        );
    }
}
