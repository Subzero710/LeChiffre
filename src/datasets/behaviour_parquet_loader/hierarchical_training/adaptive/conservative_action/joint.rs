//! Joint Mirror with an immutable action parent and an Analyzer-only continuation.
use super::*;

#[derive(Clone, Copy)]
pub(super) struct JointRequest<'a> {
    pub(super) previous: Option<&'a Value>,
    pub(super) initial_gain: f64,
    pub(super) rate: f64,
    pub(super) epochs: usize,
    pub(super) freeze_gain: bool,
    pub(super) moment_particles: Option<usize>,
    pub(super) sobol_reference_particles: Option<usize>,
}

const JOINT_FORMAT: &str = "lechiffre.behavioural.conservative-joint-mirror-experiment.v1";
const FIXED_FORMAT: &str = "lechiffre.behavioural.conservative-joint-analyzer-experiment.v1";
const MOMENT_FORMAT: &str = "lechiffre.behavioural.conservative-joint-moments-experiment.v1";

fn gain_state(gain: GainAdam) -> Value {
    json!({"log_gain": gain.theta, "adam_m": gain.m, "adam_v": gain.v, "adam_steps": gain.steps})
}

// The joint history remains unchanged. Analyzer-only epochs have a separate
// counter, so no fictitious joint Adam step is needed to resume this phase.
fn fixed_history_steps(
    reports: &[Value],
    steps_per_epoch: u64,
    joint_analyzer_steps: u64,
    gain: GainAdam,
    train_count: usize,
) -> Result<u64, HierarchicalTrainingError> {
    let invalid = || {
        HierarchicalTrainingError::InvalidCheckpoint(
            "inconsistent fixed joint Analyzer history".into(),
        )
    };
    let mut steps = joint_analyzer_steps;
    for (index, report) in reports.iter().enumerate() {
        let epoch =
            u64::try_from(index + 1).map_err(|_| HierarchicalTrainingError::CountOverflow)?;
        steps = steps
            .checked_add(steps_per_epoch)
            .ok_or(HierarchicalTrainingError::CountOverflow)?;
        if report["epoch"].as_u64() != Some(epoch)
            || report["train_decisions"].as_u64() != Some(train_count as u64)
            || report["joint_optimizer_steps_cumulative"].as_u64() != Some(gain.steps)
            || report["analyzer_optimizer_steps_cumulative"].as_u64() != Some(steps)
            || report["joint_gain"].as_f64().is_none_or(|v| {
                !v.is_finite() || (v - gain.theta.exp()).abs() > 1e-12 * gain.theta.exp()
            })
            || [
                "latent_nll_per_dimension",
                "prior_latent_nll_per_dimension",
                "latent_nll_gain_per_dimension",
                "train_joint_information_nats",
            ]
            .iter()
            .any(|key| report[*key].as_f64().is_none_or(|v| !v.is_finite()))
        {
            return Err(invalid());
        }
    }
    Ok(steps)
}

impl HierarchicalTrainer {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_joint_mirror<P: ExactLegalityProvider>(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        baseline: &PlayerBaseline,
        prior: &BehaviourPosterior,
        train: &TrainSet,
        mut metadata: Value,
        parent: &Value,
        parent_analyzer: NeuralBehaviourAnalyzer,
        parent_adam: AnalyzerAdam,
        action_gain: GainAdam,
        parent_noise: NoiseStream,
        request: JointRequest<'_>,
        samples: usize,
        stride: usize,
        provider: &mut P,
    ) -> Result<Value, HierarchicalTrainingError> {
        if !request.initial_gain.is_finite()
            || request.initial_gain <= 0.0
            || !request.rate.is_finite()
            || request.rate <= 0.0
            || (request.previous.is_none() && request.epochs == 0)
            || (request.freeze_gain && (request.previous.is_none() || request.epochs == 0))
        {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        let sigma = prior.std()[0];
        let z0 = baseline.profile();
        let dim = z0.dimension();
        let parent_steps = parent_adam.steps();
        let parent_fingerprint = checkpoint_fingerprint(&serde_json::to_vec(parent)?);
        let frozen_id = self.frozen_state_id()?;
        let source_id = self.model_id()?;
        let prior_contract = parent["prior_contract_id"]
            .as_str()
            .ok_or(HierarchicalTrainingError::InvalidConfiguration)?;
        let moment_parent = request
            .previous
            .is_some_and(|p| p["format"].as_str() == Some(MOMENT_FORMAT));
        let fixed_parent = moment_parent
            || request
                .previous
                .is_some_and(|p| p["format"].as_str() == Some(FIXED_FORMAT));
        if fixed_parent
            && request.epochs > 0
            && (!request.freeze_gain || moment_parent != request.moment_particles.is_some())
        {
            return Err(HierarchicalTrainingError::InvalidPhaseOrHistory);
        }
        if request
            .moment_particles
            .is_some_and(|n| !request.freeze_gain || !moments::valid_budget(n, dim))
        {
            return Err(HierarchicalTrainingError::InvalidConfiguration);
        }
        metadata["format"] = json!(if moment_parent {
            MOMENT_FORMAT
        } else if fixed_parent {
            FIXED_FORMAT
        } else {
            JOINT_FORMAT
        });
        if moment_parent {
            let previous = request
                .previous
                .ok_or(HierarchicalTrainingError::InvalidConfiguration)?;
            let n = usize::try_from(
                unsigned(&previous["moment_training_particles"])
                    .map_err(HierarchicalTrainingError::InvalidCheckpoint)?,
            )
            .map_err(|_| HierarchicalTrainingError::CountOverflow)?;
            if !moments::valid_budget(n, dim)
                || request
                    .moment_particles
                    .is_some_and(|requested| requested != n)
            {
                return Err(HierarchicalTrainingError::InvalidConfiguration);
            }
            metadata["moment_training_particles"] = json!(n);
        }
        metadata["law"] = json!("conservative_joint_cell_coupling_v1");
        metadata["specialized_components"] = json!(["action", "sizing", "timing"]);
        metadata["reference_conditional_components"] = json!(["timing_within_response_cell"]);
        metadata["action_parent_fingerprint"] = json!(parent_fingerprint);
        metadata["action_parent_optimizer_steps"] = json!(parent_steps);
        metadata["action_gain_log"] = json!(action_gain.theta);
        metadata["initial_joint_gain"] = json!(request.initial_gain);
        metadata["joint_learning_rate"] = json!(request.rate);
        let invalid = |message: &str| HierarchicalTrainingError::InvalidCheckpoint(message.into());
        let mut analyzer_reports = Vec::new();
        if fixed_parent {
            let previous = request
                .previous
                .ok_or_else(|| invalid("missing fixed joint parent"))?;
            let fingerprint = previous["fixed_joint_parent_fingerprint"]
                .as_str()
                .filter(|s| s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                .ok_or_else(|| invalid("invalid fixed joint parent fingerprint"))?;
            metadata["fixed_joint_parent_fingerprint"] = json!(fingerprint);
            metadata["fixed_joint_gain_state"] = previous["fixed_joint_gain_state"].clone();
            analyzer_reports = previous["analyzer_epochs"]
                .as_array()
                .filter(|v| !v.is_empty())
                .ok_or_else(|| invalid("missing fixed joint Analyzer history"))?
                .clone();
        }
        let (mut analyzer, mut adam, mut gain, mut noise, mut reports) = match request.previous {
            None => (
                parent_analyzer.clone(),
                parent_adam,
                GainAdam {
                    theta: request.initial_gain.ln(),
                    ..GainAdam::default()
                },
                parent_noise,
                Vec::new(),
            ),
            Some(previous) => {
                let expected = metadata
                    .as_object()
                    .ok_or_else(|| invalid("invalid joint metadata"))?;
                let actual = previous
                    .as_object()
                    .ok_or_else(|| invalid("invalid joint checkpoint"))?;
                if actual.len() != expected.len() + 3 + usize::from(fixed_parent)
                    || expected
                        .iter()
                        .any(|(key, value)| actual.get(key) != Some(value))
                    || !actual.contains_key("validation")
                {
                    return Err(invalid("joint checkpoint parent/contract mismatch"));
                }
                let state = &previous["state"];
                exact_keys(
                    state,
                    &[
                        "analyzer",
                        "analyzer_adam",
                        "joint_gain_log",
                        "joint_gain_adam_m",
                        "joint_gain_adam_v",
                        "joint_gain_adam_steps",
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
                    theta: number(&state["joint_gain_log"])
                        .map_err(HierarchicalTrainingError::InvalidCheckpoint)?,
                    m: number(&state["joint_gain_adam_m"])
                        .map_err(HierarchicalTrainingError::InvalidCheckpoint)?,
                    v: number(&state["joint_gain_adam_v"])
                        .map_err(HierarchicalTrainingError::InvalidCheckpoint)?,
                    steps: unsigned(&state["joint_gain_adam_steps"])
                        .map_err(HierarchicalTrainingError::InvalidCheckpoint)?,
                };
                if gain.v < 0.0
                    || gain.steps == 0
                    || !gain.theta.exp().is_finite()
                    || gain.theta.exp() <= 0.0
                    || analyzer.fixed_prior() != Some((sigma, prior_contract))
                    || analyzer.latent_config().dimension() != dim
                    || analyzer.parameters().state.output_width()
                        != parent_analyzer.parameters().state.output_width()
                    || state["analyzer_adam"]["learning_rate"]
                        != parent["state"]["analyzer_adam"]["learning_rate"]
                {
                    return Err(invalid("invalid joint optimizer or Analyzer contract"));
                }
                let noise = NoiseStream::new(
                    unsigned(&state["training_rng_state"])
                        .map_err(HierarchicalTrainingError::InvalidCheckpoint)?,
                )?;
                let reports = previous["train_epochs"]
                    .as_array()
                    .filter(|v| !v.is_empty())
                    .ok_or_else(|| invalid("missing joint history"))?
                    .clone();
                (analyzer, adam, gain, noise, reports)
            }
        };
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
        for (index, report) in reports.iter().enumerate() {
            let epoch =
                u64::try_from(index + 1).map_err(|_| HierarchicalTrainingError::CountOverflow)?;
            let steps = steps_per_epoch
                .checked_mul(epoch)
                .ok_or(HierarchicalTrainingError::CountOverflow)?;
            if report["epoch"].as_u64() != Some(epoch)
                || report["train_decisions"].as_u64() != Some(train.count as u64)
                || report["joint_optimizer_steps_cumulative"].as_u64() != Some(steps)
                || report["analyzer_optimizer_steps_cumulative"].as_u64()
                    != parent_steps.checked_add(steps)
                || [
                    "joint_gain",
                    "latent_nll_per_dimension",
                    "prior_latent_nll_per_dimension",
                    "latent_nll_gain_per_dimension",
                    "train_joint_information_nats",
                ]
                .iter()
                .any(|key| report[*key].as_f64().is_none_or(|v| !v.is_finite()))
            {
                return Err(invalid("inconsistent joint epoch history"));
            }
        }
        let expected = steps_per_epoch
            .checked_mul(
                u64::try_from(reports.len())
                    .map_err(|_| HierarchicalTrainingError::CountOverflow)?,
            )
            .ok_or(HierarchicalTrainingError::CountOverflow)?;
        if gain.steps != expected {
            return Err(invalid("joint step count mismatch"));
        }
        let joint_analyzer_steps = parent_steps
            .checked_add(gain.steps)
            .ok_or(HierarchicalTrainingError::CountOverflow)?;
        let expected_analyzer_steps = fixed_history_steps(
            &analyzer_reports,
            steps_per_epoch,
            joint_analyzer_steps,
            gain,
            train.count,
        )?;
        if moment_parent
            && analyzer_reports.iter().any(|r| {
                r["supervision"].as_str() != Some("reference_response_conditional_moment_cubature")
                    || r["moment_supervision"]["full_particles"]
                        != metadata["moment_training_particles"]
                    || r["moment_supervision"]["contexts"].as_u64() != Some(train.count as u64)
            })
        {
            return Err(invalid("inconsistent moment supervision history"));
        }
        if adam.steps() != expected_analyzer_steps {
            return Err(invalid("Analyzer step count mismatch"));
        }
        let frozen_gain_state = gain_state(gain);
        if fixed_parent && metadata["fixed_joint_gain_state"] != frozen_gain_state {
            return Err(invalid("fixed joint gain or Adam state mismatch"));
        }
        if request.freeze_gain && !fixed_parent {
            let previous = request
                .previous
                .ok_or_else(|| invalid("missing joint parent"))?;
            metadata["format"] = json!(if request.moment_particles.is_some() {
                MOMENT_FORMAT
            } else {
                FIXED_FORMAT
            });
            if let Some(n) = request.moment_particles {
                metadata["moment_training_particles"] = json!(n);
            }
            metadata["fixed_joint_parent_fingerprint"] =
                json!(checkpoint_fingerprint(&serde_json::to_vec(previous)?));
            metadata["fixed_joint_gain_state"] = frozen_gain_state.clone();
        }
        if let Some(last) = reports.last() {
            let reported_gain = last["joint_gain"]
                .as_f64()
                .ok_or_else(|| invalid("missing joint gain"))?;
            if (reported_gain - gain.theta.exp()).abs() > 1e-12 * gain.theta.exp() {
                return Err(invalid("joint gain history mismatch"));
            }
        }
        if let Some(reference_particles) = request.sobol_reference_particles {
            if request.epochs != 0
                || request.freeze_gain
                || request.moment_particles.is_some()
                || !moment_parent
            {
                return Err(HierarchicalTrainingError::InvalidConfiguration);
            }
            let report = moments::diagnose_sobol(
                &self.generator,
                z0,
                train,
                action_gain.theta,
                gain.theta,
                sigma,
                reference_particles,
                stride,
            )?;
            if self.frozen_state_id()? != frozen_id
                || self.model_id()? != source_id
                || analyzer.fixed_prior() != Some((sigma, prior_contract))
            {
                return Err(HierarchicalTrainingError::InvalidPhaseOrHistory);
            }
            metadata["format"] =
                json!("lechiffre.behavioural.conservative-joint-sobol-diagnostic.v1");
            metadata["input_checkpoint_fingerprint"] =
                json!(checkpoint_fingerprint(&serde_json::to_vec(
                    request
                        .previous
                        .ok_or(HierarchicalTrainingError::InvalidConfiguration)?
                )?));
            metadata["joint_gain_log"] = json!(gain.theta);
            metadata["analyzer_optimizer_steps"] = json!(adam.steps());
            metadata["joint_optimizer_steps"] = json!(gain.steps);
            metadata["sobol_diagnostic"] = report;
            return Ok(metadata);
        }
        let start = if request.freeze_gain {
            analyzer_reports.len()
        } else {
            reports.len()
        };
        let end = start
            .checked_add(request.epochs)
            .ok_or(HierarchicalTrainingError::CountOverflow)?;
        for epoch in start..end {
            let phase = if request.moment_particles.is_some() {
                "fixed-joint-moments"
            } else if request.freeze_gain {
                "fixed-joint-analyzer"
            } else {
                "joint"
            };
            eprintln!("[joint-trace] Train phase={phase} epoch={}", epoch + 1);
            let expected_adam = adam
                .steps()
                .checked_add(steps_per_epoch)
                .ok_or(HierarchicalTrainingError::CountOverflow)?;
            let mut nll = 0.0;
            let mut prior_nll = 0.0;
            let mut information = 0.0;
            let mut moment_audit = moments::MomentAudit::default();
            for rows in population.chunks(self.optimization.blueprint_batch_decisions) {
                eprintln!(
                    "[joint-trace] Train phase={phase} epoch={} analyzer_steps={} joint_steps={} joint_gain={:e}",
                    epoch + 1,
                    adam.steps(),
                    gain.steps,
                    gain.theta.exp()
                );
                let mut batch = AnalyzerGradientBatch::new(&analyzer);
                let mut gradient = 0.0;
                for (observation, legal) in rows.iter().copied() {
                    if let Some(particles) = request.moment_particles {
                        let (loss, base, info) = moment_audit.accumulate(
                            &self.generator,
                            &analyzer,
                            &mut batch,
                            baseline,
                            observation,
                            legal,
                            action_gain.theta,
                            gain.theta,
                            sigma,
                            particles,
                            &mut noise,
                        )?;
                        nll += loss;
                        prior_nll += base;
                        information += info;
                        continue;
                    }
                    let eps = noise.sample(dim);
                    let truth = prior.sample(&eps)?;
                    let kernel = self.generator.conservative_joint_kernel(
                        z0,
                        &offsets(&eps, sigma),
                        observation,
                        legal,
                        action_gain.theta,
                        gain.theta,
                    )?;
                    information += kernel.statistics()?[2];
                    let base_nll = latent_nll(prior, &truth);
                    prior_nll += base_nll;
                    // Exact action enumeration; conditional cell and timing draws
                    // from the executable joint law. The joint phase also uses
                    // a score-function gradient with a latent-only baseline.
                    for (i, &kind) in ACTIONS.iter().enumerate() {
                        let weight = kernel.action_probabilities()[i];
                        if weight == 0.0 {
                            continue;
                        }
                        let (y, score_gradient) = kernel.sample_conditioned(
                            observation,
                            legal,
                            kind,
                            noise.uniform(),
                            noise.uniform(),
                        )?;
                        let loss = batch.accumulate_weighted_fixed_prior_encoded(
                            &analyzer, baseline, &y, &truth, weight,
                        )?;
                        nll += weight * loss;
                        if !request.freeze_gain {
                            gradient += weight * score_gradient * (loss - base_nll);
                        }
                    }
                }
                let contexts = rows.len() as f64;
                let scale = batch.len() as f64 / contexts;
                batch.scale_gradient(scale);
                adam.apply_decision_batch(&mut analyzer, batch)?;
                if !request.freeze_gain {
                    gain.update(gradient / contexts, request.rate)?;
                }
            }
            if ![nll, prior_nll, information].iter().all(|v| v.is_finite())
                || adam.steps() != expected_adam
                || (!request.freeze_gain
                    && Some(adam.steps()) != parent_steps.checked_add(gain.steps))
            {
                return Err(HierarchicalTrainingError::NonFiniteUpdate);
            }
            let n = train.count as f64;
            let mut report = json!({"epoch": epoch + 1, "train_decisions": train.count,
                "joint_optimizer_steps_cumulative": gain.steps, "analyzer_optimizer_steps_cumulative": adam.steps(),
                "joint_gain": gain.theta.exp(), "latent_nll_per_dimension": nll/n,
                "prior_latent_nll_per_dimension": prior_nll/n, "latent_nll_gain_per_dimension": (prior_nll-nll)/n,
                "train_joint_information_nats": information/n});
            if let Some(particles) = request.moment_particles {
                report["supervision"] = json!("reference_response_conditional_moment_cubature");
                report["moment_supervision"] = moment_audit.report(particles)?;
            }
            if request.freeze_gain {
                analyzer_reports.push(report);
            } else {
                reports.push(report);
            }
        }
        if (fixed_parent || request.freeze_gain) && gain_state(gain) != frozen_gain_state {
            return Err(HierarchicalTrainingError::InvalidPhaseOrHistory);
        }
        eprintln!(
            "[joint-trace] Validation analyzer_steps={} joint_steps={} joint_gain={:e}",
            adam.steps(),
            gain.steps,
            gain.theta.exp()
        );
        let validation = self.evaluate_joint_mirror(
            dataset,
            partitions,
            baseline,
            prior,
            &parent_analyzer,
            &analyzer,
            action_gain.theta,
            gain.theta,
            samples,
            stride,
            request.epochs == 0,
            provider,
        )?;
        if self.frozen_state_id()? != frozen_id
            || self.model_id()? != source_id
            || analyzer.fixed_prior() != Some((sigma, prior_contract))
        {
            return Err(HierarchicalTrainingError::InvalidPhaseOrHistory);
        }
        metadata["state"] = json!({"analyzer": analyzer.checkpoint_value(), "analyzer_adam": adam.checkpoint_value(),
            "joint_gain_log": gain.theta, "joint_gain_adam_m": gain.m, "joint_gain_adam_v": gain.v,
            "joint_gain_adam_steps": gain.steps, "training_rng_state": noise.state});
        metadata["train_epochs"] = json!(reports);
        if fixed_parent || request.freeze_gain {
            metadata["analyzer_epochs"] = json!(analyzer_reports);
        }
        metadata["validation"] = validation;
        Ok(metadata)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_history_tracks_only_analyzer_updates() {
        let gain = GainAdam {
            theta: 8.0,
            m: 0.1,
            v: 0.2,
            steps: 1586,
        };
        let row = json!({"epoch": 1, "train_decisions": 202912,
            "joint_optimizer_steps_cumulative": 1586, "analyzer_optimizer_steps_cumulative": 3965,
            "joint_gain": gain.theta.exp(), "latent_nll_per_dimension": -0.48,
            "prior_latent_nll_per_dimension": -0.47, "latent_nll_gain_per_dimension": 0.01,
            "train_joint_information_nats": 0.44});
        assert_eq!(
            fixed_history_steps(std::slice::from_ref(&row), 793, 3172, gain, 202912).unwrap(),
            3965
        );
        for (key, wrong) in [
            ("joint_optimizer_steps_cumulative", json!(2379)),
            ("analyzer_optimizer_steps_cumulative", json!(3172)),
            ("joint_gain", json!(1.0)),
            ("epoch", json!(2)),
        ] {
            let mut bad = row.clone();
            bad[key] = wrong;
            assert!(fixed_history_steps(&[bad], 793, 3172, gain, 202912).is_err());
        }
        let mut second = row.clone();
        second["epoch"] = json!(2);
        second["analyzer_optimizer_steps_cumulative"] = json!(4758);
        assert_eq!(
            fixed_history_steps(&[row, second], 793, 3172, gain, 202912).unwrap(),
            4758
        );
    }
}
