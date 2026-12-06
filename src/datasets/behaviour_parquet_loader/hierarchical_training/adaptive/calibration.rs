use super::*;
use metrics::{Scores, adaptation_description, line, peak_rss_kib};
use replay::{ReplaySelection, ReplaySubject};

#[derive(Clone, Copy, Default)]
struct SpeedPoint {
    scores: Scores,
    latent_step: f64,
    latent_net: f64,
    latent_path: f64,
    behavior_step: [f64; 2],
    behavior_net: [f64; 2],
    behavior_path: [f64; 2],
    limited: f64,
    seconds: f64,
}

impl SpeedPoint {
    fn accumulate(&mut self, point: Self, average: f64) {
        self.scores.add(point.scores);
        self.latent_step += average * point.latent_step;
        self.latent_net += average * point.latent_net;
        self.latent_path += average * point.latent_path;
        axpy(&mut self.behavior_step, &point.behavior_step, average);
        axpy(&mut self.behavior_net, &point.behavior_net, average);
        axpy(&mut self.behavior_path, &point.behavior_path, average);
        self.limited += average * point.limited;
        self.seconds += average * point.seconds;
    }

    fn value(
        self,
        prefix: usize,
        origin: Self,
        previous: Self,
        b100: Self,
        b100_origin: Self,
    ) -> Value {
        let own_gain = self.scores.changes(origin.scores);
        let reference_gain = b100.scores.changes(b100_origin.scores);
        let relative_step = self
            .behavior_step
            .into_iter()
            .zip(b100.behavior_step)
            .map(|(observed, historical)| (historical > 0.0).then(|| observed / historical))
            .collect::<Vec<_>>();
        json!({
            "observed_hands": prefix,
            "query": self.scores.value(),
            "query_gain_since_z0": own_gain,
            "query_gain_over_previous_prefix": self.scores.changes(previous.scores),
            "query_gain_over_b100_same_prefix": self.scores.changes(b100.scores),
            "b100_query_gain_since_its_z0": reference_gain,
            "mean_realized_latent_step_prior_units": self.latent_step,
            "mean_latent_net_prior_units": self.latent_net,
            "mean_latent_path_length_prior_units": self.latent_path,
            "behavior": {
                "train_reference": {"mean_step": self.behavior_step[0], "mean_net": self.behavior_net[0],
                    "mean_path_length": self.behavior_path[0], "mean_step_ratio_vs_b100": relative_step[0]},
                "validation": {"mean_step": self.behavior_step[1], "mean_net": self.behavior_net[1],
                    "mean_path_length": self.behavior_path[1], "mean_step_ratio_vs_b100": relative_step[1]},
            },
            "limit_frequency": (prefix > 0).then_some(self.limited),
            "mean_update_seconds": self.seconds,
        })
    }
}

fn predict_on_panels(
    probes: [&[JointProbe]; 2],
    trainer: &HierarchicalTrainer,
    profile: &BehaviourProfile,
) -> Result<[Vec<JointPrediction>; 2], HierarchicalTrainingError> {
    Ok([
        predictions(probes[0], &trainer.generator, profile)?,
        predictions(probes[1], &trainer.generator, profile)?,
    ])
}

fn speed_curve(
    trainer: &HierarchicalTrainer,
    adapter: &PlayerBaselineAdapter,
    subject: &ReplaySubject,
    plan: &ReplaySelection,
) -> Result<Vec<SpeedPoint>, HierarchicalTrainingError> {
    let probes = [
        plan.panels[0].probes.as_slice(),
        plan.panels[1].probes.as_slice(),
    ];
    let z0 = trainer.blueprint.centre();
    let std = trainer.blueprint.prior_std();
    let origin = predict_on_panels(probes, trainer, z0)?;
    let query = subject
        .query
        .iter()
        .flat_map(|hand| &hand.decisions)
        .collect::<Vec<_>>();
    let (scores, reference) = Scores::measure(&trainer.generator, z0, &query, &[])?;
    let mut points = vec![SpeedPoint {
        scores,
        ..SpeedPoint::default()
    }];
    let mut state = adapter.initialize_player();
    let mut last = predict_on_panels(probes, trainer, z0)?;
    let mut behavior_path = [0.0; 2];
    let mut latent_path = 0.0;
    for hand in &subject.support[..plan.max_prefix] {
        let prior = state.baseline().profile().clone();
        let clock = Instant::now();
        let update =
            adapter.adapt_hand(&mut state, &trainer.generator, hand.rank, &hand.decisions)?;
        let seconds = clock.elapsed().as_secs_f64();
        let current = state.baseline().profile();
        let current_policy = predict_on_panels(probes, trainer, current)?;
        let behavior_step = std::array::from_fn(|i| {
            mean_distance(probes[i], &last[i], &current_policy[i])
                .squared()
                .sqrt()
        });
        let behavior_net = std::array::from_fn(|i| {
            mean_distance(probes[i], &origin[i], &current_policy[i])
                .squared()
                .sqrt()
        });
        axpy(&mut behavior_path, &behavior_step, 1.0);
        let (scores, _) = Scores::measure(&trainer.generator, current, &query, &reference)?;
        let latent_step = latent_distance(&prior, current, std);
        latent_path += latent_step;
        points.push(SpeedPoint {
            scores,
            latent_step,
            latent_net: latent_distance(z0, current, std),
            latent_path,
            behavior_step,
            behavior_net,
            behavior_path,
            limited: if update.step_limited { 1.0 } else { 0.0 },
            seconds,
        });
        last = current_policy;
    }
    Ok(points)
}

fn curve_values(curve: &[SpeedPoint], b100: &[SpeedPoint]) -> Vec<Value> {
    let mut previous = curve[0];
    curve
        .iter()
        .zip(b100)
        .enumerate()
        .map(|(n, (&point, &reference))| {
            let value = point.value(n, curve[0], previous, reference, b100[0]);
            previous = point;
            value
        })
        .collect()
}

impl HierarchicalTrainer {
    /// Validation-only sensitivity study on one frozen V14 model and one
    /// historical V13 B100. Each policy uses the exact same replay selection.
    #[allow(clippy::too_many_arguments)]
    pub fn write_adaptive_radius_calibration<P: ExactLegalityProvider, W: Write>(
        &self,
        b100: &Self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        chronology: &VerifiedHandChronology,
        config: &AdaptiveBlueprintConfig,
        replay: &AdaptiveReplayConfig,
        radius_multipliers: &[f64],
        provider: &mut P,
        writer: &mut W,
    ) -> Result<(), HierarchicalTrainingError> {
        let bad = HierarchicalTrainingError::InvalidAdaptiveCampaign;
        ReplaySelection::validation_only(replay)?;
        if !self.is_adaptive_blueprint() || b100.is_adaptive_blueprint() {
            return Err(bad(
                "radius calibration requires a sealed V14 model and the V13 B100 reference".into(),
            ));
        }
        if radius_multipliers.is_empty()
            || radius_multipliers
                .iter()
                .any(|&x| !x.is_finite() || x <= 0.0)
            || radius_multipliers.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(bad(
                "radius multipliers must be finite, positive and strictly increasing".into(),
            ));
        }
        let start = Instant::now();
        self.check_replay_model(dataset, partitions, chronology, config)?;
        b100.check_replay_model(dataset, partitions, chronology, config)?;
        let plan =
            ReplaySelection::prepare(dataset, partitions, chronology, config, replay, provider)?;
        let reference_id = b100.model_id()?;
        let adaptive_id = self.model_id()?;
        let reference_dim = b100.blueprint.centre().dimension();
        let adaptive_dim = self.blueprint.centre().dimension();
        let reference_bound =
            b100.baseline_config.max_step_prior_std() * (reference_dim as f64).sqrt();
        if !reference_bound.is_finite() || reference_bound <= 0.0 {
            return Err(bad("invalid theoretical B100 Euclidean step bound".into()));
        }
        let mut settings = vec![
            ("v13_b100", b100, b100.baseline_config, None),
            ("v14_checkpoint_policy", self, self.baseline_config, None),
        ];
        for &factor in radius_multipliers {
            let config = BaselineAdaptationConfig::isotropic(
                self.baseline_config.learning_rate(),
                factor * reference_bound,
            )?;
            settings.push(("v14_radius_candidate", self, config, Some(factor)));
        }
        let adapter = PlayerBaselineAdapter::new(b100.blueprint.clone(), b100.baseline_config)?;
        let reference_start = Instant::now();
        let baseline = plan
            .subjects
            .iter()
            .map(|subject| speed_curve(b100, &adapter, subject, &plan))
            .collect::<Result<Vec<_>, _>>()?;
        let reference_seconds = reference_start.elapsed().as_secs_f64();
        line(
            writer,
            &json!({
                "record": "header", "format": "lechiffre.behavioural.radius-calibration.v1",
                "selection": plan.report, "selection_fingerprint": plan.fingerprint,
                "b100_model_id": reference_id, "v14_model_id": adaptive_id,
                "b100_training_exposure": plan.model_exposure(b100),
                "v14_training_exposure": plan.model_exposure(self),
                "b100_theoretical_l2_step_supremum": reference_bound,
                "v14_checkpoint_theoretical_l2_step_supremum": self.baseline_config.max_step_prior_std(),
                "radius_multipliers": radius_multipliers,
            }),
        )?;
        let average = 1.0 / plan.subjects.len() as f64;
        let mut reference_global = vec![SpeedPoint::default(); plan.max_prefix + 1];
        for curve in &baseline {
            for (global, &point) in reference_global.iter_mut().zip(curve) {
                global.accumulate(point, average);
            }
        }
        for (i, (role, trainer, config, factor)) in settings.into_iter().enumerate() {
            let adapter = PlayerBaselineAdapter::new(trainer.blueprint.clone(), config)?;
            let mut global = vec![SpeedPoint::default(); plan.max_prefix + 1];
            let mut elapsed = if i == 0 { reference_seconds } else { 0.0 };
            for (subject, reference) in plan.subjects.iter().zip(&baseline) {
                let clock = Instant::now();
                let current = if i == 0 {
                    reference.clone()
                } else {
                    let curve = speed_curve(trainer, &adapter, subject, &plan)?;
                    elapsed += clock.elapsed().as_secs_f64();
                    curve
                };
                for (aggregate, &point) in global.iter_mut().zip(&current) {
                    aggregate.accumulate(point, average);
                }
                line(
                    writer,
                    &json!({
                        "record": "subject_speed_curve", "subject_id": subject.id, "variant_index": i,
                        "points": curve_values(&current, reference),
                    }),
                )?;
            }
            let dimension = if i == 0 { reference_dim } else { adaptive_dim };
            line(
                writer,
                &json!({
                    "record": "global_speed_curve", "variant_index": i, "role": role,
                    "radius_multiplier_of_b100_bound": factor,
                    "adaptation": adaptation_description(config, dimension),
                    "points": curve_values(&global, &reference_global),
                    "seconds": elapsed,
                }),
            )?;
        }
        if b100.model_id()? != reference_id || self.model_id()? != adaptive_id {
            return Err(bad(
                "a frozen model changed during radius calibration".into()
            ));
        }
        line(
            writer,
            &json!({
                "record": "summary", "seconds": start.elapsed().as_secs_f64(),
                "process_peak_rss_kib": peak_rss_kib()?,
            }),
        )
    }
}
