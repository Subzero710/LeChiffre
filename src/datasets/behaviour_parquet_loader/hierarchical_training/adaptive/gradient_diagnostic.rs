//! Frozen-G reference diagnostics. Oracle fits are never forecasts.
use super::*;
use crate::behavioural::BehaviourLatentConfig;
use metrics::{Scores, fisher_spectrum, line};
use replay::{ReplaySelection, ReplaySubject};

const DEPTHS: [usize; 8] = [0, 1, 2, 5, 10, 25, 50, 100];
const IDS: [&str; 3] = [
    "hierarchical-v14-episodic-joint-6cf24bd660e0415019eb0b3501739f90",
    "hierarchical-v14-episodic-joint-29d83fc23dfbec4005e42930c677df27",
    "hierarchical-v14-episodic-joint-8163195b5cdbe3c1ec5b86fb0e018fcb",
];
const MAX_ITERATIONS: usize = 24;
const MAX_EVALUATIONS: usize = 64;
const MAX_LINE_TRIALS: usize = 32;
const GRADIENT_TOLERANCE: f64 = 1e-4;
const ARMIJO: f64 = 1e-4;
const WOLFE: f64 = 0.9;
const SECONDS_LIMIT: u64 = 600;

fn invalid(message: impl Into<String>) -> HierarchicalTrainingError {
    HierarchicalTrainingError::InvalidAdaptiveCampaign(message.into())
}

fn check_time(start: Instant) -> Result<(), HierarchicalTrainingError> {
    if start.elapsed().as_secs() >= SECONDS_LIMIT {
        return Err(HierarchicalTrainingError::GradientDiagnosticTimeBudget);
    }
    Ok(())
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn infinity_norm(g: &[f64]) -> f64 {
    g.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

#[derive(Clone, Copy)]
enum FitLoss {
    Joint,
    Action,
}

impl FitLoss {
    fn name(self) -> &'static str {
        match self {
            Self::Joint => "joint_nll_sum",
            Self::Action => "action_nll_sum",
        }
    }
}

struct Point {
    profile: BehaviourProfile,
    value: f64,
    gradient: Vec<f64>,
}

impl Point {
    fn coordinates(&self) -> Vec<f64> {
        self.profile
            .as_slice()
            .iter()
            .map(|&x| f64::from(x))
            .collect()
    }
}

fn evaluate(
    model: &NeuralBehaviourGenerator,
    profile: BehaviourProfile,
    rows: &[&Decision],
    loss: FitLoss,
    start: Instant,
) -> Result<Point, HierarchicalTrainingError> {
    check_time(start)?;
    if rows.is_empty() {
        return Err(invalid("cannot optimize an empty history or query"));
    }
    let mut value = 0.0;
    let mut gradient = vec![0.0; profile.dimension()];
    for (i, &(obs, legal)) in rows.iter().enumerate() {
        if i.is_multiple_of(256) {
            check_time(start)?;
        }
        match loss {
            FitLoss::Joint => {
                let result = model.evaluate_observation_encoded(&profile, obs, legal)?;
                value += result.total;
                for (g, &v) in gradient.iter_mut().zip(&result.latent_gradient) {
                    *g += f64::from(v);
                }
            }
            FitLoss::Action => {
                let (v, g) = model.diagnostic_action_gradient(&profile, obs, legal)?;
                value += v;
                axpy(&mut gradient, &g, 1.0);
            }
        }
    }
    if !value.is_finite() || gradient.iter().any(|g| !g.is_finite()) {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    Ok(Point {
        profile,
        value,
        gradient,
    })
}

// Full inverse BFGS is inexpensive for D=32. Its matrix is local numerical
// workspace, not a persisted evidence/precision estimate. It is never reused
// across histories, prefixes, losses, subjects or checkpoints.
fn identity(dim: usize) -> Vec<Vec<f64>> {
    (0..dim)
        .map(|i| (0..dim).map(|j| f64::from(u8::from(i == j))).collect())
        .collect()
}

fn inverse_bfgs(matrix: &mut [Vec<f64>], s: &[f64], y: &[f64]) -> bool {
    let curvature = dot(s, y);
    if !curvature.is_finite() || curvature <= 0.0 {
        return false;
    }
    let hy: Vec<f64> = matrix.iter().map(|row| dot(row, y)).collect();
    let rho = curvature.recip();
    let factor = rho * (1.0 + rho * dot(y, &hy));
    for (i, row) in matrix.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v += factor * s[i] * s[j] - rho * (hy[i] * s[j] + s[i] * hy[j]);
        }
    }
    matrix.iter().flatten().all(|v| v.is_finite())
}

struct Fit {
    point: Point,
    initial_value: f64,
    initial_gradient_inf: f64,
    iterations: usize,
    evaluations: usize,
    status: &'static str,
    seconds: f64,
    trace: Vec<Value>,
}

impl Fit {
    fn report(&self, z0: &BehaviourProfile) -> Value {
        let displacement: Vec<f64> = self
            .point
            .profile
            .as_slice()
            .iter()
            .zip(z0.as_slice())
            .map(|(&a, &b)| f64::from(a) - f64::from(b))
            .collect();
        json!({
            "status": self.status,
            "stationary_at_tolerance": self.status == "gradient_tolerance",
            "initial_objective_sum": self.initial_value,
            "final_objective_sum": self.point.value,
            "initial_gradient_inf": self.initial_gradient_inf,
            "final_gradient_inf": infinity_norm(&self.point.gradient),
            "final_gradient": self.point.gradient,
            "accepted_iterations": self.iterations,
            "objective_gradient_evaluations": self.evaluations,
            "latent": self.point.profile.as_slice(),
            "displacement": displacement,
            "displacement_l2": l2(&displacement),
            "seconds": self.seconds,
            "accepted_trace": self.trace,
        })
    }
}

fn fit(
    model: &NeuralBehaviourGenerator,
    z0: &BehaviourProfile,
    rows: &[&Decision],
    loss: FitLoss,
    start: Instant,
) -> Result<Fit, HierarchicalTrainingError> {
    fit_with_evaluator(model.latent_config(), z0, |profile| {
        evaluate(model, profile, rows, loss, start)
    })
}

// The actual diagnostic and quadratic test use the same numerical solver.
fn fit_with_evaluator(
    latent: BehaviourLatentConfig,
    z0: &BehaviourProfile,
    mut evaluate: impl FnMut(BehaviourProfile) -> Result<Point, HierarchicalTrainingError>,
) -> Result<Fit, HierarchicalTrainingError> {
    let fit_start = Instant::now();
    let mut point = evaluate(z0.clone())?;
    let initial_value = point.value;
    let initial_gradient_inf = infinity_norm(&point.gradient);
    let mut matrix = identity(z0.dimension());
    let mut iterations = 0;
    let mut evaluations = 1;
    let mut trace = vec![
        json!({"iteration": 0, "objective_sum": point.value, "gradient_inf": initial_gradient_inf}),
    ];
    let status = 'solve: loop {
        if infinity_norm(&point.gradient) <= GRADIENT_TOLERANCE {
            break "gradient_tolerance";
        }
        if iterations == MAX_ITERATIONS {
            break "iteration_budget";
        }
        if evaluations == MAX_EVALUATIONS {
            break "evaluation_budget";
        }
        let direction: Vec<f64> = matrix
            .iter()
            .map(|row| -dot(row, &point.gradient))
            .collect();
        let slope = dot(&direction, &point.gradient);
        if !slope.is_finite() || slope >= 0.0 {
            break "non_descent_direction";
        }
        let x = point.coordinates();
        let mut lower = 0.0_f64;
        let mut upper: Option<f64> = None;
        let mut alpha = 1.0_f64;
        let mut accepted = None;
        for _ in 0..MAX_LINE_TRIALS {
            if evaluations == MAX_EVALUATIONS {
                break 'solve "evaluation_budget";
            }
            let raw = x
                .iter()
                .zip(&direction)
                .map(|(&v, &d)| (v + alpha * d) as f32)
                .collect::<Vec<_>>();
            if raw.iter().any(|v| !v.is_finite()) {
                break 'solve "non_finite_trial_coordinates";
            }
            let candidate = latent.profile(raw)?;
            if candidate == point.profile {
                break 'solve "latent_numeric_resolution";
            }
            let trial = evaluate(candidate)?;
            evaluations += 1;
            let s: Vec<f64> = trial
                .coordinates()
                .iter()
                .zip(&x)
                .map(|(a, b)| a - b)
                .collect();
            let actual_slope = dot(&point.gradient, &s);
            let trial_slope = dot(&trial.gradient, &direction);
            if !actual_slope.is_finite() || !trial_slope.is_finite() {
                return Err(HierarchicalTrainingError::NonFiniteUpdate);
            }
            let armijo = actual_slope < 0.0
                && trial.value < point.value
                && trial.value <= point.value + ARMIJO * actual_slope;
            if armijo && trial_slope.abs() <= WOLFE * slope.abs() {
                accepted = Some((trial, s));
                break;
            }
            if !armijo || trial_slope >= 0.0 {
                upper = Some(alpha);
            } else {
                lower = alpha;
            }
            let next = match upper {
                Some(bound) => lower + (bound - lower) * 0.5,
                None => alpha * 2.0,
            };
            if !next.is_finite() || next == alpha || next <= 0.0 {
                break 'solve "line_search_numeric_resolution";
            }
            alpha = next;
        }
        let Some((trial, s)) = accepted else {
            break "line_search_budget";
        };
        let y: Vec<f64> = trial
            .gradient
            .iter()
            .zip(&point.gradient)
            .map(|(a, b)| a - b)
            .collect();
        point = trial;
        iterations += 1;
        trace.push(json!({"iteration": iterations, "objective_sum": point.value, "gradient_inf": infinity_norm(&point.gradient), "line_alpha": alpha, "step_l2": l2(&s), "evaluations": evaluations}));
        if infinity_norm(&point.gradient) <= GRADIENT_TOLERANCE {
            break "gradient_tolerance";
        }
        if !inverse_bfgs(&mut matrix, &s, &y) {
            break "invalid_bfgs_curvature";
        }
    };
    Ok(Fit {
        point,
        initial_value,
        initial_gradient_inf,
        iterations,
        evaluations,
        status,
        seconds: fit_start.elapsed().as_secs_f64(),
        trace,
    })
}

fn decisions(hands: &[Hand]) -> Vec<&Decision> {
    hands.iter().flat_map(|h| &h.decisions).collect()
}

fn measure(
    model: &NeuralBehaviourGenerator,
    profile: &BehaviourProfile,
    rows: &[&Decision],
    reference: &[usize],
    start: Instant,
) -> Result<(Scores, Vec<usize>), HierarchicalTrainingError> {
    check_time(start)?;
    if rows.is_empty() || (!reference.is_empty() && reference.len() != rows.len()) {
        return Err(invalid("invalid diagnostic scoring rows or reference"));
    }
    let mut total = Scores::default();
    let mut predictions = Vec::with_capacity(rows.len());
    for (i, chunk) in rows.chunks(256).enumerate() {
        check_time(start)?;
        let reference_chunk = if reference.is_empty() {
            &[]
        } else {
            &reference[i * 256..i * 256 + chunk.len()]
        };
        let (score, mut predicted) = Scores::measure(model, profile, chunk, reference_chunk)?;
        total.add(score);
        predictions.append(&mut predicted);
    }
    check_time(start)?;
    Ok((total, predictions))
}

fn components(
    model: &NeuralBehaviourGenerator,
    z: &BehaviourProfile,
    rows: &[&Decision],
    start: Instant,
) -> Result<[Vec<f64>; 3], HierarchicalTrainingError> {
    let mut total = std::array::from_fn(|_| vec![0.0; z.dimension()]);
    for (i, &(obs, legal)) in rows.iter().enumerate() {
        if i.is_multiple_of(256) {
            check_time(start)?;
        }
        let gradient = model.diagnostic_component_gradients(z, obs, legal)?;
        for (a, b) in total.iter_mut().zip(&gradient) {
            axpy(a, b, 1.0);
        }
    }
    if total.iter().flatten().any(|v| !v.is_finite()) {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    Ok(total)
}

fn transfer_matrix(h: &[Vec<f64>; 3], q: &[Vec<f64>; 3]) -> [[f64; 3]; 3] {
    h.each_ref().map(|a| q.each_ref().map(|b| dot(a, b)))
}

fn geometry(
    trainer: &HierarchicalTrainer,
    profile: &BehaviourProfile,
    probes: &[JointProbe],
) -> Result<Value, HierarchicalTrainingError> {
    let dim = profile.dimension();
    let mut fisher = std::array::from_fn(|_| vec![vec![0.0; dim]; dim]);
    let unit = vec![1.0_f32; dim];
    let origin = predictions(probes, &trainer.generator, trainer.blueprint.centre())?;
    let current = predictions(probes, &trainer.generator, profile)?;
    for (probe, prediction) in probes.iter().zip(&current) {
        // Sum expected Fisher per context; no target or penalty.
        probe.accumulate_fisher(&trainer.generator, prediction, &unit, 1.0, &mut fisher);
    }
    let mut joint = fisher[0].clone();
    for part in &fisher[1..] {
        for (row, source) in joint.iter_mut().zip(part) {
            axpy(row, source, 1.0);
        }
    }
    Ok(json!({
        "panel_contexts": probes.len(),
        "fisher_reduction": "sum_over_fixed_contexts",
        "action": fisher_spectrum(&fisher[0])?,
        "sizing": fisher_spectrum(&fisher[1])?,
        "timing": fisher_spectrum(&fisher[2])?,
        "joint": fisher_spectrum(&joint)?,
        "behavior_distance_vs_z0_panel_expectation": mean_distance(probes, &origin, &current).report(),
    }))
}

#[allow(clippy::too_many_arguments)]
fn selection<P: ExactLegalityProvider>(
    trainer: &HierarchicalTrainer,
    dataset: &BehaviourParquetDataset,
    partitions: &DatasetPartitions,
    chronology: &VerifiedHandChronology,
    campaign: &AdaptiveBlueprintConfig,
    provider: &mut P,
    known: bool,
    ids: &[u64],
    expected: &str,
    start: Instant,
) -> Result<ReplaySelection, HierarchicalTrainingError> {
    check_time(start)?;
    trainer.check_replay_model(dataset, partitions, chronology, campaign)?;
    if !trainer.is_adaptive_blueprint() {
        return Err(invalid("reference V14 checkpoint required"));
    }
    let replay = AdaptiveReplayConfig::from_value(&json!({
        "partition": if known { "validation" } else { "reserved_history" },
        "cohort": if known { "known" } else { "unseen" },
        "subject_ids": ids,
        "history_window": 100,
        "max_prefix": 100,
        "heldout_probe_contexts": 32,
    }))?;
    let result =
        ReplaySelection::prepare(dataset, partitions, chronology, campaign, &replay, provider)?;
    if result.fingerprint != expected {
        return Err(invalid(format!(
            "reference selection mismatch: expected {expected}, got {}",
            result.fingerprint
        )));
    }
    check_time(start)?;
    Ok(result)
}

struct Reference<'a> {
    subject: &'a ReplaySubject,
    owner: usize,
    probes: &'a [JointProbe],
}

fn finish_report(
    writer: &mut impl Write,
    mode: &str,
    start: Instant,
    result: Result<(), HierarchicalTrainingError>,
) -> Result<bool, HierarchicalTrainingError> {
    let (complete, reason) = match result {
        Ok(()) => (true, "completed"),
        Err(HierarchicalTrainingError::GradientDiagnosticTimeBudget) => (false, "time_budget"),
        Err(error) => return Err(error),
    };
    line(
        writer,
        &json!({"record": "summary", "format": "lechiffre.behavioural.gradient-field-diagnostic.v1",
        "complete": complete, "reason": reason, "mode": mode,
        "seconds": start.elapsed().as_secs_f64(),
        "process_peak_rss_kib": metrics::peak_rss_kib()?}),
    )?;
    Ok(complete)
}

impl HierarchicalTrainer {
    /// Read-only diagnostic of the three exact historical V14 reference checkpoints.
    /// `Ok(false)` is a timed-out report containing only fully emitted records;
    /// its summary marks it incomplete. Every other error remains an error.
    #[allow(clippy::too_many_arguments)]
    pub fn write_gradient_field_diagnostic<P: ExactLegalityProvider, W: Write>(
        &self,
        others: [&Self; 2],
        campaigns: [&AdaptiveBlueprintConfig; 3],
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        chronology: &VerifiedHandChronology,
        mode: &str,
        provider: &mut P,
        writer: &mut W,
        start: Instant,
    ) -> Result<bool, HierarchicalTrainingError> {
        if !matches!(mode, "oracle" | "history" | "transfer") {
            return Err(invalid(
                "diagnostic mode must be oracle, history or transfer",
            ));
        }
        let result = self.write_gradient_field_records(
            others, campaigns, dataset, partitions, chronology, mode, provider, writer, start,
        );
        finish_report(writer, mode, start, result)
    }

    #[allow(clippy::too_many_arguments)]
    fn write_gradient_field_records<P: ExactLegalityProvider, W: Write>(
        &self,
        others: [&Self; 2],
        campaigns: [&AdaptiveBlueprintConfig; 3],
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        chronology: &VerifiedHandChronology,
        mode: &str,
        provider: &mut P,
        writer: &mut W,
        start: Instant,
    ) -> Result<(), HierarchicalTrainingError> {
        check_time(start)?;
        let models = [self, others[0], others[1]];
        for (model, expected) in models.iter().zip(IDS) {
            if model.model_id()? != expected || model.blueprint.centre().dimension() != 32 {
                return Err(invalid(format!(
                    "expected exact 32D reference checkpoint {expected}"
                )));
            }
        }
        let selections = [
            selection(
                models[0],
                dataset,
                partitions,
                chronology,
                campaigns[0],
                provider,
                true,
                &[3, 6, 8, 11, 13, 14],
                "09f72b8694162ab2615ed79bcd26f522",
                start,
            )?,
            selection(
                models[0],
                dataset,
                partitions,
                chronology,
                campaigns[0],
                provider,
                false,
                &[7],
                "f91dba30ee288a3541355ac40be515c3",
                start,
            )?,
            selection(
                models[1],
                dataset,
                partitions,
                chronology,
                campaigns[1],
                provider,
                false,
                &[4],
                "315a09d4a124062176b33464fc2e3c89",
                start,
            )?,
            selection(
                models[2],
                dataset,
                partitions,
                chronology,
                campaigns[2],
                provider,
                false,
                &[5],
                "355978440ef6ed73a03a44154f8990f5",
                start,
            )?,
        ];
        check_time(start)?;
        let mut references = Vec::new();
        for (plan, owner) in selections.iter().zip([0, 0, 1, 2]) {
            for subject in &plan.subjects {
                references.push(Reference {
                    subject,
                    owner,
                    probes: &plan.panels[1].probes,
                });
            }
        }
        references.sort_by_key(|r| r.subject.id);
        line(
            writer,
            &json!({
                "record": "header",
                "format": "lechiffre.behavioural.gradient-field-diagnostic.v1",
                "mode": mode,
                "development_only": true,
                "test_decisions_selected": false,
                "oracle_is_not_prediction": true,
                "cross_checkpoint_and_off_diagonal_transfer_is_counterfactual": true,
                "cross_subject_temporal_order_not_certified": true,
                "transfer_excluded_subject_by_checkpoint": [7, 4, 5],
                "real_transfer_depth": 100,
                "real_transfer_objectives": ["joint_nll_sum", "action_nll_sum"],
                "checkpoints": IDS,
                "selections": selections.iter().map(|s| json!({"fingerprint": s.fingerprint, "selection": s.report})).collect::<Vec<_>>(),
                "subject_order": references.iter().map(|r| r.subject.id).collect::<Vec<_>>(),
                "component_order": ["action", "sizing", "timing"],
                "action_order": ["fold", "check", "call", "bet", "raise"],
                "depths": DEPTHS,
                "coordinates": "raw_latent",
                "solver": {"name": "full_inverse_bfgs", "initial_inverse_hessian": "identity",
                    "line_search": "bounded_armijo_strong_wolfe", "initial_alpha": 1.0,
                    "max_accepted_iterations": MAX_ITERATIONS, "max_evaluations_including_initial": MAX_EVALUATIONS,
                    "max_trials_per_line_search": MAX_LINE_TRIALS,
                    "absolute_gradient_infinity_tolerance": GRADIENT_TOLERANCE,
                    "armijo": ARMIJO, "wolfe": WOLFE, "reduction": "sum", "regularization": "none",
                    "initialization": "z0_independently_for_each_fit"},
                "diagnostic_seconds_budget": SECONDS_LIMIT,
            }),
        )?;
        if mode == "transfer" {
            write_transfer(&models, &references, writer, start)?;
        } else {
            write_fits(&models, &references, mode, writer, start)?;
        }
        for (model, expected) in models.iter().zip(IDS) {
            if model.model_id()? != expected {
                return Err(invalid(
                    "reference checkpoint identity changed during diagnostic",
                ));
            }
        }
        check_time(start)
    }
}

// Exact Z0 reference confusion from the frozen historical replay reports.
fn check_reference_baseline(subject: u64, score: Scores) -> Result<(), HierarchicalTrainingError> {
    let expected: [[u64; ACTION_COUNT]; ACTION_COUNT] = match subject {
        3 => [
            [426, 5, 653, 0, 0],
            [0, 1783, 0, 174, 0],
            [257, 0, 2482, 0, 0],
            [0, 527, 0, 266, 0],
            [30, 52, 287, 0, 0],
        ],
        4 => [
            [258, 4, 480, 1, 0],
            [0, 602, 0, 133, 0],
            [106, 0, 864, 0, 0],
            [0, 260, 0, 152, 0],
            [20, 33, 260, 0, 0],
        ],
        5 => [
            [38, 0, 125, 0, 0],
            [0, 124, 0, 12, 0],
            [11, 0, 80, 0, 0],
            [0, 30, 0, 17, 0],
            [2, 6, 15, 0, 0],
        ],
        6 => [
            [486, 2, 1309, 0, 0],
            [0, 1638, 0, 64, 0],
            [169, 0, 1920, 0, 0],
            [0, 413, 0, 268, 0],
            [17, 6, 118, 0, 0],
        ],
        7 => [
            [14, 0, 76, 0, 0],
            [0, 67, 0, 2, 0],
            [2, 0, 47, 0, 0],
            [0, 9, 0, 2, 0],
            [2, 0, 2, 0, 0],
        ],
        8 => [
            [444, 1, 1087, 0, 0],
            [0, 1665, 0, 116, 0],
            [168, 0, 1820, 0, 0],
            [0, 313, 0, 178, 0],
            [17, 45, 226, 0, 0],
        ],
        11 => [
            [500, 8, 1088, 1, 0],
            [0, 1988, 0, 103, 0],
            [158, 0, 2465, 0, 0],
            [0, 498, 0, 285, 0],
            [15, 9, 184, 0, 0],
        ],
        13 => [
            [557, 2, 1204, 0, 0],
            [0, 1937, 0, 165, 0],
            [316, 0, 2554, 0, 0],
            [0, 758, 0, 388, 0],
            [8, 16, 73, 0, 0],
        ],
        14 => [
            [592, 0, 1059, 0, 0],
            [0, 1874, 0, 183, 0],
            [175, 0, 2439, 0, 0],
            [0, 733, 0, 574, 0],
            [10, 51, 291, 0, 0],
        ],
        _ => return Err(invalid(format!("unexpected reference subject {subject}"))),
    };
    if score.sum_value()["confusion_target_by_prediction"] != json!(expected) {
        return Err(invalid(format!(
            "Z0 reference confusion mismatch for subject {subject}"
        )));
    }
    Ok(())
}

fn write_fits<W: Write>(
    models: &[&HierarchicalTrainer; 3],
    references: &[Reference<'_>],
    mode: &str,
    writer: &mut W,
    start: Instant,
) -> Result<(), HierarchicalTrainingError> {
    let mut aggregate = std::collections::BTreeMap::<(usize, usize, &str), Scores>::new();
    let mut fit_counts = std::collections::BTreeMap::<(usize, usize, &str), [usize; 2]>::new();
    for r in references {
        let subject = r.subject;
        let trainer = models[r.owner];
        let model = &trainer.generator;
        let z0 = trainer.blueprint.centre();
        let q = decisions(&subject.query);
        let (baseline, predictions) = measure(model, z0, &q, &[], start)?;
        check_reference_baseline(subject.id, baseline)?;
        let known = [3, 6, 8, 11, 13, 14].contains(&subject.id);
        let cohort = usize::from(!known);
        aggregate
            .entry((cohort, 0, "z0"))
            .or_default()
            .add(baseline);
        line(
            writer,
            &json!({"record": "z0", "subject": subject.id, "checkpoint": IDS[r.owner],
            "cohort": if known {"known"} else {"unseen"}, "query": baseline.sum_value(),
            "geometry_heldout_panel": geometry(trainer, z0, r.probes)?}),
        )?;
        for loss in [FitLoss::Joint, FitLoss::Action] {
            if mode == "oracle" {
                let result = fit(model, z0, &q, loss, start)?;
                let (score, _) = measure(model, &result.point.profile, &q, &predictions, start)?;
                line(
                    writer,
                    &json!({"record": "oracle_fit", "predictive": false,
                    "subject": subject.id, "checkpoint": IDS[r.owner], "objective": loss.name(),
                    "fit": result.report(z0), "in_sample_query": score.sum_value()}),
                )?;
                aggregate
                    .entry((cohort, 0, loss.name()))
                    .or_default()
                    .add(score);
                let counts = fit_counts.entry((cohort, 0, loss.name())).or_default();
                counts[0] += 1;
                counts[1] += usize::from(result.status == "gradient_tolerance");
                continue;
            }
            for depth in DEPTHS.into_iter().skip(1) {
                let h = decisions(&subject.support[..depth]);
                let (before, hp) = measure(model, z0, &h, &[], start)?;
                let result = fit(model, z0, &h, loss, start)?;
                let (after, _) = measure(model, &result.point.profile, &h, &hp, start)?;
                let (score, _) = measure(model, &result.point.profile, &q, &predictions, start)?;
                line(
                    writer,
                    &json!({"record": "history_fit", "predictive_protocol": "fixed_disjoint_query",
                    "subject": subject.id, "checkpoint": IDS[r.owner], "depth": depth, "objective": loss.name(),
                    "fit": result.report(z0), "support_z0": before.sum_value(), "support_fit": after.sum_value(),
                    "query": score.sum_value(), "geometry_heldout_panel": geometry(trainer, &result.point.profile, r.probes)?}),
                )?;
                aggregate
                    .entry((cohort, depth, loss.name()))
                    .or_default()
                    .add(score);
                let counts = fit_counts.entry((cohort, depth, loss.name())).or_default();
                counts[0] += 1;
                counts[1] += usize::from(result.status == "gradient_tolerance");
            }
        }
    }
    for ((cohort, depth, objective), score) in aggregate {
        line(
            writer,
            &json!({"record": "cohort", "cohort": if cohort == 0 {"known"} else {"unseen"},
            "mode": mode, "predictive": mode == "history" || objective == "z0",
            "depth": if mode == "history" || objective == "z0" { Some(depth) } else { None },
            "objective": objective, "fit_counts_total_and_stationary": fit_counts.get(&(cohort, depth, objective)), "query": score.sum_value()}),
        )?;
    }
    Ok(())
}

fn write_transfer<W: Write>(
    models: &[&HierarchicalTrainer; 3],
    references: &[Reference<'_>],
    writer: &mut W,
    start: Instant,
) -> Result<(), HierarchicalTrainingError> {
    for (model_index, trainer) in models.iter().enumerate() {
        let model = &trainer.generator;
        let z0 = trainer.blueprint.centre();
        let mut target_gradients = Vec::new();
        let mut target_baselines = Vec::new();
        let mut target_predictions = Vec::new();
        for r in references {
            let q = decisions(&r.subject.query);
            target_gradients.push(components(model, z0, &q, start)?);
            let (baseline, predictions) = measure(model, z0, &q, &[], start)?;
            if r.owner == model_index {
                check_reference_baseline(r.subject.id, baseline)?;
            }
            target_baselines.push(baseline);
            target_predictions.push(predictions);
            line(
                writer,
                &json!({"record": "transfer_query_z0", "checkpoint": IDS[model_index],
                "subject": r.subject.id, "historical_checkpoint": r.owner == model_index,
                "query": baseline.sum_value(), "component_gradients": target_gradients.last()}),
            )?;
        }
        for source in references {
            let mut h_gradient = std::array::from_fn(|_| vec![0.0; z0.dimension()]);
            let mut previous = 0;
            for depth in DEPTHS.into_iter().skip(1) {
                let extra = decisions(&source.subject.support[previous..depth]);
                let g = components(model, z0, &extra, start)?;
                for (a, b) in h_gradient.iter_mut().zip(&g) {
                    axpy(a, b, 1.0);
                }
                previous = depth;
                for (target_index, target) in references.iter().enumerate() {
                    let matrix = transfer_matrix(&h_gradient, &target_gradients[target_index]);
                    let joint = matrix.iter().flatten().sum::<f64>();
                    if !joint.is_finite() || matrix.iter().flatten().any(|v| !v.is_finite()) {
                        return Err(HierarchicalTrainingError::NonFiniteUpdate);
                    }
                    line(
                        writer,
                        &json!({"record": "local_transfer", "checkpoint": IDS[model_index],
                        "source": source.subject.id, "target": target.subject.id, "depth": depth,
                        "source_component_gradients": h_gradient,
                        "component_dot_products_source_by_target": matrix, "joint_dot_product": joint,
                        "point": "z0", "historical_diagonal": source.subject.id == target.subject.id && target.owner == model_index}),
                    )?;
                }
            }
            let h = decisions(&source.subject.support);
            // Actual displacement at 100 hands, selected only by source support.
            // Both fits are evaluated on every target without using targets to choose a step.
            for loss in [FitLoss::Joint, FitLoss::Action] {
                let result = fit(model, z0, &h, loss, start)?;
                line(
                    writer,
                    &json!({"record": "transfer_fit", "checkpoint": IDS[model_index],
                    "source": source.subject.id, "depth": 100, "objective": loss.name(), "fit": result.report(z0)}),
                )?;
                for (target_index, target) in references.iter().enumerate() {
                    let q = decisions(&target.subject.query);
                    let (score, _) = measure(
                        model,
                        &result.point.profile,
                        &q,
                        &target_predictions[target_index],
                        start,
                    )?;
                    line(
                        writer,
                        &json!({"record": "finite_transfer", "checkpoint": IDS[model_index],
                        "source": source.subject.id, "target": target.subject.id, "depth": 100,
                        "objective": loss.name(), "fit_status": result.status,
                        "historical_diagonal": source.subject.id == target.subject.id && target.owner == model_index,
                        "query_z0": target_baselines[target_index].sum_value(), "query_displaced": score.sum_value()}),
                    )?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_bfgs_satisfies_secant() {
        let mut matrix = identity(2);
        let s = [2.0, 1.0];
        let y = [4.0, 3.0];
        assert!(inverse_bfgs(&mut matrix, &s, &y));
        for (row, expected) in matrix.iter().zip(s) {
            assert!((dot(row, &y) - expected).abs() < 1e-12);
        }
        assert!((matrix[0][1] - matrix[1][0]).abs() < 1e-12);
        assert!(!inverse_bfgs(&mut matrix, &s, &[-4.0, -3.0]));
    }

    #[test]
    fn full_bfgs_converges_to_known_quadratic_minimum() {
        let latent = BehaviourLatentConfig::new(2).unwrap();
        let z0 = latent.profile(vec![0.0, 0.0]).unwrap();
        // Positive definite Hessian [[4, 1], [1, 2]], unique minimum (1.25, -0.75).
        let result = fit_with_evaluator(latent, &z0, |profile| {
            let x = f64::from(profile.as_slice()[0]) - 1.25;
            let y = f64::from(profile.as_slice()[1]) + 0.75;
            Ok(Point {
                profile,
                value: 2.0 * x * x + x * y + y * y,
                gradient: vec![4.0 * x + y, x + 2.0 * y],
            })
        })
        .unwrap();
        assert_eq!(result.status, "gradient_tolerance");
        assert!(result.iterations > 0);
        assert!(result.point.value < result.initial_value);
        assert_ne!(result.point.profile, z0);
        assert!(result.point.value < 1e-8);
        assert!(infinity_norm(&result.point.gradient) <= GRADIENT_TOLERANCE);
        for (&actual, expected) in result.point.profile.as_slice().iter().zip([1.25, -0.75]) {
            assert!((f64::from(actual) - expected).abs() < 1e-4);
        }
        assert!(result.evaluations <= MAX_EVALUATIONS);
        assert!(result.iterations <= MAX_ITERATIONS);
    }

    #[test]
    fn summed_action_and_joint_gradients_match_finite_differences() {
        use super::super::super::tests::{decision, trainer};
        use crate::behavioural::{ActionKind, ActionSizing};
        let t = trainer();
        let model = &t.generator;
        let mut bet = decision(800);
        bet.0.observed.kind = ActionKind::Bet;
        bet.0.observed.sizing = Some(ActionSizing {
            amount_over_pot_before: 0.5,
            amount_over_stack_before: 0.0625,
            raise_increment_over_pot_before: None,
        });
        let rows = [decision(600), bet];
        let refs = rows.iter().collect::<Vec<_>>();
        let latent = model.latent_config();
        let z = latent.profile(vec![0.125, -0.25, 0.375, -0.5]).unwrap();
        let start = Instant::now();
        for loss in [FitLoss::Joint, FitLoss::Action] {
            let point = evaluate(model, z.clone(), &refs, loss, start).unwrap();
            let mut independent_sum = 0.0;
            for (obs, legal) in &rows {
                let score = model.score_observation_encoded(&z, obs, legal).unwrap();
                independent_sum += match loss {
                    FitLoss::Joint => score.action + score.sizing + score.timing,
                    FitLoss::Action => score.action,
                };
            }
            assert!((point.value - independent_sum).abs() <= 1e-9 * (1.0 + independent_sum.abs()));
            for (i, &analytic) in point.gradient.iter().enumerate() {
                let mut plus = z.as_slice().to_vec();
                let mut minus = plus.clone();
                plus[i] += 0.001;
                minus[i] -= 0.001;
                let width = f64::from(plus[i]) - f64::from(minus[i]);
                let hi =
                    evaluate(model, latent.profile(plus).unwrap(), &refs, loss, start).unwrap();
                let lo =
                    evaluate(model, latent.profile(minus).unwrap(), &refs, loss, start).unwrap();
                let numeric = (hi.value - lo.value) / width;
                assert!(
                    (analytic - numeric).abs() <= 1e-3 * (1.0 + numeric.abs()),
                    "{} coordinate {i}: analytic={analytic}, numeric={numeric}",
                    loss.name()
                );
            }
        }
    }

    #[test]
    fn timeout_footer_preserves_completed_records_and_marks_report_incomplete() {
        let start = Instant::now() - std::time::Duration::from_secs(SECONDS_LIMIT);
        let mut output = Vec::new();
        line(&mut output, &json!({"record": "oracle_fit", "subject": 3})).unwrap();
        let prefix = output.clone();
        let result = check_time(start);
        assert!(matches!(
            &result,
            Err(HierarchicalTrainingError::GradientDiagnosticTimeBudget)
        ));
        assert!(!finish_report(&mut output, "oracle", start, result).unwrap());
        assert!(output.starts_with(&prefix));
        let footer: Value = serde_json::from_slice(&output[prefix.len()..]).unwrap();
        assert_eq!(footer["record"], "summary");
        assert_eq!(footer["complete"], false);
        assert_eq!(footer["reason"], "time_budget");
        let mut failed = prefix.clone();
        assert!(
            finish_report(
                &mut failed,
                "oracle",
                start,
                Err(invalid("synthetic failure"))
            )
            .is_err()
        );
        assert_eq!(failed, prefix);
        let mut complete = Vec::new();
        assert!(finish_report(&mut complete, "oracle", Instant::now(), Ok(())).unwrap());
        let footer: Value = serde_json::from_slice(&complete).unwrap();
        assert_eq!(footer["complete"], true);
        assert_eq!(footer["reason"], "completed");
    }

    #[test]
    fn direct_fit_preserves_frozen_model_and_strictly_decreases_objective() {
        use super::super::super::tests::{decision, trainer};
        let t = trainer();
        let original = t.model_id().unwrap();
        let rows = [decision(600), decision(800)];
        let refs = rows.iter().collect::<Vec<_>>();
        for loss in [FitLoss::Joint, FitLoss::Action] {
            let result = fit(
                &t.generator,
                t.blueprint.centre(),
                &refs,
                loss,
                Instant::now(),
            )
            .unwrap();
            assert!(result.point.value < result.initial_value);
            assert!(result.iterations > 0);
            assert_ne!(&result.point.profile, t.blueprint.centre());
            assert!(result.trace.windows(2).all(|pair| {
                pair[1]["objective_sum"].as_f64().unwrap()
                    < pair[0]["objective_sum"].as_f64().unwrap()
            }));
            assert!(result.evaluations <= MAX_EVALUATIONS);
            assert!(result.iterations <= MAX_ITERATIONS);
            assert_eq!(t.model_id().unwrap(), original);
            assert_eq!(result.trace.len(), result.iterations + 1);
        }
    }

    #[test]
    fn cross_component_dots_preserve_sign_and_sum() {
        let h = [vec![1.0, 2.0], vec![-1.0, 0.0], vec![0.0, 1.0]];
        let q = [vec![2.0, -1.0], vec![1.0, 0.0], vec![0.0, 3.0]];
        let result = transfer_matrix(&h, &q);
        assert_eq!(
            result,
            [[0.0, 1.0, 6.0], [-2.0, -1.0, 0.0], [-1.0, 0.0, 3.0]]
        );
        assert_eq!(result.iter().flatten().sum::<f64>(), 6.0);
    }
}
