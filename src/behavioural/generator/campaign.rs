use super::*;
use crate::behavioural::baseline_adaptation::l2;

/// Parameter gradients on a single campaign snapshot, before Adam scaling.
pub(crate) struct ObjectiveGradient(Gradients);

impl ObjectiveGradient {
    pub(crate) fn zero(model: &NeuralBehaviourGenerator) -> Self {
        Self(Gradients::new(&model.parameters))
    }

    pub(crate) fn from_batch(batch: &GeneratorGradientBatch) -> Result<Self, GeneratorError> {
        Ok(Self(batch.averaged_gradients()?))
    }

    #[cfg(test)]
    pub(crate) fn action_bias(&self, index: usize) -> f64 {
        self.0.action.bias[index]
    }

    fn layers(&self) -> [&LayerGradients; 6] {
        [
            &self.0.state,
            &self.0.action,
            &self.0.sizing,
            &self.0.timing,
            &self.0.modulation_context,
            &self.0.modulation_latent,
        ]
    }

    pub(crate) fn add_scaled(&mut self, other: &Self, scale: f64) {
        let gradients = &mut self.0;
        for (target, source) in [
            &mut gradients.state,
            &mut gradients.action,
            &mut gradients.sizing,
            &mut gradients.timing,
            &mut gradients.modulation_context,
            &mut gradients.modulation_latent,
        ]
        .into_iter()
        .zip(other.layers())
        {
            for (a, b) in target
                .weights
                .iter_mut()
                .chain(&mut target.bias)
                .zip(source.weights.iter().chain(&source.bias))
            {
                *a += scale * b;
            }
        }
    }

    pub(crate) fn dot(&self, other: &Self) -> f64 {
        self.layers()
            .into_iter()
            .zip(other.layers())
            .flat_map(|(a, b)| {
                a.weights
                    .iter()
                    .chain(&a.bias)
                    .zip(b.weights.iter().chain(&b.bias))
            })
            .map(|(a, b)| a * b)
            .sum()
    }
}

impl ObjectiveGradient {
    fn displacement(before: &NeuralBehaviourGenerator, after: &NeuralBehaviourGenerator) -> Self {
        let mut out = Self::zero(before);
        let p = &before.parameters;
        let q = &after.parameters;
        for ((target, old), new) in [
            &mut out.0.state,
            &mut out.0.action,
            &mut out.0.sizing,
            &mut out.0.timing,
            &mut out.0.modulation_context,
            &mut out.0.modulation_latent,
        ]
        .into_iter()
        .zip([
            &p.state,
            &p.action,
            &p.sizing,
            &p.timing,
            &p.modulation_context,
            &p.modulation_latent,
        ])
        .zip([
            &q.state,
            &q.action,
            &q.sizing,
            &q.timing,
            &q.modulation_context,
            &q.modulation_latent,
        ]) {
            for ((d, &a), &b) in target
                .weights
                .iter_mut()
                .zip(old.weights())
                .zip(new.weights())
            {
                *d = f64::from(b) - f64::from(a);
            }
            for ((d, &a), &b) in target.bias.iter_mut().zip(old.biases()).zip(new.biases()) {
                *d = f64::from(b) - f64::from(a);
            }
        }
        out
    }

    fn moved_model(
        &self,
        before: &NeuralBehaviourGenerator,
    ) -> Result<NeuralBehaviourGenerator, GeneratorError> {
        fn layer(old: &DenseLayer, delta: &LayerGradients) -> Result<DenseLayer, GeneratorError> {
            let weights = old
                .weights()
                .iter()
                .zip(&delta.weights)
                .map(|(&w, d)| (f64::from(w) + d) as f32)
                .collect();
            let bias = old
                .biases()
                .iter()
                .zip(&delta.bias)
                .map(|(&w, d)| (f64::from(w) + d) as f32)
                .collect();
            DenseLayer::new(old.input_width(), old.output_width(), weights, bias)
        }
        let p = &before.parameters;
        NeuralBehaviourGenerator::new(
            before.latent_config(),
            GeneratorParameters {
                state: layer(&p.state, &self.0.state)?,
                modulation_context: layer(&p.modulation_context, &self.0.modulation_context)?,
                modulation_latent: layer(&p.modulation_latent, &self.0.modulation_latent)?,
                action: layer(&p.action, &self.0.action)?,
                sizing: layer(&p.sizing, &self.0.sizing)?,
                timing: layer(&p.timing, &self.0.timing)?,
            },
        )
    }

    fn norm(&self) -> Result<f64, GeneratorError> {
        let n = self.dot(self).sqrt();
        if n.is_finite() {
            Ok(n)
        } else {
            Err(GeneratorError::NonFiniteGradient)
        }
    }
}

fn orthogonal_basis(
    model: &NeuralBehaviourGenerator,
    guards: &[&ObjectiveGradient],
) -> Result<Vec<ObjectiveGradient>, GeneratorError> {
    let mut basis = Vec::<ObjectiveGradient>::new();
    for source in guards {
        let norm = source.norm()?;
        if norm == 0.0 {
            continue;
        } // A zero gradient imposes no first-order constraint.
        let mut unit = ObjectiveGradient::zero(model);
        unit.add_scaled(source, norm.recip());
        remove_span(&mut unit, &basis);
        let n = unit.norm()?;
        if n > 1e-10 {
            let mut normalized = ObjectiveGradient::zero(model);
            normalized.add_scaled(&unit, n.recip());
            basis.push(normalized);
        }
    }
    Ok(basis)
}

fn remove_span(vector: &mut ObjectiveGradient, basis: &[ObjectiveGradient]) {
    for _ in 0..2 {
        for unit in basis {
            let component = vector.dot(unit);
            vector.add_scaled(unit, -component);
        }
    }
}

// A direction of PARAMETER CHANGE must have nonpositive dot product with a
// loss gradient. Remove an opposing component in the orthogonal complement
// of the guards, then cap the resulting displacement, not the raw gradient.
fn protected_increment(
    model: &NeuralBehaviourGenerator,
    mut increment: ObjectiveGradient,
    guards: &[&ObjectiveGradient],
    objective: &ObjectiveGradient,
    budget: f64,
) -> Result<(ObjectiveGradient, Value), GeneratorError> {
    let raw = increment.norm()?;
    let basis = orthogonal_basis(model, guards)?;
    remove_span(&mut increment, &basis);
    let mut normal = ObjectiveGradient::zero(model);
    normal.add_scaled(objective, 1.0);
    remove_span(&mut normal, &basis);
    let norm = normal.norm()?;
    let conflict = increment.dot(&normal);
    if !conflict.is_finite() || !budget.is_finite() || budget < 0.0 {
        return Err(GeneratorError::NonFiniteGradient);
    }
    if conflict > 0.0 && norm > 0.0 {
        increment.add_scaled(&normal, -(conflict / norm) / norm);
    }
    remove_span(&mut increment, &basis);
    let projected = increment.norm()?;
    let mut applied = ObjectiveGradient::zero(model);
    applied.add_scaled(
        &increment,
        if projected > budget {
            budget / projected
        } else {
            1.0
        },
    );
    let applied_norm = applied.norm()?;
    let guard_dots = guards.iter().map(|g| applied.dot(g)).collect::<Vec<_>>();
    let guard_bounds = guards
        .iter()
        .map(|g| g.norm().map(|n| 1e-8 * raw * n))
        .collect::<Result<Vec<_>, _>>()?;
    let objective_dot = applied.dot(objective);
    let objective_bound = 1e-8 * raw * objective.norm()?;
    if applied_norm > budget + 1e-12 * raw
        || !objective_dot.is_finite()
        || objective_dot > objective_bound
        || guard_dots
            .iter()
            .zip(&guard_bounds)
            .any(|(d, b)| !d.is_finite() || d.abs() > *b)
    {
        return Err(GeneratorError::NonFiniteGradient);
    }
    Ok((
        applied,
        json!({"raw_norm":raw,"applied_norm":applied_norm,"budget":budget,
        "guard_dots":guard_dots,"guard_tolerances":guard_bounds,
        "objective_dot":objective_dot,"objective_tolerance":objective_bound}),
    ))
}

impl Adam {
    pub(crate) fn apply_gain_protected(
        &mut self,
        model: &mut NeuralBehaviourGenerator,
        objectives: [&ObjectiveGradient; 5],
        weights: [f64; 2],
    ) -> Result<Value, GeneratorError> {
        let [pop, baseline, absolute, gain, geometry] = objectives;
        let [meta_weight, geo_weight] = weights;
        let propose =
            |gradient: &ObjectiveGradient| -> Result<(Self, ObjectiveGradient), GeneratorError> {
                let mut opt = self.clone();
                let mut candidate = model.clone();
                opt.apply_gradients(&mut candidate, &gradient.0)?;
                Ok((opt, ObjectiveGradient::displacement(model, &candidate)))
            };
        let (next, base) = propose(pop)?;
        let base_norm = base.norm()?;
        let mut raw_reference = ObjectiveGradient::zero(model);
        raw_reference.add_scaled(&base, 1.0);
        // If Adam momentum itself opposes the population gradient, remove
        // that component. No alternate optimizer or raw-gradient fallback.
        let (mut displacement, base_report) =
            protected_increment(model, base, &[], pop, base_norm)?;

        let mut combined = ObjectiveGradient::zero(model);
        combined.add_scaled(pop, 1.0);
        let mut meta_report = Value::Null;
        let mut geometry_report = Value::Null;
        if meta_weight > 0.0 {
            combined.add_scaled(gain, meta_weight);
            let (_, candidate) = propose(&combined)?;
            let mut difference = ObjectiveGradient::zero(model);
            difference.add_scaled(&candidate, 1.0);
            difference.add_scaled(&raw_reference, -1.0);
            let (applied, report) = protected_increment(
                model,
                difference,
                &[pop, baseline],
                gain,
                0.5 * displacement.norm()?,
            )?;
            displacement.add_scaled(&applied, 1.0);
            meta_report = report;
            raw_reference = candidate;
        }
        if geo_weight > 0.0 {
            combined.add_scaled(geometry, geo_weight);
            let (_, candidate) = propose(&combined)?;
            let mut difference = ObjectiveGradient::zero(model);
            difference.add_scaled(&candidate, 1.0);
            difference.add_scaled(&raw_reference, -1.0);
            let (applied, report) = protected_increment(
                model,
                difference,
                &[pop, baseline, absolute, gain],
                geometry,
                0.25 * displacement.norm()?,
            )?;
            displacement.add_scaled(&applied, 1.0);
            geometry_report = report;
        }
        let updated = displacement.moved_model(model)?;
        let actual = ObjectiveGradient::displacement(model, &updated);
        let mut roundoff = ObjectiveGradient::zero(model);
        roundoff.add_scaled(&actual, 1.0);
        roundoff.add_scaled(&displacement, -1.0);
        let rounding_norm = roundoff.norm()?;
        let actual_norm = actual.norm()?;
        let population_dot = actual.dot(pop);
        let tolerance = rounding_norm * pop.norm()? + 1e-8 * actual_norm * pop.norm()?;
        if !population_dot.is_finite() || population_dot > tolerance {
            return Err(GeneratorError::NonFiniteGradient);
        }
        let report = json!({"method":"projected_realized_adam_v2", "moments":"population_only", "population":base_report,
            "meta":meta_report,"geometry":geometry_report,"rounding_norm":rounding_norm,
            "actual_displacement_norm":actual_norm,"actual_population_dot":population_dot,
            "actual_population_tolerance":tolerance});
        *model = updated;
        *self = next;
        Ok(report)
    }

    pub(crate) fn apply_objective(
        &mut self,
        model: &mut NeuralBehaviourGenerator,
        gradient: ObjectiveGradient,
    ) -> Result<(), GeneratorError> {
        self.apply_gradients(model, &gradient.0)
    }
}

// A proper importance-balanced score. q is the conditional law in the
// reweighted population; p is still the actual law used for prediction.
// For a true conditional law r, E_r[-w_y log q_y] is minimized at p=r.
fn balanced_action_loss(
    p: [f64; ACTION_COUNT],
    actual: usize,
    weights: &[f64; ACTION_COUNT],
) -> Result<(f64, [f64; ACTION_COUNT]), GeneratorError> {
    if actual >= ACTION_COUNT
        || weights.iter().any(|w| !w.is_finite() || *w <= 0.0)
        || p.iter().any(|v| !v.is_finite() || *v < 0.0)
        || p[actual] <= 0.0
    {
        return Err(GeneratorError::InvalidProbabilityMass);
    }
    let mass = p.iter().zip(weights).map(|(v, w)| v * w).sum::<f64>();
    if !mass.is_finite() || mass <= 0.0 {
        return Err(GeneratorError::InvalidProbabilityMass);
    }
    let w = weights[actual];
    let loss = -w * (p[actual].ln() + w.ln() - mass.ln());
    let mut delta = std::array::from_fn(|i| w * p[i] * weights[i] / mass);
    delta[actual] -= w;
    if !loss.is_finite() || delta.iter().any(|v| !v.is_finite()) {
        return Err(GeneratorError::NonFiniteGradient);
    }
    Ok((loss, delta))
}

fn pairwise_action_loss(
    p: [f64; ACTION_COUNT],
    actual: usize,
    legal: LegalActionSpace,
    weights: &[f64; ACTION_COUNT],
) -> Result<(f64, [f64; ACTION_COUNT]), GeneratorError> {
    if actual >= ACTION_COUNT
        || !legal.allowed(KINDS[actual])
        || weights.iter().any(|w| !w.is_finite() || *w <= 0.0)
        || KINDS.iter().enumerate().any(|(i, &kind)| {
            !p[i].is_finite()
                || (legal.allowed(kind) && p[i] <= 0.0)
                || (!legal.allowed(kind) && p[i] != 0.0)
        })
    {
        return Err(GeneratorError::InvalidProbabilityMass);
    }
    let opponents = KINDS
        .iter()
        .enumerate()
        .filter(|(i, kind)| *i != actual && legal.allowed(**kind))
        .count();
    let mut delta = [0.0; ACTION_COUNT];
    if opponents == 0 {
        return Ok((0.0, delta));
    } // Deterministic legal action: no binary task.
    let a = p[actual] * weights[actual];
    let w = weights[actual] / opponents as f64;
    let mut loss = 0.0;
    for (j, &kind) in KINDS.iter().enumerate() {
        if j == actual || !legal.allowed(kind) {
            continue;
        }
        let b = p[j] * weights[j];
        let mass = a + b;
        if !mass.is_finite() || a <= 0.0 || b <= 0.0 {
            return Err(GeneratorError::InvalidProbabilityMass);
        }
        loss += w * (mass.ln() - a.ln());
        let residual = w * (b / mass);
        delta[actual] -= residual;
        delta[j] += residual;
    }
    if !loss.is_finite() || delta.iter().any(|v| !v.is_finite()) {
        return Err(GeneratorError::NonFiniteGradient);
    }
    Ok((loss, delta))
}

impl NeuralBehaviourGenerator {
    pub(crate) fn balanced_action_objective(
        &self,
        profile: &BehaviourProfile,
        observation: &GeneratorObservation,
        legal: LegalActionSpace,
        weights: &[f64; ACTION_COUNT],
        pairwise: bool,
    ) -> Result<(f64, Vec<f64>, ObjectiveGradient), GeneratorError> {
        observation.validated_facts(legal)?;
        let pass = self.forward_features(
            profile,
            encoded_context_features(
                observation.street,
                observation.actor_position,
                &observation.context_values,
                &observation.context_present,
            ),
            legal,
        )?;
        let actual = usize::from(action_id(observation.observed.kind));
        let (mut loss, mut delta) = balanced_action_loss(pass.probabilities, actual, weights)?;
        if pairwise {
            let (extra, derivative) =
                pairwise_action_loss(pass.probabilities, actual, legal, weights)?;
            loss += extra;
            for (g, v) in delta.iter_mut().zip(derivative) {
                *g += v;
            }
        }
        let mut gradient = ObjectiveGradient::zero(self);
        let mut hidden =
            self.parameters
                .action
                .backward(&pass.state, &delta, Some(&mut gradient.0.action));
        for (g, &s) in hidden.iter_mut().zip(&pass.state) {
            *g *= 1.0 - s * s;
        }
        let input = self.state_backward(&pass, &hidden, Some(&mut gradient.0), None)?;
        if input.iter().any(|v| !v.is_finite()) {
            return Err(GeneratorError::NonFiniteGradient);
        }
        Ok((loss, input[GENERATOR_CONTEXT_WIDTH..].to_vec(), gradient))
    }

    pub(crate) fn objective_gradient(
        &self,
        profile: &BehaviourProfile,
        observation: &GeneratorObservation,
        legal: LegalActionSpace,
    ) -> Result<(TrainingLoss, ObjectiveGradient), GeneratorError> {
        let (loss, gradient) = loss_gradients_encoded(self, profile, observation, legal)?;
        Ok((loss, ObjectiveGradient(gradient)))
    }
}

/// The executable joint law uses the existing legal BB classes (including the
/// all-in atom). Each class induces its existing representative chip amount;
/// timing is the normal density in log1p(ms) at that amount.
pub(crate) struct JointProbe {
    encoded: Vec<f64>,
    legal: LegalActionSpace,
    branches: Vec<ProbeBranch>,
}

struct ProbeBranch {
    kind: ActionKind,
    grid: Option<BbSizingGrid>,
    amounts: Vec<(i64, f64)>, // exact chips (0 for non-wagers), amount / stack
}

pub(crate) struct JointPrediction {
    forward: ForwardPass,
    branches: Vec<BranchPrediction>,
}

struct BranchPrediction {
    sizing: Option<SizingPrediction>,
    outcomes: Vec<Outcome>,
}

struct SizingPrediction {
    raw: Vec<f64>,
    shape: SizingShape,
    atom: f64,
    ordinary: f64,
}

struct Outcome {
    probability: f64,
    mean: f64,
    std: f64,
    std_derivative: f64,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct JointDistance {
    pub(crate) action: f64,
    pub(crate) sizing: f64,
    pub(crate) timing: f64,
}

impl JointDistance {
    pub(crate) fn squared(self) -> f64 {
        self.action + self.sizing + self.timing
    }

    pub(crate) fn add(&mut self, other: Self, scale: f64) {
        self.action += scale * other.action;
        self.sizing += scale * other.sizing;
        self.timing += scale * other.timing;
    }

    pub(crate) fn report(self) -> Value {
        json!({
            "action_squared": self.action,
            "conditional_sizing_squared": self.sizing,
            "conditional_timing_squared": self.timing,
            "joint_squared": self.squared(),
            "joint": self.squared().sqrt(),
        })
    }
}

impl JointProbe {
    pub(crate) fn new(
        observation: &GeneratorObservation,
        legal: LegalActionSpace,
    ) -> Result<Self, GeneratorError> {
        let (stack, to_call) = observation.validated_facts(legal)?;
        let mut branches = Vec::new();
        for kind in KINDS.into_iter().filter(|&kind| legal.allowed(kind)) {
            let grid = legal.bounds(kind).map(BbSizingGrid::new).transpose()?;
            let amounts = if let Some(grid) = grid {
                let mut amounts = Vec::with_capacity(grid.count + 1);
                for i in 0..grid.count {
                    let tick = grid.representative(i)?;
                    amounts.push((
                        grid.bounds.chips(tick),
                        f64::from(grid.bounds.amount(tick) / stack),
                    ));
                }
                amounts.push((
                    grid.bounds.max_added_chips,
                    f64::from(grid.bounds.amount(grid.ticks) / stack),
                ));
                amounts
            } else {
                let fraction = if kind == ActionKind::Call {
                    f64::from(to_call.min(stack) / stack)
                } else {
                    0.0
                };
                vec![(0, fraction)]
            };
            branches.push(ProbeBranch {
                kind,
                grid,
                amounts,
            });
        }
        Ok(Self {
            legal,
            encoded: encoded_context_features(
                observation.street,
                observation.actor_position,
                &observation.context_values,
                &observation.context_present,
            ),
            branches,
        })
    }

    pub(crate) fn context(&self) -> &[f64] {
        &self.encoded
    }

    pub(crate) fn prediction(
        &self,
        model: &NeuralBehaviourGenerator,
        profile: &BehaviourProfile,
    ) -> Result<JointPrediction, GeneratorError> {
        let forward = model.forward_features(profile, self.encoded.clone(), self.legal)?;
        let timing = &model.parameters.timing;
        let width = timing.input_width();
        let mut branches = Vec::with_capacity(self.branches.len());
        for branch in &self.branches {
            let sizing = match branch.grid {
                Some(grid) if grid.count > 0 => {
                    let raw = model
                        .parameters
                        .sizing
                        .forward(&sizing_input(&forward.state, branch.kind));
                    Some(SizingPrediction {
                        shape: SizingShape::new(grid, &raw)?,
                        atom: sigmoid(raw[0]),
                        ordinary: sigmoid(-raw[0]),
                        raw,
                    })
                }
                _ => None,
            };
            let raw = timing.forward(&timing_input(&forward.state, branch.kind, 0.0));
            let mut outcomes = Vec::with_capacity(branch.amounts.len());
            for (j, &(_, fraction)) in branch.amounts.iter().enumerate() {
                let mean = raw[0] + timing.weights_f64[width - 1] * fraction;
                let scale = raw[1] + timing.weights_f64[2 * width - 1] * fraction;
                let std = softplus(scale) + MIN_TIMING_SCALE;
                let probability = match &sizing {
                    Some(s) if j == s.shape.log_probs.len() => s.atom,
                    Some(s) => s.ordinary * s.shape.log_probs[j].exp(),
                    None => 1.0,
                };
                if !mean.is_finite() || !std.is_finite() || !probability.is_finite() {
                    return Err(GeneratorError::NonFiniteOutput);
                }
                outcomes.push(Outcome {
                    probability,
                    mean,
                    std,
                    std_derivative: sigmoid(scale),
                });
            }
            branches.push(BranchPrediction { sizing, outcomes });
        }
        Ok(JointPrediction { forward, branches })
    }

    pub(crate) fn distribution(&self, prediction: &JointPrediction) -> Value {
        let branches = self
            .branches
            .iter()
            .zip(&prediction.branches)
            .map(|(probe, branch)| {
                let last = branch.outcomes.len() - 1;
                let outcomes = probe
                    .amounts
                    .iter()
                    .zip(&branch.outcomes)
                    .enumerate()
                    .map(|(i, (&(chips, fraction), outcome))| {
                        json!({
                            "chips": probe.grid.map(|_| chips),
                            "all_in_atom": probe.grid.is_some() && i == last,
                            "stack_fraction": fraction,
                            "sizing_probability": outcome.probability,
                            "timing_mean_log1p_ms": outcome.mean,
                            "timing_std_log1p_ms": outcome.std,
                        })
                    })
                    .collect::<Vec<_>>();
                json!({"action_id": action_id(probe.kind), "outcomes": outcomes})
            })
            .collect::<Vec<_>>();
        json!({"action_probabilities": prediction.forward.probabilities, "legal_branches": branches})
    }

    pub(crate) fn distance(&self, a: &JointPrediction, b: &JointPrediction) -> JointDistance {
        let mut distance = JointDistance::default();
        for ((probe, left), right) in self.branches.iter().zip(&a.branches).zip(&b.branches) {
            let k = usize::from(action_id(probe.kind));
            let pa = a.forward.probabilities[k].sqrt();
            let pb = b.forward.probabilities[k].sqrt();
            distance.action += 0.5 * (pa - pb).powi(2);
            for (x, y) in left.outcomes.iter().zip(&right.outcomes) {
                let qa = x.probability.sqrt();
                let qb = y.probability.sqrt();
                distance.sizing += pa * pb * 0.5 * (qa - qb).powi(2);
                distance.timing += (pa * pb * qa * qb) * -log_timing_affinity(x, y).exp_m1();
            }
        }
        distance
    }

    /// Analytic gradient of one squared Hellinger endpoint with the other
    /// held fixed. Use the same routine with endpoints exchanged for the other.
    pub(crate) fn distance_gradient(
        &self,
        model: &NeuralBehaviourGenerator,
        left: &JointPrediction,
        right: &JointPrediction,
    ) -> Result<ObjectiveGradient, GeneratorError> {
        let mut gradient = ObjectiveGradient::zero(model);
        let p = &model.parameters;
        let state = &left.forward.state;
        let h = state.len();
        let mut hidden = vec![0.0; h];
        let mut by_action = [0.0; ACTION_COUNT];
        for ((probe, a), b) in self
            .branches
            .iter()
            .zip(&left.branches)
            .zip(&right.branches)
        {
            let k = usize::from(action_id(probe.kind));
            let action_affinity =
                left.forward.probabilities[k].sqrt() * right.forward.probabilities[k].sqrt();
            let mut masses = Vec::with_capacity(a.outcomes.len());
            let mut timing_gradient = [0.0; 2];
            let mut timing_fraction_gradient = [0.0; 2];
            for ((x, y), &(_, fraction)) in a.outcomes.iter().zip(&b.outcomes).zip(&probe.amounts) {
                let mass = action_affinity
                    * x.probability.sqrt()
                    * y.probability.sqrt()
                    * log_timing_affinity(x, y).exp();
                masses.push(mass);
                let variance = x.std.powi(2) + y.std.powi(2);
                let diff = x.mean - y.mean;
                let deltas = [
                    mass * diff / (2.0 * variance),
                    -mass
                        * (0.5 / x.std - x.std / variance
                            + diff.powi(2) * x.std / (2.0 * variance.powi(2)))
                        * x.std_derivative,
                ];
                for ((sum, weighted), delta) in timing_gradient
                    .iter_mut()
                    .zip(&mut timing_fraction_gradient)
                    .zip(deltas)
                {
                    *sum += delta;
                    *weighted += delta * fraction;
                }
            }
            by_action[k] = masses.iter().sum();
            let input = timing_input(state, probe.kind, 0.0);
            let previous =
                p.timing
                    .backward(&input, &timing_gradient, Some(&mut gradient.0.timing));
            add(&mut hidden, &previous[..h]);
            for (i, delta) in timing_fraction_gradient.into_iter().enumerate() {
                gradient.0.timing.weights[(i + 1) * input.len() - 1] += delta;
            }
            if let Some(s) = &a.sizing {
                let (atom, bins) = masses
                    .split_last()
                    .ok_or(GeneratorError::InvalidProbabilityMass)?;
                let ordinary_mass: f64 = bins.iter().sum();
                let residuals = s
                    .shape
                    .log_probs
                    .iter()
                    .zip(bins)
                    .map(|(lp, m)| 0.5 * (ordinary_mass * lp.exp() - m))
                    .collect::<Vec<_>>();
                let mut raw_gradient = vec![0.0; s.raw.len()];
                raw_gradient[0] = 0.5 * (s.atom * ordinary_mass - s.ordinary * atom);
                s.shape
                    .score_gradient(&residuals, &s.raw, &mut raw_gradient)?;
                let input = sizing_input(state, probe.kind);
                let previous =
                    p.sizing
                        .backward(&input, &raw_gradient, Some(&mut gradient.0.sizing));
                add(&mut hidden, &previous[..h]);
            }
        }
        let affinity: f64 = by_action.iter().sum();
        for (g, prob) in by_action.iter_mut().zip(left.forward.probabilities) {
            *g = 0.5 * (affinity * prob - *g);
        }
        let previous = p
            .action
            .backward(state, &by_action, Some(&mut gradient.0.action));
        add(&mut hidden, &previous);
        for (g, s) in hidden.iter_mut().zip(state) {
            *g *= 1.0 - s * s;
        }
        let _ = model.state_backward(&left.forward, &hidden, Some(&mut gradient.0), None)?;
        Ok(gradient)
    }

    pub(crate) fn accumulate_fisher(
        &self,
        model: &NeuralBehaviourGenerator,
        prediction: &JointPrediction,
        prior_std: &[f32],
        scale: f64,
        fisher: &mut [Vec<Vec<f64>>; 3],
    ) {
        let p = &model.parameters;
        let h = prediction.forward.state.len();
        let state = p
            .state
            .weights_f64
            .chunks_exact(p.state.input_width())
            .zip(
                p.modulation_latent
                    .weights_f64
                    .chunks_exact(p.modulation_latent.input_width()),
            )
            .zip(&prediction.forward.context_factor)
            .zip(&prediction.forward.state)
            .map(|(((row, modulation), &c), &s)| {
                row[GENERATOR_CONTEXT_WIDTH..]
                    .iter()
                    .zip(modulation)
                    .zip(prior_std)
                    .map(|((w, u), &std)| (w + c * u) * (1.0 - s * s) * f64::from(std))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let jacobian = |layer: &DenseLayer| {
            layer
                .weights_f64
                .chunks_exact(layer.input_width())
                .map(|row| {
                    let mut result = vec![0.0; prior_std.len()];
                    for (w, derivative) in row[..h].iter().zip(&state) {
                        axpy(&mut result, derivative, *w);
                    }
                    result
                })
                .collect::<Vec<_>>()
        };
        let action = jacobian(&p.action);
        let sizing = jacobian(&p.sizing);
        let timing = jacobian(&p.timing);
        covariance(
            &mut fisher[0],
            prediction
                .forward
                .probabilities
                .iter()
                .copied()
                .zip(action.iter().map(Vec::as_slice)),
            scale,
        );
        for (probe, branch) in self.branches.iter().zip(&prediction.branches) {
            let weight =
                scale * prediction.forward.probabilities[usize::from(action_id(probe.kind))];
            if let Some(s) = &branch.sizing {
                outer(&mut fisher[1], &sizing[0], weight * s.atom * s.ordinary);
                let mut basis_jacobians = Vec::with_capacity(s.shape.basis.len());
                for basis in &s.shape.basis {
                    let mut jac = vec![0.0; prior_std.len()];
                    for (&w, row) in basis.weights.iter().zip(&sizing[1 + basis.first..]) {
                        axpy(&mut jac, row, w);
                    }
                    basis_jacobians.push(jac);
                }
                covariance(
                    &mut fisher[1],
                    s.shape
                        .log_probs
                        .iter()
                        .map(|lp| lp.exp())
                        .zip(basis_jacobians.iter().map(Vec::as_slice)),
                    weight * s.ordinary,
                );
            }
            // Gaussian Fisher in (mean, raw scale) is diagonal. Sum the exact
            // expectation over legal actions and all executable sizing outcomes.
            let mut mean_weight = 0.0;
            let mut scale_weight = 0.0;
            for outcome in &branch.outcomes {
                mean_weight += outcome.probability / outcome.std.powi(2);
                scale_weight +=
                    2.0 * outcome.probability * (outcome.std_derivative / outcome.std).powi(2);
            }
            outer(&mut fisher[2], &timing[0], weight * mean_weight);
            outer(&mut fisher[2], &timing[1], weight * scale_weight);
        }
    }
}

fn log_timing_affinity(a: &Outcome, b: &Outcome) -> f64 {
    let variance = a.std.powi(2) + b.std.powi(2);
    -0.5 * ((a.std - b.std).powi(2) / (2.0 * a.std * b.std)).ln_1p()
        - (a.mean - b.mean).powi(2) / (4.0 * variance)
}

fn axpy(target: &mut [f64], source: &[f64], scale: f64) {
    for (x, y) in target.iter_mut().zip(source) {
        *x += scale * y;
    }
}

fn outer(target: &mut [Vec<f64>], row: &[f64], weight: f64) {
    for (output, &x) in target.iter_mut().zip(row) {
        axpy(output, row, weight * x);
    }
}

fn covariance<'a>(
    target: &mut [Vec<f64>],
    rows: impl Iterator<Item = (f64, &'a [f64])> + Clone,
    scale: f64,
) {
    let mut mean = vec![0.0; target.len()];
    for (probability, row) in rows.clone() {
        axpy(&mut mean, row, probability);
    }
    let mut centered = mean.clone();
    for (probability, row) in rows {
        for ((value, x), m) in centered.iter_mut().zip(row).zip(&mean) {
            *value = x - m;
        }
        outer(target, &centered, scale * probability);
    }
}

pub(crate) fn gradient_components(components: &[Vec<f64>; 3]) -> Value {
    let norms = components.each_ref().map(|g| l2(g));
    let dots = components.each_ref().map(|a| {
        components
            .each_ref()
            .map(|b| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>())
    });
    let cosine = std::array::from_fn::<_, 3, _>(|i| {
        std::array::from_fn::<_, 3, _>(|j| {
            let product = norms[i] * norms[j];
            (product > 0.0).then(|| dots[i][j] / product)
        })
    });
    json!({"order": ["action", "sizing", "timing"], "vectors": components,
           "norms": norms, "dot_products": dots, "cosines": cosine})
}

#[cfg(test)]
mod tests {
    #[test]
    fn pairwise_score_preserves_true_conditional_law() {
        let bounds = super::super::tests::legal().bet.unwrap();
        let legal = LegalActionSpace {
            fold: true,
            check: false,
            call: true,
            bet: None,
            raise: Some(bounds),
        };
        let p = [0.2, 0.0, 0.7, 0.0, 0.1];
        let weights = [1.0, 0.7, 0.5, 3.0, 4.0];
        let risk = |q| {
            [0, 2, 4]
                .into_iter()
                .map(|i| p[i] * pairwise_action_loss(q, i, legal, &weights).unwrap().0)
                .sum::<f64>()
        };
        assert!(risk(p) < risk([0.3, 0.0, 0.4, 0.0, 0.3]));
        for i in [0, 2, 4] {
            let (_, g) = pairwise_action_loss(p, i, legal, &weights).unwrap();
            assert_eq!(g[1], 0.0);
            assert_eq!(g[3], 0.0);
            for j in [0, 2, 4] {
                let perturb = |x: f64| {
                    let mut q = p;
                    q[j] *= x.exp();
                    let s = q.iter().sum::<f64>();
                    q.map(|v| v / s)
                };
                let numeric = (pairwise_action_loss(perturb(1e-5), i, legal, &weights)
                    .unwrap()
                    .0
                    - pairwise_action_loss(perturb(-1e-5), i, legal, &weights)
                        .unwrap()
                        .0)
                    / 2e-5;
                assert!((numeric - g[j]).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn realized_adam_protects_population_and_rejects_conflicting_increment() {
        let mut model = super::super::tests::model();
        let mut optimizer = Adam::new(&model, 0.001).unwrap();
        let mut pop = ObjectiveGradient::zero(&model);
        pop.0.action.bias[1] = 2.0;
        let mut meta = ObjectiveGradient::zero(&model);
        meta.0.action.bias[1] = -20.0;
        meta.0.action.bias[3] = 1.0;
        let mut geometry = ObjectiveGradient::zero(&model);
        geometry.0.action.bias[1] = -100.0;
        geometry.0.action.bias[3] = -100.0;
        geometry.0.state.bias[0] = 1.0;
        let before = model.clone();
        let mut reference = before.clone();
        let mut population_optimizer = optimizer.clone();
        population_optimizer
            .apply_gradients(&mut reference, &pop.0)
            .unwrap();
        let report = optimizer
            .apply_gain_protected(
                &mut model,
                [&pop, &pop, &meta, &meta, &geometry],
                [0.5, 0.2],
            )
            .unwrap();
        assert_eq!(optimizer.steps(), 1);
        assert_eq!(
            optimizer.checkpoint_value(),
            population_optimizer.checkpoint_value()
        );
        assert!(
            report["actual_population_dot"].as_f64().unwrap()
                <= report["actual_population_tolerance"].as_f64().unwrap()
        );
        let actual = ObjectiveGradient::displacement(&before, &model);
        assert!(actual.0.action.bias[1] < 0.0);
        assert!(actual.0.action.bias[3] < 0.0);
        assert!(actual.0.state.bias[0] < 0.0);
    }

    #[test]
    fn balanced_action_score_is_proper_and_respects_illegality() {
        let truth = [0.2, 0.0, 0.6, 0.0, 0.2];
        let weights = [1.0, 1.0, 0.5, 2.0, 4.0];
        let expected = |p| -> f64 {
            [0, 2, 4]
                .into_iter()
                .map(|i| truth[i] * balanced_action_loss(p, i, &weights).unwrap().0)
                .sum()
        };
        assert!(expected(truth) < expected([0.3, 0.0, 0.4, 0.0, 0.3]));
        let mut mean = [0.0; ACTION_COUNT];
        for i in [0, 2, 4] {
            let (_, gradient) = balanced_action_loss(truth, i, &weights).unwrap();
            assert_eq!(gradient[1], 0.0);
            assert_eq!(gradient[3], 0.0);
            for (g, value) in mean.iter_mut().zip(gradient) {
                *g += truth[i] * value;
            }
        }
        assert!(mean.iter().all(|v| v.abs() < 1e-12));
        let (_, gradient) = balanced_action_loss(truth, 4, &weights).unwrap();
        let delta = 1e-5;
        for i in [0, 2, 4] {
            let shifted = |sign: f64| {
                let mut p = truth;
                p[i] *= (sign * delta).exp();
                let sum = p.iter().sum::<f64>();
                p.map(|x| x / sum)
            };
            let plus = balanced_action_loss(shifted(1.0), 4, &weights).unwrap().0;
            let minus = balanced_action_loss(shifted(-1.0), 4, &weights).unwrap().0;
            assert!(((plus - minus) / (2.0 * delta) - gradient[i]).abs() < 1e-8);
        }
    }

    use super::*;
    use crate::behavioural::generator::tests::{ctx, legal, model, observed_bet, profile};

    fn probe(amount: f32) -> JointProbe {
        let context = ctx();
        let (context_values, context_present) = encode_context(&context);
        let obs = GeneratorObservation {
            street: context.street,
            actor_position: context.actor_position,
            context_values,
            context_present,
            observed: observed_bet(amount),
        };
        JointProbe::new(&obs, legal()).unwrap()
    }

    #[test]
    fn joint_fisher_matches_local_hellinger_and_ignores_observed_wager() {
        let probe = probe(5.0);
        let other_target = self::probe(8.0);
        let model = model();
        let centre = profile();
        let dim = centre.dimension();
        let p = probe.prediction(&model, &centre).unwrap();
        let q = other_target.prediction(&model, &centre).unwrap();
        assert_eq!(probe.distribution(&p), other_target.distribution(&q));
        assert_eq!(probe.distance(&p, &q).squared(), 0.0);
        let mut fisher = std::array::from_fn(|_| vec![vec![0.0; dim]; dim]);
        probe.accumulate_fisher(&model, &p, &vec![1.0; dim], 1.0, &mut fisher);
        let epsilon = 0.002_f32;
        let mut left = centre.as_slice().to_vec();
        let mut right = left.clone();
        left[0] -= 0.5 * epsilon;
        right[0] += 0.5 * epsilon;
        let epsilon = f64::from(right[0] - left[0]);
        let l = model.latent_config().profile(left).unwrap();
        let r = model.latent_config().profile(right).unwrap();
        let l = probe.prediction(&model, &l).unwrap();
        let r = probe.prediction(&model, &r).unwrap();
        let dist = probe.distance(&l, &r);
        for (distance, gram) in [dist.action, dist.sizing, dist.timing]
            .into_iter()
            .zip(fisher)
        {
            assert!((8.0 * distance / epsilon.powi(2) - gram[0][0]).abs() < 1e-6);
        }
    }

    fn layers(p: &mut GeneratorParameters) -> [&mut DenseLayer; 4] {
        [&mut p.state, &mut p.action, &mut p.sizing, &mut p.timing]
    }

    #[test]
    fn joint_geometry_backpropagates_through_all_heads_on_both_endpoints() {
        let probe = probe(5.0);
        let model = model();
        let z = model.latent_config().profile(vec![0.2, -0.3]).unwrap();
        let mut shifted = z.as_slice().to_vec();
        shifted[0] += 0.4;
        let shifted = model.latent_config().profile(shifted).unwrap();
        let a = probe.prediction(&model, &z).unwrap();
        let b = probe.prediction(&model, &shifted).unwrap();
        let mut analytic = probe.distance_gradient(&model, &a, &b).unwrap();
        let other = probe.distance_gradient(&model, &b, &a).unwrap();
        analytic.add_scaled(&other, 1.0);
        for (i, (d, index)) in analytic.layers().into_iter().zip([0, 1, 0, 1]).enumerate() {
            let score = |m: &NeuralBehaviourGenerator| {
                let a = probe.prediction(m, &z).unwrap();
                let b = probe.prediction(m, &shifted).unwrap();
                probe.distance(&a, &b).squared()
            };
            let mut plus = model.clone();
            let mut minus = model.clone();
            layers(&mut plus.parameters)[i].bias[index] += 0.001;
            layers(&mut minus.parameters)[i].bias[index] -= 0.001;
            let denominator = f64::from(
                layers(&mut plus.parameters)[i].bias[index]
                    - layers(&mut minus.parameters)[i].bias[index],
            );
            let numeric = (score(&plus) - score(&minus)) / denominator;
            assert!(
                (numeric - d.bias[index]).abs() < 2e-7,
                "layer {i}: {numeric} vs {}",
                d.bias[index]
            );
        }
        for (is_context, gradient) in [
            (true, &analytic.0.modulation_context),
            (false, &analytic.0.modulation_latent),
        ] {
            let index = gradient
                .weights
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
                .unwrap()
                .0;
            assert!(gradient.weights[index].abs() > 0.0);
            let score = |delta: f32| {
                let mut p = model.parameters.clone();
                let layer = if is_context {
                    &mut p.modulation_context
                } else {
                    &mut p.modulation_latent
                };
                let mut w = layer.weights().to_vec();
                w[index] += delta;
                let coordinate = w[index];
                *layer = DenseLayer::new(
                    layer.input_width(),
                    layer.output_width(),
                    w,
                    layer.biases().to_vec(),
                )
                .unwrap();
                let m = NeuralBehaviourGenerator::new(model.latent_config(), p).unwrap();
                let a = probe.prediction(&m, &z).unwrap();
                let b = probe.prediction(&m, &shifted).unwrap();
                (probe.distance(&a, &b).squared(), coordinate)
            };
            let (hi, xhi) = score(0.001);
            let (lo, xlo) = score(-0.001);
            let numeric = (hi - lo) / (f64::from(xhi) - f64::from(xlo));
            assert!((numeric - gradient.weights[index]).abs() < 2e-6 * (1.0 + numeric.abs()));
        }
    }
}
