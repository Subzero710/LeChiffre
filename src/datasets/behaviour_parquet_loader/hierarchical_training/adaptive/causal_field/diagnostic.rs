//! Fixed-checkpoint differential diagnostics; no parameter update or model selection.
use super::*;

fn norm(values: &[f64]) -> Result<f64, HierarchicalTrainingError> {
    let n = values.iter().fold(0.0_f64, |a, &b| a.hypot(b));
    if values.iter().any(|x| !x.is_finite()) || !n.is_finite() {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    Ok(n)
}

fn inspect_hand(
    model: &NeuralBehaviourGenerator,
    z: &[f64],
    hand: &Hand,
    inputs: &[CausalPrepared],
    ws: &mut CausalWorkspace,
) -> Result<Value, HierarchicalTrainingError> {
    if inputs.len() != hand.decisions.len() || inputs.len() != hand.sequence_indexes.len() {
        return Err(invalid("inconsistent diagnostic hand"));
    }
    let mut heads: [Vec<f64>; 3] = std::array::from_fn(|_| vec![0.0; z.len()]);
    let mut joint = vec![0.0; z.len()];
    let mut decisions = Vec::with_capacity(inputs.len());
    let mut score = Measure::default();
    for ((input, row), &sequence_index) in inputs
        .iter()
        .zip(&hand.decisions)
        .zip(&hand.sequence_indexes)
    {
        let d = model.causal_decision_diagnostic(z, input, ws)?;
        vector_add(&mut joint, &d.evaluation.latent_gradient, 1.0)?;
        for (sum, head) in heads.iter_mut().zip(&d.head_gradients) {
            vector_add(sum, head, 1.0)?;
        }
        score.record(&d.evaluation, row, None);
        decisions.push(json!({
            "sequence_index": sequence_index,
            "actual_action": action_id(row.0.observed.kind),
            "probabilities": d.evaluation.probabilities,
            "loss": [d.evaluation.loss.action, d.evaluation.loss.sizing, d.evaluation.loss.timing],
            "gradient_joint": d.evaluation.latent_gradient,
            "gradient_by_head": d.head_gradients,
            "preactivation": d.preactivation,
            "tanh_derivative": d.activation_derivative,
            "timing": d.timing,
        }));
    }
    let mut residual = joint.clone();
    for head in &heads {
        vector_add(&mut residual, head, -1.0)?;
    }
    let head_norms = heads
        .iter()
        .map(|g| norm(g))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(json!({
        "score": score.value()?,
        "gradient_joint": joint,
        "gradient_by_head": heads,
        "gradient_norm_by_head": head_norms,
        "gradient_joint_norm": norm(&joint)?,
        "decomposition_residual_norm": norm(&residual)?,
        "decisions": decisions,
    }))
}

/// Column j is e_j minus the exact sum of all decision Hessian products H e_j.
fn transition_jacobian(
    model: &NeuralBehaviourGenerator,
    z: &[f64],
    inputs: &[CausalPrepared],
    ws: &mut CausalWorkspace,
) -> Result<Vec<Vec<f64>>, HierarchicalTrainingError> {
    let mut matrix = vec![vec![0.0; z.len()]; z.len()];
    for j in 0..z.len() {
        let mut direction = vec![0.0; z.len()];
        direction[j] = 1.0;
        let mut column = direction.clone();
        for input in inputs {
            vector_add(
                &mut column,
                &model.causal_hessian_vector(z, input, &direction, ws)?,
                -1.0,
            )?;
        }
        for (row, value) in matrix.iter_mut().zip(column) {
            row[j] = value;
        }
    }
    Ok(matrix)
}

fn first_hand(
    model: &NeuralBehaviourGenerator,
    frame: &Frame,
    next: &[f64],
    hand: &Hand,
    inputs: &[CausalPrepared],
    ws: &mut CausalWorkspace,
) -> Result<Value, HierarchicalTrainingError> {
    let before = inspect_hand(model, &frame.z, hand, inputs, ws)?;
    if float_array(&before["gradient_joint"]).map_err(invalid)? != frame.g {
        return Err(invalid("diagnostic joint gradient differs from trajectory"));
    }
    let after = inspect_hand(model, next, hand, inputs, ws)?;
    Ok(json!({
        "z_before": frame.z,
        "z_after": next,
        "before": before,
        "after_same_observed_hand": after,
        "jacobian_before": transition_jacobian(model, &frame.z, inputs, ws)?,
        "jacobian_after_same_observed_hand": transition_jacobian(model, next, inputs, ws)?,
    }))
}

struct ActivationSummary {
    units: usize,
    zero_derivative_units: usize,
    min_derivative: f64,
    max_abs_preactivation: f64,
    sum_derivative: f64,
}

impl ActivationSummary {
    fn new() -> Self {
        Self {
            units: 0,
            zero_derivative_units: 0,
            min_derivative: 1.0,
            max_abs_preactivation: 0.0,
            sum_derivative: 0.0,
        }
    }

    fn record(&mut self, a: &[f64], d: &[f64]) -> Result<(), HierarchicalTrainingError> {
        if a.len() != d.len() || a.is_empty() {
            return Err(invalid("inconsistent activation diagnostic dimensions"));
        }
        for (&a, &d) in a.iter().zip(d) {
            if !a.is_finite() || !(0.0..=1.0).contains(&d) {
                return Err(HierarchicalTrainingError::NonFiniteUpdate);
            }
            self.units += 1;
            self.zero_derivative_units += usize::from(d == 0.0);
            self.min_derivative = self.min_derivative.min(d);
            self.max_abs_preactivation = self.max_abs_preactivation.max(a.abs());
            self.sum_derivative += d;
        }
        Ok(())
    }

    fn value(&self) -> Result<Value, HierarchicalTrainingError> {
        if self.units == 0 || !self.sum_derivative.is_finite() {
            return Err(invalid("empty or nonfinite activation summary"));
        }
        Ok(json!({
            "units": self.units,
            "zero_derivative_units": self.zero_derivative_units,
            "min_derivative": self.min_derivative,
            "max_abs_preactivation": self.max_abs_preactivation,
            "sum_derivative": self.sum_derivative,
        }))
    }
}

/// Query is inspected at Z0 and the actual Z after exactly one Support hand.
/// No Query observation enters a transition or the adjoint.
fn query_activation(
    model: &NeuralBehaviourGenerator,
    z0: &[f64],
    z1: &[f64],
    query: &[Hand],
    cache: &mut CausalPreparation,
) -> Result<Value, HierarchicalTrainingError> {
    let mut before = ActivationSummary::new();
    let mut after = ActivationSummary::new();
    let mut count = 0;
    for hand in query {
        for (obs, legal) in &hand.decisions {
            let input = cache.prepare(model, obs, *legal)?;
            let (a, d) = model.causal_activation_snapshot(z0, &input)?;
            before.record(&a, &d)?;
            let (a, d) = model.causal_activation_snapshot(z1, &input)?;
            after.record(&a, &d)?;
            count += 1;
        }
    }
    Ok(json!({"decisions":count,"at_z0":before.value()?,"after_one_support_hand":after.value()?}))
}

// Numerical failures are reported as terminal observations of the affected
// trajectory. No substituted values or derivative are used. Data, I/O and
// configuration failures still abort publication of the report.
fn trajectory_failure<W: Write>(
    writer: &mut W,
    id: u64,
    hand: &Hand,
    stage: &str,
    error: HierarchicalTrainingError,
) -> Result<bool, HierarchicalTrainingError> {
    if matches!(
        &error,
        HierarchicalTrainingError::NonFiniteUpdate
            | HierarchicalTrainingError::Generator(
                GeneratorError::NonFiniteGradient
                    | GeneratorError::NonFiniteOutput
                    | GeneratorError::NonFiniteParameter
                    | GeneratorError::InvalidProbabilityMass
            )
    ) {
        eprintln!(
            "causal diagnostic subject={id} hand={} {stage}: {error}",
            hand.index
        );
        line(
            writer,
            &json!({
                "record":"trajectory_failure",
                "subject":id,
                "hand_index":hand.index,
                "chronological_rank":hand.rank,
                "stage":stage,
                "error":error.to_string()
            }),
        )?;
        writer.flush()?;
        Ok(false)
    } else {
        Err(error)
    }
}

/// Reproduce the actual addition order of the training reverse sweep:
/// a_t = g_t + a_{t+1} + sum_d H_d(-a_{t+1}).
fn adjoint_step(
    model: &NeuralBehaviourGenerator,
    frame: &Frame,
    inputs: &[CausalPrepared],
    future: &[f64],
    ws: &mut CausalWorkspace,
) -> Result<(Vec<f64>, Value), HierarchicalTrainingError> {
    let negative = future.iter().map(|x| -*x).collect::<Vec<_>>();
    let mut current = future.to_vec();
    vector_add(&mut current, &frame.g, 1.0)?;
    let mut h_negative = vec![0.0; future.len()];
    let mut transported = future.to_vec();
    for input in inputs {
        let hv = model.causal_hessian_vector(&frame.z, input, &negative, ws)?;
        vector_add(&mut current, &hv, 1.0)?;
        vector_add(&mut h_negative, &hv, 1.0)?;
        vector_add(&mut transported, &hv, 1.0)?;
    }
    let result = json!({
        "z_before_norm":norm(&frame.z)?,
        "hand_gradient_norm":norm(&frame.g)?,
        "future_adjoint_norm":norm(future)?,
        "hessian_times_future_norm":norm(&h_negative)?,
        "transported_future_norm":norm(&transported)?,
        "current_adjoint_norm":norm(&current)?,
    });
    Ok((current, result))
}

fn inspect_trajectory<W: Write>(
    model: &NeuralBehaviourGenerator,
    z0: &[f64],
    id: u64,
    hands: &[Hand],
    query: Option<&[Hand]>,
    writer: &mut W,
) -> Result<bool, HierarchicalTrainingError> {
    if hands.is_empty() {
        return Err(invalid(format!(
            "subject {id}: empty diagnostic trajectory"
        )));
    }
    eprintln!("causal diagnostic subject={id} hands={} start", hands.len());
    let mut cache = CausalPreparation::default();
    let prepared = prepare_hands(model, hands, &mut cache)?;
    let mut ws = CausalWorkspace::default();
    let mut z = z0.to_vec();
    let mut trace = Vec::with_capacity(hands.len());
    let mut score = Measure::default();
    for (i, (hand, inputs)) in hands.iter().zip(&prepared).enumerate() {
        let frame =
            match hand_forward_prepared(model, &z, &hand.decisions, inputs, &mut score, &mut ws) {
                Ok(frame) => frame,
                Err(error) => return trajectory_failure(writer, id, hand, "forward", error),
            };
        let next = match direct_transition(&z, &frame.g) {
            Ok(next) => next,
            Err(error) => return trajectory_failure(writer, id, hand, "transition", error.into()),
        };
        if i == 0 {
            let result = match first_hand(model, &frame, &next, hand, inputs, &mut ws) {
                Ok(result) => result,
                Err(error) => {
                    return trajectory_failure(writer, id, hand, "first_hand_differential", error);
                }
            };
            line(
                writer,
                &json!({"record":"first_hand","subject":id,"hand_index":hand.index,"chronological_rank":hand.rank,"diagnostic":result}),
            )?;
            if let Some(query) = query {
                let result = match query_activation(model, z0, &next, query, &mut cache) {
                    Ok(result) => result,
                    Err(error) => {
                        return trajectory_failure(writer, id, hand, "query_activation", error);
                    }
                };
                line(
                    writer,
                    &json!({"record":"query_activation","subject":id,"diagnostic":result}),
                )?;
            }
            writer.flush()?;
        }
        z = next;
        trace.push(frame);
        if (i + 1).is_multiple_of(1024) || i + 1 == hands.len() {
            eprintln!(
                "causal diagnostic subject={id} forward={}/{}",
                i + 1,
                hands.len()
            );
        }
    }
    line(
        writer,
        &json!({
            "record":"forward_summary","subject":id,
            "hands":hands.len(),"score":score.value()?,"z_final":z
        }),
    )?;
    let mut adjoint = vec![0.0; z0.len()];
    for (i, ((hand, frame), inputs)) in hands.iter().zip(&trace).zip(&prepared).rev().enumerate() {
        let (current, metrics) = match adjoint_step(model, frame, inputs, &adjoint, &mut ws) {
            Ok(result) => result,
            Err(error) => return trajectory_failure(writer, id, hand, "reverse", error),
        };
        let mut record = json!({
            "record":"adjoint","subject":id,"hand_index":hand.index,
            "chronological_rank":hand.rank,"hand_number":hands.len()-i,
            "diagnostic":metrics
        });
        // The actual incoming and outgoing vectors for the first transition
        // permit direct verification against the full matrix in first_hand.
        if i + 1 == hands.len() {
            record["future_adjoint"] = json!(adjoint);
            record["current_adjoint"] = json!(current);
            record["hand_gradient"] = json!(frame.g);
        }
        line(writer, &record)?;
        adjoint = current;
        if (i + 1).is_multiple_of(1024) || i + 1 == hands.len() {
            eprintln!(
                "causal diagnostic subject={id} reverse={}/{}",
                i + 1,
                hands.len()
            );
        }
    }
    line(
        writer,
        &json!({"record":"trajectory_summary","subject":id,"complete":true,
            "hands":hands.len(),"decisions":score.count,"z0_adjoint":adjoint,"z0_adjoint_norm":norm(&adjoint)?
        }),
    )?;
    writer.flush()?;
    Ok(true)
}

impl BehaviourParquetDataset {
    pub fn diagnose_causal_field<P: ExactLegalityProvider, W: Write>(
        &self,
        partitions: &DatasetPartitions,
        chronology: &VerifiedHandChronology,
        checkpoint: &Value,
        provider: &mut P,
        writer: &mut W,
        scope: &str,
    ) -> Result<(), HierarchicalTrainingError> {
        if !matches!(scope, "support" | "train") {
            return Err(invalid("diagnostic scope must be support or train"));
        }
        exact_keys(checkpoint, &["id", "state"]).map_err(invalid)?;
        let state = &checkpoint["state"];
        exact_keys(state, &["format", "config", "binding", "generator", "z0"]).map_err(invalid)?;
        if state["format"] != FORMAT
            || checkpoint["id"] != data::fingerprint(state.to_string().as_bytes())
            || state["binding"] != binding(self, partitions, chronology)?
        {
            return Err(invalid(
                "causal checkpoint identity or data binding mismatch",
            ));
        }
        let cfg = Config::parse(&state["config"])?;
        let z0 = float_array(&state["z0"]).map_err(invalid)?;
        let model =
            NeuralBehaviourGenerator::from_checkpoint(&state["generator"]).map_err(invalid)?;
        if z0.len() != 32
            || model.latent_config().dimension() != 32
            || model.parameters().state.output_width() != 64
        {
            return Err(invalid("causal checkpoint requires D32/H64"));
        }
        let excluded = reserve(self, cfg.held_out)?;
        line(
            writer,
            &json!({
                "record":"header","format":"lechiffre.causal-field.differential-diagnostic.v1",
                "checkpoint_id":checkpoint["id"],"checkpoint_epochs":cfg.epochs,"scope":scope,
                "binding":state["binding"],"held_out_subject_id":cfg.held_out,
                "head_order":["action","sizing","timing"],
                "action_order":["fold","check","call","bet","raise"],
                "jacobian_layout":"rows_output_columns_input",
                "reverse_terminal_adjoint":"zero",
                "test_selected":false,"parameter_updates":0
            }),
        )?;
        let mut completed = 0;
        let mut failed = 0;
        if scope == "train" {
            let train = TrainSet::prepare(self, partitions, chronology, &excluded, provider)?;
            if train
                .subjects
                .get(&cfg.held_out)
                .is_some_and(|h| !h.is_empty())
            {
                return Err(invalid("held-out subject present in Train"));
            }
            line(
                writer,
                &json!({"record":"train_coverage","decisions":train.count,
                    "subjects":train.subjects.iter().map(|(id,h)|json!({"subject":id,"hands":h.len(),
                        "decisions":h.iter().map(|x|x.decisions.len()).sum::<usize>()})).collect::<Vec<_>>()
                }),
            )?;
            for (&id, hands) in &train.subjects {
                chronological(chronology, hands, id)?;
                if hands.is_empty() {
                    continue;
                }
                if inspect_trajectory(&model, &z0, id, hands, None, writer)? {
                    completed += 1;
                } else {
                    failed += 1;
                }
            }
        } else {
            let subjects = if cfg.held_out == 7 {
                KNOWN.into_iter().chain([7]).collect::<Vec<_>>()
            } else {
                vec![cfg.held_out]
            };
            for id in subjects {
                let known = id != cfg.held_out;
                let mut history = decode_hands(
                    self,
                    chronology,
                    id,
                    |idx| {
                        partitions.contains_train(idx)
                            && if known {
                                !excluded.contains(&idx)
                            } else {
                                excluded.contains(&idx)
                            }
                    },
                    provider,
                )?;
                let (support, query) = if known {
                    let from = history.len().checked_sub(100).ok_or_else(|| {
                        invalid(format!("subject {id}: fewer than 100 support hands"))
                    })?;
                    (
                        history.split_off(from),
                        decode_hands(
                            self,
                            chronology,
                            id,
                            |idx| {
                                partitions.contains_evaluation(EvaluationPartition::Validation, idx)
                            },
                            provider,
                        )?,
                    )
                } else {
                    if history.len() <= 100 {
                        return Err(invalid(format!(
                            "subject {id}: fewer than 101 reserved Train hands"
                        )));
                    }
                    let query = history.split_off(100);
                    (history, query)
                };
                chronological(chronology, &support, id)?;
                chronological(chronology, &query, id)?;
                if query.is_empty()
                    || chronology.end(support[99].index) > chronology.start(query[0].index)
                {
                    return Err(invalid(format!(
                        "subject {id}: query empty or not strictly after support"
                    )));
                }
                let selection = reference_selection(id, &support, &query)?;
                line(
                    writer,
                    &json!({"record":"selection","subject":id,
                        "cohort":if known{"known"}else{"unseen"},"reference":selection
                    }),
                )?;
                if inspect_trajectory(&model, &z0, id, &support, Some(&query), writer)? {
                    completed += 1;
                } else {
                    failed += 1;
                }
            }
        }
        line(
            writer,
            &json!({"record":"summary","complete":failed==0,"subjects_completed":completed,
            "subjects_with_numerical_failure":failed,"parameter_updates":0}),
        )?;
        writer.flush()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::super::tests::decision;
    use super::*;

    #[test]
    fn analytic_transition_jacobian_transports_the_same_adjoint() {
        let model =
            NeuralBehaviourGenerator::initialize(BehaviourLatentConfig::new(4).unwrap(), 8, 42)
                .unwrap();
        let z = [0.1, -0.2, 0.3, -0.4];
        let hand = Hand {
            index: 0,
            rank: 0,
            sequence_indexes: vec![0, 1],
            decisions: vec![decision(1), decision(2)],
        };
        let prepared = prepare_hands(
            &model,
            std::slice::from_ref(&hand),
            &mut CausalPreparation::default(),
        )
        .unwrap();
        let inputs = &prepared[0];
        let mut ws = CausalWorkspace::default();
        let frame = hand_forward_prepared(
            &model,
            &z,
            &hand.decisions,
            inputs,
            &mut Measure::default(),
            &mut ws,
        )
        .unwrap();
        let jacobian = transition_jacobian(&model, &z, inputs, &mut ws).unwrap();
        let future = [0.3, -0.1, 0.4, -0.2];
        let (current, _) = adjoint_step(&model, &frame, inputs, &future, &mut ws).unwrap();
        for (j, &actual) in current.iter().enumerate() {
            let expected = frame.g[j]
                + jacobian
                    .iter()
                    .zip(future)
                    .map(|(row, a)| row[j] * a)
                    .sum::<f64>();
            assert!((actual - expected).abs() <= 1e-10 * (1.0 + expected.abs()));
        }
    }
}
