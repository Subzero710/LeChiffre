//! Conservative specialization of the reference action law.
use super::*;
use crate::behavioural::ContinuousFeature;

// The normalized odd perturbation has zero total mass, and its amplitude
// is strictly bounded by every legal reference probability. Symmetric
// integration therefore preserves the full reference law exactly.
fn conservative_action_probabilities(
    base: [f64; ACTION_COUNT],
    plus: [f64; ACTION_COUNT],
    minus: [f64; ACTION_COUNT],
    log_gain: f64,
) -> Result<([f64; ACTION_COUNT], [f64; ACTION_COUNT]), GeneratorError> {
    let gain = log_gain.exp();
    if !gain.is_finite() || gain <= 0.0 {
        return Err(trace_joint_mass!(
            "conservative_action_probabilities base={base:?} plus={plus:?} minus={minus:?} log_gain={log_gain:e}"
        ));
    }
    let mut d = [0.0; ACTION_COUNT];
    let mut m = 0.0_f64;
    for i in 0..ACTION_COUNT {
        d[i] = 0.5 * (plus[i] - minus[i]);
        if base[i] == 0.0 {
            if plus[i] != 0.0 || minus[i] != 0.0 {
                return Err(trace_joint_mass!(
                    "conservative_action_probabilities base={base:?} plus={plus:?} minus={minus:?} log_gain={log_gain:e}"
                ));
            }
        } else {
            m = m.max(d[i].abs() / base[i]);
        }
    }
    let denom = 1.0 + gain * m;
    if !denom.is_finite() {
        return Err(trace_joint_mass!(
            "conservative_action_probabilities base={base:?} plus={plus:?} minus={minus:?} log_gain={log_gain:e}"
        ));
    }
    let p = std::array::from_fn(|i| base[i] + (gain / denom) * d[i]);
    let derivative = std::array::from_fn(|i| (gain / denom) * (d[i] / denom));
    if p.iter()
        .zip(base)
        .any(|(&v, b)| !v.is_finite() || (b > 0.0 && v <= 0.0))
        || (p.iter().sum::<f64>() - 1.0).abs() > 1e-10
        || derivative.iter().any(|x| !x.is_finite())
    {
        return Err(trace_joint_mass!(
            "conservative_action_probabilities base={base:?} plus={plus:?} minus={minus:?} log_gain={log_gain:e}"
        ));
    }
    Ok((p, derivative))
}

mod joint_capacity;

type ConservativeActionInputs = (
    [f64; ACTION_COUNT],
    [f64; ACTION_COUNT],
    [f64; ACTION_COUNT],
);

/// Boundary of the same odd coupling, not a second executable policy.
fn conservative_action_limit(
    base: [f64; ACTION_COUNT],
    plus: [f64; ACTION_COUNT],
    minus: [f64; ACTION_COUNT],
) -> Result<[f64; ACTION_COUNT], GeneratorError> {
    let mut relative = [0.0; ACTION_COUNT];
    for i in 0..ACTION_COUNT {
        if base[i] == 0.0 {
            if plus[i] != 0.0 || minus[i] != 0.0 {
                return Err(trace_joint_mass!());
            }
        } else {
            relative[i] = 0.5 * (plus[i] - minus[i]) / base[i];
        }
    }
    let m = relative.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    // Identically zero odd direction: the family is constant for all gains.
    if m == 0.0 {
        return Ok(base);
    }
    let limit = std::array::from_fn(|i| base[i] * (1.0 + relative[i] / m));
    if limit.iter().any(|&p| !p.is_finite() || p < 0.0)
        || (limit.iter().sum::<f64>() - 1.0).abs() > 1e-10
    {
        return Err(trace_joint_mass!());
    }
    Ok(limit)
}

impl NeuralBehaviourGenerator {
    /// The reference conditional response law, given an explicitly legal action.
    pub(crate) fn sample_conditioned_action_encoded(
        &self,
        centre: &BehaviourProfile,
        observation: &GeneratorObservation,
        legal: &LegalActionSpace,
        draws: GeneratorDraws,
        kind: ActionKind,
    ) -> Result<GeneratorObservation, GeneratorError> {
        draws.validate()?;
        observation.validated_facts(*legal)?;
        let pass = self.forward_features(
            centre,
            encoded_context_features(
                observation.street,
                observation.actor_position,
                &observation.context_values,
                &observation.context_present,
            ),
            *legal,
        )?;
        self.sample_encoded_given_action(&pass, observation, legal, draws, kind)
    }

    fn sample_encoded_given_action(
        &self,
        pass: &ForwardPass,
        observation: &GeneratorObservation,
        legal: &LegalActionSpace,
        draws: GeneratorDraws,
        kind: ActionKind,
    ) -> Result<GeneratorObservation, GeneratorError> {
        let (stack, to_call) = observation.validated_facts(*legal)?;
        if !legal.allowed(kind) {
            return Err(GeneratorError::IllegalObservedAction);
        }
        let amount = match kind {
            ActionKind::Fold | ActionKind::Check => 0.0,
            ActionKind::Call => to_call.min(stack),
            ActionKind::Bet | ActionKind::Raise => {
                let bounds = legal
                    .bounds(kind)
                    .ok_or(GeneratorError::IllegalObservedAction)?;
                let raw = self
                    .parameters
                    .sizing
                    .forward(&sizing_input(&pass.state, kind));
                sample_wager(bounds, &raw, draws.sizing, draws.all_in)?
            }
        };
        let fraction = f64::from(amount / stack);
        let raw = self
            .parameters
            .timing
            .forward(&timing_input(&pass.state, kind, fraction));
        let timing = TimingDistribution {
            log1p_ms_mean: raw[0],
            log1p_ms_std: softplus(raw[1]) + MIN_TIMING_SCALE,
        };
        if !timing.log1p_ms_mean.is_finite() || !timing.log1p_ms_std.is_finite() {
            return Err(GeneratorError::NonFiniteOutput);
        }
        let ms = timing.sample_ms(draws.timing_1, draws.timing_2)?;
        Self::observation_from_amount_and_time(observation, legal, kind, amount, ms)
    }

    fn observation_from_amount_and_time(
        observation: &GeneratorObservation,
        legal: &LegalActionSpace,
        kind: ActionKind,
        amount: f32,
        ms: u32,
    ) -> Result<GeneratorObservation, GeneratorError> {
        let (stack, _) = observation.validated_facts(*legal)?;
        if !legal.allowed(kind) {
            return Err(GeneratorError::IllegalObservedAction);
        }
        let pot = observation.context_values[0];
        let sizing = match kind {
            ActionKind::Fold => None,
            ActionKind::Check => Some(ActionSizing {
                amount_over_pot_before: 0.0,
                amount_over_stack_before: 0.0,
                raise_increment_over_pot_before: None,
            }),
            ActionKind::Call | ActionKind::Bet | ActionKind::Raise => {
                if pot <= 0.0 {
                    return Err(GeneratorError::InvalidEncodedObservation);
                }
                Some(ActionSizing {
                    amount_over_pot_before: amount / pot,
                    amount_over_stack_before: amount / stack,
                    raise_increment_over_pot_before: (kind == ActionKind::Raise).then(|| {
                        (observation.context_values[2] + amount - observation.context_values[4])
                            / pot
                    }),
                })
            }
        };
        let aggressive = matches!(kind, ActionKind::Bet | ActionKind::Raise);
        let streak = |index: usize| -> Result<u32, GeneratorError> {
            let before = f64::from(observation.context_values[index]);
            if before.fract() != 0.0 || before < 0.0 || before > f64::from(u32::MAX) {
                return Err(GeneratorError::InvalidEncodedObservation);
            }
            if aggressive {
                (before as u32)
                    .checked_add(1)
                    .ok_or(GeneratorError::InvalidEncodedObservation)
            } else {
                Ok(0)
            }
        };
        let mut generated = observation.clone();
        generated.observed = ObservedAction {
            kind,
            is_all_in: matches!(kind, ActionKind::Call | ActionKind::Bet | ActionKind::Raise)
                && close(amount, stack),
            sizing,
            actor_aggression_streak_after: streak(
                ContinuousFeature::ActorAggressionStreakBefore as usize,
            )?,
            table_aggression_streak_after: streak(
                ContinuousFeature::TableAggressionStreakBefore as usize,
            )?,
            decision_time_ms: Some(ms),
        };
        generated.validate_legality(*legal)?;
        Ok(generated)
    }

    /// Action specialization of the reference law, with an odd displacement
    /// and a learned positive gain. Offsets are f64 to preserve reflection
    /// before the forward pass, without rounding reflected f32 profiles.
    pub(crate) fn conservative_action_kernel(
        &self,
        centre: &BehaviourProfile,
        offset: &[f64],
        observation: &GeneratorObservation,
        legal: &LegalActionSpace,
        log_gain: f64,
    ) -> Result<([f64; ACTION_COUNT], [f64; ACTION_COUNT]), GeneratorError> {
        let (base, plus, minus) =
            self.conservative_action_inputs(centre, offset, observation, legal)?;
        conservative_action_probabilities(base, plus, minus, log_gain)
    }

    /// Diagnostic pair: finite-gain law and its analytic infinite-gain limit.
    /// Limit probabilities may be zero; this law is never used for execution.
    pub(crate) fn conservative_action_kernel_and_limit(
        &self,
        centre: &BehaviourProfile,
        offset: &[f64],
        observation: &GeneratorObservation,
        legal: &LegalActionSpace,
        log_gain: f64,
    ) -> Result<([f64; ACTION_COUNT], [f64; ACTION_COUNT]), GeneratorError> {
        let (base, plus, minus) =
            self.conservative_action_inputs(centre, offset, observation, legal)?;
        let (current, _) = conservative_action_probabilities(base, plus, minus, log_gain)?;
        Ok((current, conservative_action_limit(base, plus, minus)?))
    }

    fn conservative_action_inputs(
        &self,
        centre: &BehaviourProfile,
        offset: &[f64],
        observation: &GeneratorObservation,
        legal: &LegalActionSpace,
    ) -> Result<ConservativeActionInputs, GeneratorError> {
        observation.validated_facts(*legal)?;
        if offset.len() != centre.dimension()
            || centre.dimension() != self.latent.dimension()
            || offset.iter().any(|x| !x.is_finite())
        {
            return Err(GeneratorError::InvalidModelShape);
        }
        let evaluate = |sign: f64| {
            let mut input = encoded_context_features(
                observation.street,
                observation.actor_position,
                &observation.context_values,
                &observation.context_present,
            );
            input.extend(
                centre
                    .as_slice()
                    .iter()
                    .zip(offset)
                    .map(|(&z, &d)| f64::from(z) + sign * d),
            );
            let state = self
                .parameters
                .state
                .forward(&input)
                .into_iter()
                .map(f64::tanh)
                .collect::<Vec<_>>();
            masked_softmax(&self.parameters.action.forward(&state), *legal)
        };
        let base = evaluate(0.0)?;
        if KINDS
            .iter()
            .any(|&kind| legal.allowed(kind) && base[usize::from(action_id(kind))] <= 0.0)
        {
            return Err(trace_joint_mass!());
        }
        let plus = evaluate(1.0)?;
        let minus = evaluate(-1.0)?;
        Ok((base, plus, minus))
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{ctx, legal, model, observed_bet, profile};
    use super::*;

    #[test]
    fn conservative_limit_preserves_antithetic_reference() {
        let base = [0.6, 0.4, 0.0, 0.0, 0.0];
        let plus = [0.7, 0.3, 0.0, 0.0, 0.0];
        let minus = [0.5, 0.5, 0.0, 0.0, 0.0];
        let limit = conservative_action_limit(base, plus, minus).unwrap();
        let reflected = conservative_action_limit(base, minus, plus).unwrap();
        let current = conservative_action_probabilities(base, plus, minus, 18.0)
            .unwrap()
            .0;
        for i in 0..ACTION_COUNT {
            assert!((0.5 * (limit[i] + reflected[i]) - base[i]).abs() < 1e-12);
            assert!((current[i] - limit[i]).abs() < 1e-7);
        }
        assert_eq!(limit[1], 0.0);
        assert_eq!(conservative_action_limit(base, base, base).unwrap(), base);
    }

    #[test]
    fn conditional_sampler_matches_live_sampler_for_every_legal_action() {
        let g = model();
        let z = profile();
        let unbet = ctx();
        let mut facing = ctx();
        facing.players[1].committed_this_street_bb = 2.0;
        facing.current_bet_bb = 2.0;
        facing.to_call_bb = 2.0;
        facing.min_raise_to_bb = Some(4.0);
        facing.actor_aggression_streak_before = 1;
        facing.table_aggression_streak_before = 2;
        let facing_legal = LegalActionSpace {
            fold: true,
            check: false,
            call: true,
            bet: None,
            raise: Some(WagerBounds {
                min_added_chips: 4,
                max_added_chips: 80,
                chip_unit: 1,
                big_blind_chips: 1,
            }),
        };
        let call = ObservedAction::from_exact(
            &facing,
            ExactAction {
                kind: ActionKind::Call,
                is_all_in: false,
                amount_added_bb: 2.0,
                highest_bet_after_bb: 2.0,
                decision_time_ms: Some(600),
            },
        )
        .unwrap();
        for (context, legal, real) in [
            (unbet, legal(), observed_bet(5.0)),
            (facing, facing_legal, call),
        ] {
            let (context_values, context_present) = encode_context(&context);
            let mut input = GeneratorObservation {
                street: context.street,
                actor_position: context.actor_position,
                context_values,
                context_present,
                observed: real,
            };
            let policy = g.predict(&z, &context, &legal).unwrap();
            let mut cumulative = 0.0;
            for kind in KINDS {
                let probability = policy.action_probability(kind);
                if probability == 0.0 {
                    continue;
                }
                for all_in in [0.0, 0.999999] {
                    let draws = GeneratorDraws {
                        action: cumulative + probability * 0.5,
                        sizing: 0.4,
                        all_in,
                        timing_1: 0.4,
                        timing_2: 0.5,
                    };
                    let live = policy.sample(draws).unwrap();
                    let encoded = g
                        .sample_conditioned_action_encoded(&z, &input, &legal, draws, kind)
                        .unwrap();
                    assert_eq!(encoded.observed.kind, kind);
                    assert_eq!(encoded.observed, live);
                    assert_eq!(encoded.context_values, context_values);
                    assert_eq!(encoded.context_present, context_present);
                    // A change to the original action cannot change the synthetic result.
                    input.observed = live;
                    assert_eq!(
                        g.sample_conditioned_action_encoded(&z, &input, &legal, draws, kind)
                            .unwrap(),
                        encoded
                    );
                }
                cumulative += probability;
            }
        }
    }

    #[test]
    fn reflection_conserves_reference_and_gain_gradient() {
        let base = [0.3, 0.0, 0.5, 0.0, 0.2];
        let plus = [0.1, 0.0, 0.5, 0.0, 0.4];
        let minus = [0.5, 0.0, 0.4, 0.0, 0.1];
        for theta in [-2.0, 0.0, 3.0, 8.0] {
            let (p, grad) = conservative_action_probabilities(base, plus, minus, theta).unwrap();
            let (reflected, _) =
                conservative_action_probabilities(base, minus, plus, theta).unwrap();
            let (center, _) = conservative_action_probabilities(base, base, base, theta).unwrap();
            let (hi, _) =
                conservative_action_probabilities(base, plus, minus, theta + 1e-5).unwrap();
            let (lo, _) =
                conservative_action_probabilities(base, plus, minus, theta - 1e-5).unwrap();
            assert_eq!(center, base);
            for i in 0..ACTION_COUNT {
                assert!(((p[i] + reflected[i]) * 0.5 - base[i]).abs() < 1e-12);
                assert!(((hi[i] - lo[i]) / 2e-5 - grad[i]).abs() < 1e-9);
            }
        }
        assert!(conservative_action_probabilities(base, plus, minus, f64::INFINITY).is_err());
    }
}
