//! Capacity of an action-preserving joint antithetic coupling on response cells.
//! Every executable sizing bin is retained; time is partitioned at the reference
//! median and at the upper representable millisecond boundary.
use super::*;

// Debian/libm (the Docker runtime). erfc gives both Gaussian tails directly.
#[link(name = "m")]
unsafe extern "C" {
    fn erfc(x: f64) -> f64;
}

fn normal_tail(x: f64) -> f64 {
    // SAFETY: libm's scalar erfc has no pointer arguments or mutable state.
    0.5 * unsafe { erfc(x / std::f64::consts::SQRT_2) }
}

fn time_cells(raw: &[f64], cut: f64) -> Result<[f64; 3], GeneratorError> {
    let std = softplus(raw[1]) + MIN_TIMING_SCALE;
    if !raw[0].is_finite() || !std.is_finite() || std <= 0.0 || !cut.is_finite() {
        return Err(GeneratorError::NonFiniteOutput);
    }
    let lo = (cut - raw[0]) / std;
    let hi = ((f64::from(u32::MAX) + 1.5).ln() - raw[0]) / std;
    let lower = normal_tail(-lo);
    let overflow = normal_tail(hi);
    let middle = if lo >= 0.0 {
        normal_tail(lo) - overflow
    } else {
        normal_tail(-hi) - lower
    };
    let p = [lower, middle, overflow];
    if p.iter().any(|x| !x.is_finite() || *x < 0.0) || (p.iter().sum::<f64>() - 1.0).abs() > 1e-12 {
        return Err(GeneratorError::InvalidProbabilityMass);
    }
    Ok(p)
}

// Reference and two reflected conditionals use the same executable size cells.
// A cell mass is the reference sizing mass times its conditional timing mass.
fn size_cells(
    model: &NeuralBehaviourGenerator,
    state: &[f64],
    kind: ActionKind,
    legal: &LegalActionSpace,
    stack: f32,
    to_call: f32,
) -> Result<Vec<(f32, f64)>, GeneratorError> {
    let Some(bounds) = legal.bounds(kind) else {
        return Ok(vec![(
            if kind == ActionKind::Call {
                to_call.min(stack)
            } else {
                0.0
            },
            1.0,
        )]);
    };
    let grid = BbSizingGrid::new(bounds)?;
    if grid.ticks == 0 {
        return Ok(vec![(bounds.amount(grid.ticks), 1.0)]);
    }
    let raw = model.parameters.sizing.forward(&sizing_input(state, kind));
    let shape = SizingShape::new(grid, &raw)?;
    let ordinary = sigmoid(-raw[0]);
    let mut result = Vec::with_capacity(grid.count + 1);
    for (i, &log_p) in shape.log_probs.iter().enumerate() {
        result.push((
            bounds.amount(grid.representative(i)?),
            ordinary * log_p.exp(),
        ));
    }
    result.push((bounds.amount(grid.ticks), sigmoid(raw[0])));
    if result.iter().any(|(_, p)| !p.is_finite() || *p < 0.0)
        || (result.iter().map(|(_, p)| p).sum::<f64>() - 1.0).abs() > 1e-10
    {
        return Err(GeneratorError::InvalidProbabilityMass);
    }
    Ok(result)
}

fn relative_entropy(p: f64, reference: f64) -> Result<f64, GeneratorError> {
    if !p.is_finite() || p < 0.0 || !reference.is_finite() || reference < 0.0 {
        return Err(GeneratorError::InvalidProbabilityMass);
    }
    if p == 0.0 {
        return Ok(0.0);
    }
    if reference == 0.0 {
        return Err(GeneratorError::InvalidProbabilityMass);
    }
    Ok(p * (p.ln() - reference.ln()))
}

// Bounded odd contrast of the original joint conditional law. The reference
// expectation is removed analytically on the complete cell partition.
// Saturation is the boundary of this particular family, not a global optimum.
fn joint_pair(
    reference: &[f64],
    plus: &[f64],
    minus: &[f64],
    redistributable: &[bool],
    action_plus: f64,
    action_minus: f64,
) -> Result<Vec<(f64, f64)>, GeneratorError> {
    if reference.len() != plus.len()
        || reference.len() != minus.len()
        || reference.len() != redistributable.len()
        || reference.is_empty()
        || ![action_plus, action_minus]
            .iter()
            .all(|p| p.is_finite() && *p >= 0.0)
        || [reference, plus, minus].iter().any(|v| {
            v.iter().any(|p| !p.is_finite() || *p < 0.0)
                || (v.iter().sum::<f64>() - 1.0).abs() > 1e-10
        })
    {
        return Err(GeneratorError::InvalidProbabilityMass);
    }
    let active_mass = reference
        .iter()
        .zip(redistributable)
        .filter_map(|(&r, &active)| active.then_some(r))
        .sum::<f64>();
    if active_mass <= 0.0 {
        return Err(GeneratorError::InvalidGeneratedTiming);
    }
    let contrast: Vec<f64> = reference
        .iter()
        .zip(plus)
        .zip(minus)
        .map(|((&r, &p), &m)| {
            // A cell with zero reference mass cannot be redistributed. The
            // contrast on that zero-measure cell has no effect on the law.
            if r == 0.0 { 0.0 } else { (p - m) / (r + p + m) }
        })
        .collect();
    // Subtract a supported anchor first: a constant contrast remains exactly
    // constant in floating point, including a one-cell response space.
    let anchor = reference
        .iter()
        .zip(&contrast)
        .zip(redistributable)
        .find_map(|((&r, &v), &active)| (active && r > 0.0).then_some(v))
        .ok_or(GeneratorError::InvalidProbabilityMass)?;
    let mean = reference
        .iter()
        .zip(&contrast)
        .zip(redistributable)
        .filter_map(|((&r, &v), &active)| active.then_some(r * (v - anchor)))
        .sum::<f64>()
        / active_mass;
    let radius = reference
        .iter()
        .zip(&contrast)
        .zip(redistributable)
        .filter_map(|((&r, &v), &active)| {
            (active && r > 0.0).then_some(((v - anchor) - mean).abs())
        })
        .fold(0.0_f64, f64::max);
    let amplitude = action_plus.min(action_minus);
    let result: Vec<(f64, f64)> = reference
        .iter()
        .zip(contrast)
        .zip(redistributable)
        .map(|((&r, v), &active)| {
            // A zero direction is the constant member of the family. The explicit
            // timing error cell is never specialized.
            let delta = if !active || radius == 0.0 || r == 0.0 {
                0.0
            } else {
                amplitude * (((v - anchor) - mean) / radius)
            };
            (r * (action_plus + delta), r * (action_minus - delta))
        })
        .collect();
    if result
        .iter()
        .any(|&(p, m)| !p.is_finite() || !m.is_finite() || p < 0.0 || m < 0.0)
        || (result.iter().map(|v| v.0).sum::<f64>() - action_plus).abs() > 1e-10
        || (result.iter().map(|v| v.1).sum::<f64>() - action_minus).abs() > 1e-10
    {
        return Err(GeneratorError::InvalidProbabilityMass);
    }
    Ok(result)
}

impl NeuralBehaviourGenerator {
    /// Values: action MI, action+sizing MI, full cell MI, reference overflow
    /// mass, joint pair conservation TV, and max per-sign action mass error.
    pub(crate) fn conservative_joint_capacity_pair(
        &self,
        centre: &BehaviourProfile,
        offset: &[f64],
        observation: &GeneratorObservation,
        legal: &LegalActionSpace,
        log_gain: f64,
    ) -> Result<[f64; 6], GeneratorError> {
        let (stack, to_call) = observation.validated_facts(*legal)?;
        if offset.len() != centre.dimension()
            || centre.dimension() != self.latent.dimension()
            || offset.iter().any(|v| !v.is_finite())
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
            let state: Vec<f64> = self
                .parameters
                .state
                .forward(&input)
                .into_iter()
                .map(f64::tanh)
                .collect();
            let p = masked_softmax(&self.parameters.action.forward(&state), *legal)?;
            Ok::<_, GeneratorError>((state, p))
        };
        let (state0, p0) = evaluate(0.0)?;
        let (state_plus, p_plus) = evaluate(1.0)?;
        let (state_minus, p_minus) = evaluate(-1.0)?;
        let (a_plus, _) = conservative_action_probabilities(p0, p_plus, p_minus, log_gain)?;
        let (a_minus, _) = conservative_action_probabilities(p0, p_minus, p_plus, log_gain)?;
        let mut result = [0.0_f64; 6];
        for kind in KINDS {
            let i = usize::from(action_id(kind));
            if !legal.allowed(kind) {
                continue;
            }
            if p0[i] <= 0.0 {
                return Err(GeneratorError::InvalidProbabilityMass);
            }
            result[0] +=
                0.5 * (relative_entropy(a_plus[i], p0[i])? + relative_entropy(a_minus[i], p0[i])?);
            let sizes = size_cells(self, &state0, kind, legal, stack, to_call)?;
            let sp = size_cells(self, &state_plus, kind, legal, stack, to_call)?;
            let sm = size_cells(self, &state_minus, kind, legal, stack, to_call)?;
            if sizes.len() != sp.len() || sizes.len() != sm.len() {
                return Err(GeneratorError::InvalidModelShape);
            }
            let mut reference = Vec::with_capacity(3 * sizes.len());
            let mut plus = Vec::with_capacity(3 * sizes.len());
            let mut minus = Vec::with_capacity(3 * sizes.len());
            for ((&(amount, s0), &(ap, s_p)), &(am, s_m)) in sizes.iter().zip(&sp).zip(&sm) {
                if amount != ap || amount != am {
                    return Err(GeneratorError::InvalidObservedWager);
                }
                let fraction = f64::from(amount / stack);
                let raw0 = self
                    .parameters
                    .timing
                    .forward(&timing_input(&state0, kind, fraction));
                let rawp =
                    self.parameters
                        .timing
                        .forward(&timing_input(&state_plus, kind, fraction));
                let rawm =
                    self.parameters
                        .timing
                        .forward(&timing_input(&state_minus, kind, fraction));
                // The median of the *rounded* reference response. The zero
                // atom includes negative unrounded times, just as sample_ms.
                let ms = raw0[0].exp_m1().max(0.0).round();
                if !ms.is_finite() || ms > f64::from(u32::MAX) {
                    return Err(GeneratorError::InvalidGeneratedTiming);
                }
                let cut = (ms + 1.5).ln();
                let t0 = time_cells(&raw0, cut)?;
                let tp = time_cells(&rawp, cut)?;
                let tm = time_cells(&rawm, cut)?;
                result[3] += p0[i] * s0 * t0[2];
                reference.extend(t0.map(|p| s0 * p));
                plus.extend(tp.map(|p| s_p * p));
                minus.extend(tm.map(|p| s_m * p));
            }
            let redistributable: Vec<bool> = (0..reference.len()).map(|i| i % 3 != 2).collect();
            let joint = joint_pair(
                &reference,
                &plus,
                &minus,
                &redistributable,
                a_plus[i],
                a_minus[i],
            )?;
            let total_p = joint.iter().map(|v| v.0).sum::<f64>();
            let total_m = joint.iter().map(|v| v.1).sum::<f64>();
            result[5] = result[5]
                .max((total_p - a_plus[i]).abs())
                .max((total_m - a_minus[i]).abs());
            for (r, pair) in reference
                .as_chunks::<3>()
                .0
                .iter()
                .zip(joint.as_chunks::<3>().0.iter())
            {
                let r_size = p0[i] * r.iter().sum::<f64>();
                let p_size = pair.iter().map(|v| v.0).sum::<f64>();
                let m_size = pair.iter().map(|v| v.1).sum::<f64>();
                result[1] +=
                    0.5 * (relative_entropy(p_size, r_size)? + relative_entropy(m_size, r_size)?);
                for (&r, &(p, m)) in r.iter().zip(pair) {
                    let r = p0[i] * r;
                    result[2] += 0.5 * (relative_entropy(p, r)? + relative_entropy(m, r)?);
                    result[4] += 0.5 * (0.5 * (p + m) - r).abs();
                }
            }
        }
        if result.iter().any(|x| !x.is_finite())
            || result[4] > 1e-10
            || result[5] > 1e-10
            || result[1] + 1e-10 < result[0]
            || result[2] + 1e-10 < result[1]
            || result[2] > std::f64::consts::LN_2 + 1e-10
        {
            return Err(GeneratorError::InvalidProbabilityMass);
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn joint_boundary_conserves_both_action_masses_and_reference_cells() {
        let r = [0.1, 0.3, 0.6];
        let p = [0.4, 0.3, 0.3];
        let m = [0.05, 0.15, 0.8];
        let q = joint_pair(&r, &p, &m, &[true; 3], 0.7, 0.1).unwrap();
        let reflected = joint_pair(&r, &m, &p, &[true; 3], 0.1, 0.7).unwrap();
        assert!((q.iter().map(|v| v.0).sum::<f64>() - 0.7).abs() < 1e-12);
        assert!((q.iter().map(|v| v.1).sum::<f64>() - 0.1).abs() < 1e-12);
        for ((&r, &(p, m)), &(mp, mm)) in r.iter().zip(&q).zip(&reflected) {
            assert!((p + m - 0.8 * r).abs() < 1e-12);
            assert!((p - mm).abs() < 1e-12 && (m - mp).abs() < 1e-12);
        }
        let null = joint_pair(&r, &r, &r, &[true; 3], 0.7, 0.1).unwrap();
        for (&r, &(p, m)) in r.iter().zip(&null) {
            assert_eq!(p, 0.7 * r);
            assert_eq!(m, 0.1 * r);
        }
    }
    #[test]
    fn error_cell_is_not_specialized() {
        let r = [0.1, 0.3, 0.6];
        let p = [0.4, 0.3, 0.3];
        let m = [0.05, 0.15, 0.8];
        let q = joint_pair(&r, &p, &m, &[true, true, false], 0.7, 0.1).unwrap();
        assert_eq!(q[2], (0.7 * r[2], 0.1 * r[2]));
        assert!((q.iter().map(|v| v.0).sum::<f64>() - 0.7).abs() < 1e-12);
        assert!((q.iter().map(|v| v.1).sum::<f64>() - 0.1).abs() < 1e-12);
    }

    #[test]
    fn generator_joint_capacity_preserves_current_action_information() {
        use super::super::super::tests::{ctx, legal, model, observed_bet, profile};
        let context = ctx();
        let (context_values, context_present) = encode_context(&context);
        let observation = GeneratorObservation {
            street: context.street,
            actor_position: context.actor_position,
            context_values,
            context_present,
            observed: observed_bet(5.0),
        };
        let g = model();
        let z0 = profile();
        for offset in [[0.0, 0.0], [0.2, -0.3], [-0.2, 0.3]] {
            let values = g
                .conservative_joint_capacity_pair(&z0, &offset, &observation, &legal(), 3.0)
                .unwrap();
            assert!(values[4] < 1e-12 && values[5] < 1e-12);
            let base = g
                .action_probabilities_encoded(&z0, &observation, &legal())
                .unwrap();
            let plus = g
                .conservative_action_kernel(&z0, &offset, &observation, &legal(), 3.0)
                .unwrap()
                .0;
            let minus = g
                .conservative_action_kernel(&z0, &offset.map(|v| -v), &observation, &legal(), 3.0)
                .unwrap()
                .0;
            let expected = base
                .iter()
                .zip(plus)
                .zip(minus)
                .map(|((&r, p), m)| {
                    0.5 * (relative_entropy(p, r).unwrap() + relative_entropy(m, r).unwrap())
                })
                .sum::<f64>();
            assert!((values[0] - expected).abs() < 1e-12);
            assert!(values[2] + 1e-12 >= values[0]);
            if offset == [0.0, 0.0] {
                assert!(values[2].abs() < 1e-12);
            }
        }
    }

    #[test]
    fn rounded_time_partition_includes_zero_and_overflow() {
        let p = time_cells(&[0.0, 0.0], 1.5_f64.ln()).unwrap();
        assert!(p[0] > 0.5 && p[1] > 0.0 && p[2] > 0.0);
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let max_cut = (f64::from(u32::MAX) + 1.5).ln();
        let p = time_cells(&[22.0, 0.0], max_cut).unwrap();
        assert_eq!(p[1], 0.0);
    }
}
