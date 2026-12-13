//! Joint antithetic response law and its capacity boundary.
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
        return Err(trace_joint_mass!(
            "time_cells p={p:?} lo={lo:e} hi={hi:e} cut={cut:e}"
        ));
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
        return Err(trace_joint_mass!(
            "size_cells kind={kind:?} n={} sum={:e}",
            result.len(),
            result.iter().map(|(_, p)| p).sum::<f64>()
        ));
    }
    Ok(result)
}

fn relative_entropy(p: f64, reference: f64) -> Result<f64, GeneratorError> {
    if !p.is_finite() || p < 0.0 || !reference.is_finite() || reference < 0.0 {
        return Err(trace_joint_mass!(
            "relative_entropy p={p:e} reference={reference:e}"
        ));
    }
    if p == 0.0 {
        return Ok(0.0);
    }
    if reference == 0.0 {
        return Err(trace_joint_mass!(
            "relative_entropy p={p:e} reference={reference:e}"
        ));
    }
    Ok(p * (p.ln() - reference.ln()))
}

// Bounded odd contrast of the original joint conditional law. The reference
// expectation is removed analytically on the complete cell partition.
// Saturation is the boundary of this particular family, not a global optimum.
fn joint_pair_with_gain(
    reference: &[f64],
    plus: &[f64],
    minus: &[f64],
    redistributable: &[bool],
    action_plus: f64,
    action_minus: f64,
    log_gain: Option<f64>,
) -> Result<Vec<CellPair>, GeneratorError> {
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
        return Err(trace_joint_mass!(
            "joint_pair inputs n={} plus_n={} minus_n={} active_n={} ap={action_plus:e} am={action_minus:e} sums={:?}",
            reference.len(),
            plus.len(),
            minus.len(),
            redistributable.len(),
            [
                reference.iter().sum::<f64>(),
                plus.iter().sum::<f64>(),
                minus.iter().sum::<f64>()
            ]
        ));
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
        .ok_or_else(|| {
            trace_joint_mass!("joint_pair missing supported anchor active_mass={active_mass:e}")
        })?;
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
    // Finite gain is continuous at the centre, with the exact saturation
    // boundary used by the capacity diagnostic. None is diagnostic only.
    let (scale, derivative_scale) = match log_gain {
        Some(theta) => {
            let gain = theta.exp();
            let t = gain * radius;
            if !gain.is_finite() || gain <= 0.0 || !t.is_finite() {
                return Err(trace_joint_mass!(
                    "joint_pair gain theta={theta:e} gain={gain:e} radius={radius:e} t={t:e}"
                ));
            }
            (t / (1.0 + t), (t / (1.0 + t)) / (1.0 + t))
        }
        None => (1.0, 0.0),
    };
    let result: Vec<CellPair> = reference
        .iter()
        .zip(contrast)
        .zip(redistributable)
        .map(|((&r, v), &active)| {
            let direction = if !active || radius == 0.0 || r == 0.0 {
                0.0
            } else {
                amplitude * (((v - anchor) - mean) / radius)
            };
            let delta = direction * scale;
            let plus_factor = action_plus + delta;
            let minus_factor = action_minus - delta;
            // Test strict positivity before multiplying by a possibly subnormal
            // reference mass. IEEE-754 rounding of a positive product can be zero.
            if !plus_factor.is_finite() || !minus_factor.is_finite()
                || plus_factor < 0.0 || minus_factor < 0.0
                || (log_gain.is_some() && r > 0.0 && (plus_factor <= 0.0 || minus_factor <= 0.0))
            {
                return Err(trace_joint_mass!("joint_pair invalid factors r={r:e} plus={plus_factor:e} minus={minus_factor:e} log_gain={log_gain:?}"));
            }
            Ok(CellPair {
                plus: r * plus_factor,
                minus: r * minus_factor,
                derivative: r * direction * derivative_scale,
                plus_factor,
                minus_factor,
            })
        }).collect::<Result<Vec<_>, GeneratorError>>()?;
    if result.iter().any(|v| {
        ![v.plus, v.minus, v.derivative]
            .iter()
            .all(|x| x.is_finite())
            || v.plus < 0.0
            || v.minus < 0.0
    }) || (result.iter().map(|v| v.plus).sum::<f64>() - action_plus).abs() > 1e-10
        || (result.iter().map(|v| v.minus).sum::<f64>() - action_minus).abs() > 1e-10
        || result.iter().map(|v| v.derivative).sum::<f64>().abs() > 1e-10
    {
        return Err(trace_joint_mass!(
            "joint_pair output log_gain={log_gain:?} radius={radius:e} scale={scale:e} ap={action_plus:e} am={action_minus:e} sums={:?} first_bad={:?}",
            [
                result.iter().map(|v| v.plus).sum::<f64>(),
                result.iter().map(|v| v.minus).sum::<f64>(),
                result.iter().map(|v| v.derivative).sum::<f64>()
            ],
            result
                .iter()
                .zip(reference)
                .enumerate()
                .find_map(|(i, (v, &r))| (!v.plus.is_finite()
                    || !v.minus.is_finite()
                    || !v.derivative.is_finite()
                    || v.plus < 0.0
                    || v.minus < 0.0)
                    .then_some((i, r, v.plus, v.minus, v.derivative)))
        ));
    }
    Ok(result)
}

#[derive(Clone, Copy)]
struct CellPair {
    plus: f64,
    minus: f64,
    derivative: f64,
    plus_factor: f64,
    minus_factor: f64,
}

#[cfg(test)]
fn joint_pair(
    reference: &[f64],
    plus: &[f64],
    minus: &[f64],
    active: &[bool],
    action_plus: f64,
    action_minus: f64,
) -> Result<Vec<(f64, f64)>, GeneratorError> {
    Ok(joint_pair_with_gain(
        reference,
        plus,
        minus,
        active,
        action_plus,
        action_minus,
        None,
    )?
    .iter()
    .map(|v| (v.plus, v.minus))
    .collect())
}

#[derive(Clone, Copy)]
struct SizeCell {
    amount: f32,
    median: u32,
    timing: TimingDistribution,
}

struct ActionCells {
    kind: ActionKind,
    sizes: Vec<SizeCell>,
    reference: Vec<f64>,
    pairs: Vec<CellPair>,
}

/// One context and one latent; both signs are built from the same reference.
/// The execution law has finite gain; the boundary is private to diagnostics.
pub(crate) struct ConservativeJointKernel {
    reference_action: [f64; ACTION_COUNT],
    action_plus: [f64; ACTION_COUNT],
    action_minus: [f64; ACTION_COUNT],
    actions: Vec<ActionCells>,
}

impl ConservativeJointKernel {
    pub(crate) fn action_probabilities(&self) -> &[f64; ACTION_COUNT] {
        &self.action_plus
    }

    /// Relative likelihoods on reference support, before multiplying by the
    /// conditional reference mass. Preserve tiny-cell ratios in f64.
    pub(crate) fn cell_likelihood_ratios(&self) -> Result<(Vec<f64>, Vec<f64>), GeneratorError> {
        let mut plus = Vec::new();
        let mut minus = Vec::new();
        for action in &self.actions {
            let base = self.reference_action[usize::from(action_id(action.kind))];
            if !base.is_finite() || base <= 0.0 {
                return Err(trace_joint_mass!(
                    "joint likelihood ratio invalid reference action={base:e}"
                ));
            }
            for (&reference, pair) in action.reference.iter().zip(&action.pairs) {
                if reference == 0.0 {
                    plus.push(0.0);
                    minus.push(0.0);
                    continue;
                }
                let a = pair.plus_factor / base;
                let b = pair.minus_factor / base;
                if !a.is_finite()
                    || !b.is_finite()
                    || a < 0.0
                    || b < 0.0
                    || (a + b - 2.0).abs() > 1e-10
                {
                    return Err(trace_joint_mass!(
                        "joint likelihood ratio invalid base={base:e} reference={reference:e} plus={a:e} minus={b:e}"
                    ));
                }
                plus.push(a);
                minus.push(b);
            }
        }
        Ok((plus, minus))
    }

    pub(crate) fn cell_distributions(&self) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut reference = Vec::new();
        let mut current = Vec::new();
        let mut reflected = Vec::new();
        for action in &self.actions {
            let i = usize::from(action_id(action.kind));
            reference.extend(
                action
                    .reference
                    .iter()
                    .map(|&r| self.reference_action[i] * r),
            );
            current.extend(action.pairs.iter().map(|p| p.plus));
            reflected.extend(action.pairs.iter().map(|p| p.minus));
        }
        (reference, current, reflected)
    }

    pub(crate) fn statistics(&self) -> Result<[f64; 6], GeneratorError> {
        let mut result = [0.0_f64; 6];
        for action in &self.actions {
            let i = usize::from(action_id(action.kind));
            let p0 = self.reference_action[i];
            let ap = self.action_plus[i];
            let am = self.action_minus[i];
            result[0] += 0.5 * (relative_entropy(ap, p0)? + relative_entropy(am, p0)?);
            let total_p = action.pairs.iter().map(|v| v.plus).sum::<f64>();
            let total_m = action.pairs.iter().map(|v| v.minus).sum::<f64>();
            result[5] = result[5]
                .max((total_p - ap).abs())
                .max((total_m - am).abs());
            for (r, pair) in action
                .reference
                .as_chunks::<3>()
                .0
                .iter()
                .zip(action.pairs.as_chunks::<3>().0)
            {
                let r_size = p0 * r.iter().sum::<f64>();
                let p_size = pair.iter().map(|v| v.plus).sum::<f64>();
                let m_size = pair.iter().map(|v| v.minus).sum::<f64>();
                result[1] +=
                    0.5 * (relative_entropy(p_size, r_size)? + relative_entropy(m_size, r_size)?);
                result[3] += p0 * r[2];
                for (&r, v) in r.iter().zip(pair) {
                    let r = p0 * r;
                    result[2] +=
                        0.5 * (relative_entropy(v.plus, r)? + relative_entropy(v.minus, r)?);
                    result[4] += 0.5 * (0.5 * (v.plus + v.minus) - r).abs();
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
            return Err(trace_joint_mass!("joint statistics result={result:?}"));
        }
        Ok(result)
    }

    // The human wager is projected to the exact executable BB bin; the
    // timing law uses that bin's representative, not the original amount.
    fn locate(
        &self,
        observation: &GeneratorObservation,
        legal: &LegalActionSpace,
    ) -> Result<(&ActionCells, usize, usize), GeneratorError> {
        let (stack, _) = observation.validated_facts(*legal)?;
        let kind = observation.observed.kind;
        let action = self
            .actions
            .iter()
            .find(|a| a.kind == kind)
            .ok_or(GeneratorError::IllegalObservedAction)?;
        let size = if let Some(bounds) = legal.bounds(kind) {
            let amount = stack
                * observation
                    .observed
                    .sizing
                    .ok_or(GeneratorError::InvalidObservedWager)?
                    .amount_over_stack_before;
            let tick = bounds.index(amount)?;
            let grid = BbSizingGrid::new(bounds)?;
            if tick == grid.ticks {
                grid.count
            } else {
                grid.position(tick)?
            }
        } else {
            0
        };
        let s = action
            .sizes
            .get(size)
            .ok_or(GeneratorError::InvalidObservedWager)?;
        let ms = observation
            .observed
            .decision_time_ms
            .ok_or(GeneratorError::InvalidEncodedObservation)?;
        let cell = 3 * size + usize::from(ms > s.median);
        Ok((action, size, cell))
    }

    pub(crate) fn cell_index(
        &self,
        observation: &GeneratorObservation,
        legal: &LegalActionSpace,
    ) -> Result<usize, GeneratorError> {
        let (action, _, cell) = self.locate(observation, legal)?;
        let prefix: usize = self
            .actions
            .iter()
            .take_while(|a| a.kind != action.kind)
            .map(|a| a.pairs.len())
            .sum();
        Ok(prefix + cell)
    }

    /// Both NLLs use the identical executable measure: BB representative
    /// (all-in separate) and rounded integer milliseconds, including zero.
    pub(crate) fn score(
        &self,
        observation: &GeneratorObservation,
        legal: &LegalActionSpace,
    ) -> Result<(ScoringLoss, ScoringLoss), GeneratorError> {
        let (action, size, cell) = self.locate(observation, legal)?;
        let s = action.sizes[size];
        let ms = observation
            .observed
            .decision_time_ms
            .ok_or(GeneratorError::InvalidEncodedObservation)?;
        let interval_mass = rounded_ms_mass(s.timing, ms)?;
        let i = usize::from(action_id(action.kind));
        let r_size = action.reference[3 * size..3 * size + 3].iter().sum::<f64>();
        let p_size = action.pairs[3 * size..3 * size + 3]
            .iter()
            .map(|p| p.plus)
            .sum::<f64>();
        let r_cell = action.reference[cell];
        let t_mass = r_cell / r_size;
        let p_cell = action.pairs[cell].plus;
        let ap = self.action_plus[i];
        let r_action = self.reference_action[i];
        if [
            interval_mass,
            r_size,
            p_size,
            r_cell,
            t_mass,
            p_cell,
            ap,
            r_action,
        ]
        .iter()
        .any(|p| !p.is_finite() || *p <= 0.0)
        {
            return Err(trace_joint_mass!(
                "joint score ms={ms} cell={cell} values={:?}",
                [
                    interval_mass,
                    r_size,
                    p_size,
                    r_cell,
                    t_mass,
                    p_cell,
                    ap,
                    r_action
                ]
            ));
        }
        let score = |a: f64, size: f64, timing: f64| ScoringLoss {
            action: a,
            sizing: size,
            timing,
            total: a + size + timing,
        };
        let timing = -interval_mass.ln();
        Ok((
            score(-r_action.ln(), -r_size.ln(), timing),
            score(
                -ap.ln(),
                -(p_size / ap).ln(),
                timing - (p_cell / p_size).ln() + t_mass.ln(),
            ),
        ))
    }

    /// Sample exactly the conditional cell law, then the original reference
    /// timing restricted to that cell. The returned derivative is d log P(Y|z)/d theta.
    pub(crate) fn sample_conditioned(
        &self,
        observation: &GeneratorObservation,
        legal: &LegalActionSpace,
        kind: ActionKind,
        cell_draw: f64,
        timing_draw: f64,
    ) -> Result<(GeneratorObservation, f64), GeneratorError> {
        if !(0.0..1.0).contains(&cell_draw)
            || !(0.0..1.0).contains(&timing_draw)
            || timing_draw == 0.0
        {
            return Err(GeneratorError::InvalidRandomDraw);
        }
        let a = self
            .actions
            .iter()
            .find(|a| a.kind == kind)
            .ok_or(GeneratorError::IllegalObservedAction)?;
        let mass = a.pairs.iter().map(|p| p.plus).sum::<f64>();
        if !mass.is_finite() || mass <= 0.0 {
            return Err(trace_joint_mass!(
                "sample_conditioned kind={kind:?} mass={mass:e}"
            ));
        }
        let mut cumulative = 0.0;
        let target = cell_draw * mass;
        let (index, pair) = a
            .pairs
            .iter()
            .enumerate()
            .find(|(_, p)| {
                cumulative += p.plus;
                target < cumulative
            })
            .ok_or_else(|| trace_joint_mass!("sample_conditioned kind={kind:?} target={target:e} cumulative={cumulative:e} mass={mass:e} draw={cell_draw:e}"))?;
        if index % 3 == 2 {
            return Err(GeneratorError::InvalidGeneratedTiming);
        }
        let size = a.sizes[index / 3];
        let ms = sample_ms_in_cell(size.timing, size.median, index % 3, timing_draw)?;
        let y = NeuralBehaviourGenerator::observation_from_amount_and_time(
            observation,
            legal,
            kind,
            size.amount,
            ms,
        )?;
        let derivative = pair.derivative / pair.plus;
        if !derivative.is_finite() {
            return Err(GeneratorError::NonFiniteGradient);
        }
        Ok((y, derivative))
    }
}

// Discrete mass under the original log1p-normal, using stable differences
// of the Gaussian tail. At zero, all negative rounded times share the atom.
fn rounded_ms_mass(t: TimingDistribution, ms: u32) -> Result<f64, GeneratorError> {
    let hi = ((f64::from(ms) + 1.5).ln() - t.log1p_ms_mean) / t.log1p_ms_std;
    let p = if ms == 0 {
        normal_tail(-hi)
    } else {
        let lo = ((f64::from(ms) + 0.5).ln() - t.log1p_ms_mean) / t.log1p_ms_std;
        if lo >= 0.0 {
            normal_tail(lo) - normal_tail(hi)
        } else {
            normal_tail(-hi) - normal_tail(-lo)
        }
    };
    if !p.is_finite() || p <= 0.0 {
        return Err(trace_joint_mass!(
            "rounded_ms_mass ms={ms} timing={t:?} hi={hi:e} p={p:e}"
        ));
    }
    Ok(p)
}

// Inversion on integer milliseconds, not a resampling fallback. For the
// upper half use the survival function to preserve tiny tail masses.
fn sample_ms_in_cell(
    t: TimingDistribution,
    median: u32,
    cell: usize,
    u: f64,
) -> Result<u32, GeneratorError> {
    let boundary = |ms: u32| ((f64::from(ms) + 1.5).ln() - t.log1p_ms_mean) / t.log1p_ms_std;
    let (mut lo, mut hi, target) = match cell {
        0 => (0, median, u * normal_tail(-boundary(median))),
        1 if median < u32::MAX => {
            let left = normal_tail(boundary(median));
            let right = normal_tail(boundary(u32::MAX));
            (median + 1, u32::MAX, (1.0 - u) * left + u * right)
        }
        _ => return Err(GeneratorError::InvalidGeneratedTiming),
    };
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let reached = if cell == 0 {
            normal_tail(-boundary(mid)) >= target
        } else {
            normal_tail(boundary(mid)) <= target
        };
        if reached {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Ok(lo)
}

impl NeuralBehaviourGenerator {
    /// Capacity boundary, using the same builder as finite-gain execution.
    pub(crate) fn conservative_joint_capacity_pair(
        &self,
        centre: &BehaviourProfile,
        offset: &[f64],
        observation: &GeneratorObservation,
        legal: &LegalActionSpace,
        log_gain: f64,
    ) -> Result<[f64; 6], GeneratorError> {
        self.build_conservative_joint(centre, offset, observation, legal, log_gain, None)?
            .statistics()
    }

    pub(crate) fn conservative_joint_kernel(
        &self,
        centre: &BehaviourProfile,
        offset: &[f64],
        observation: &GeneratorObservation,
        legal: &LegalActionSpace,
        action_log_gain: f64,
        joint_log_gain: f64,
    ) -> Result<ConservativeJointKernel, GeneratorError> {
        self.build_conservative_joint(
            centre,
            offset,
            observation,
            legal,
            action_log_gain,
            Some(joint_log_gain),
        )
    }

    fn build_conservative_joint(
        &self,
        centre: &BehaviourProfile,
        offset: &[f64],
        observation: &GeneratorObservation,
        legal: &LegalActionSpace,
        log_gain: f64,
        joint_log_gain: Option<f64>,
    ) -> Result<ConservativeJointKernel, GeneratorError> {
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
        let mut actions = Vec::new();
        for kind in KINDS {
            let i = usize::from(action_id(kind));
            if !legal.allowed(kind) {
                continue;
            }
            if p0[i] <= 0.0 {
                return Err(trace_joint_mass!(
                    "build_conservative_joint kind={kind:?} p0={p0:?}"
                ));
            }
            let sizes = size_cells(self, &state0, kind, legal, stack, to_call)?;
            let sp = size_cells(self, &state_plus, kind, legal, stack, to_call)?;
            let sm = size_cells(self, &state_minus, kind, legal, stack, to_call)?;
            if sizes.len() != sp.len() || sizes.len() != sm.len() {
                return Err(GeneratorError::InvalidModelShape);
            }
            let mut size_details = Vec::with_capacity(sizes.len());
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
                size_details.push(SizeCell {
                    amount,
                    median: ms as u32,
                    timing: TimingDistribution {
                        log1p_ms_mean: raw0[0],
                        log1p_ms_std: softplus(raw0[1]) + MIN_TIMING_SCALE,
                    },
                });
                reference.extend(t0.map(|p| s0 * p));
                plus.extend(tp.map(|p| s_p * p));
                minus.extend(tm.map(|p| s_m * p));
            }
            let redistributable: Vec<bool> = (0..reference.len()).map(|i| i % 3 != 2).collect();
            let pairs = joint_pair_with_gain(
                &reference,
                &plus,
                &minus,
                &redistributable,
                a_plus[i],
                a_minus[i],
                joint_log_gain,
            )?;
            actions.push(ActionCells {
                kind,
                sizes: size_details,
                reference,
                pairs,
            });
        }
        Ok(ConservativeJointKernel {
            reference_action: p0,
            action_plus: a_plus,
            action_minus: a_minus,
            actions,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn finite_gain_pair_has_exact_reflection_and_gradient() {
        let reference = [0.2, 0.3, 0.1, 0.4];
        let plus = [0.4, 0.2, 0.1, 0.3];
        let minus = [0.1, 0.2, 0.3, 0.4];
        let active = [true, true, true, false];
        for theta in [-2.0, 0.0, 3.0, 8.0] {
            let build = |theta| {
                joint_pair_with_gain(&reference, &plus, &minus, &active, 0.7, 0.1, Some(theta))
                    .unwrap()
            };
            let current = build(theta);
            let high = build(theta + 1e-5);
            let low = build(theta - 1e-5);
            let reflected =
                joint_pair_with_gain(&reference, &minus, &plus, &active, 0.1, 0.7, Some(theta))
                    .unwrap();
            for i in 0..reference.len() {
                assert!((current[i].plus + current[i].minus - 0.8 * reference[i]).abs() < 1e-12);
                assert!((current[i].plus - reflected[i].minus).abs() < 1e-12);
                assert!((current[i].derivative + reflected[i].derivative).abs() < 1e-12);
                assert!(((high[i].plus - low[i].plus) / 2e-5 - current[i].derivative).abs() < 1e-9);
                assert!(current[i].plus > 0.0 && current[i].minus > 0.0);
            }
            assert_eq!(current[3].derivative, 0.0);
            assert_eq!(current[3].plus, 0.7 * reference[3]);
        }
        assert!(
            joint_pair_with_gain(
                &reference,
                &plus,
                &minus,
                &active,
                0.7,
                0.1,
                Some(f64::INFINITY)
            )
            .is_err()
        );
    }

    #[test]
    fn integer_time_inversion_matches_reference_cell_cdf() {
        for timing in [
            TimingDistribution {
                log1p_ms_mean: -0.5,
                log1p_ms_std: 0.8,
            },
            TimingDistribution {
                log1p_ms_mean: 7.0,
                log1p_ms_std: 0.4,
            },
        ] {
            let median = timing.log1p_ms_mean.exp_m1().max(0.0).round() as u32;
            let cdf = |ms: u32| {
                normal_tail(
                    -((f64::from(ms) + 1.5).ln() - timing.log1p_ms_mean) / timing.log1p_ms_std,
                )
            };
            for cell in 0..2 {
                let (lower, upper) = if cell == 0 {
                    (0.0, cdf(median))
                } else {
                    (cdf(median), cdf(u32::MAX))
                };
                for u in [0.00001, 0.13, 0.5, 0.9, 0.99999] {
                    let ms = sample_ms_in_cell(timing, median, cell, u).unwrap();
                    assert_eq!(usize::from(ms > median), cell);
                    let c = (cdf(ms) - lower) / (upper - lower);
                    let prev = if ms == 0 {
                        0.0
                    } else {
                        (cdf(ms - 1) - lower) / (upper - lower)
                    };
                    assert!(c + 1e-12 >= u && prev <= u + 1e-12);
                    let mass = rounded_ms_mass(timing, ms).unwrap();
                    assert!(
                        mass > 0.0
                            && (mass - (cdf(ms) - if ms == 0 { 0.0 } else { cdf(ms - 1) })).abs()
                                < 1e-12
                    );
                }
            }
        }
    }

    #[test]
    fn finite_joint_sampler_and_score_use_identical_response_law() {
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
        let legal = legal();
        let offset = [0.2, -0.3];
        let kernel = g
            .conservative_joint_kernel(&z0, &offset, &observation, &legal, 3.0, 2.0)
            .unwrap();
        assert_eq!(
            *kernel.action_probabilities(),
            g.conservative_action_kernel(&z0, &offset, &observation, &legal, 3.0)
                .unwrap()
                .0
        );
        let (reference, plus, minus) = kernel.cell_distributions();
        for ((&r, &p), &m) in reference.iter().zip(&plus).zip(&minus) {
            assert!((0.5 * (p + m) - r).abs() < 1e-12);
        }
        for kind in KINDS {
            if !legal.allowed(kind) {
                continue;
            }
            for u in [0.01, 0.23, 0.5, 0.73, 0.99] {
                let (y, gradient) = kernel
                    .sample_conditioned(&observation, &legal, kind, u, 0.47)
                    .unwrap();
                assert_eq!(y.observed.kind, kind);
                y.validate_legality(legal).unwrap();
                let index = kernel.cell_index(&y, &legal).unwrap();
                let (r, p) = kernel.score(&y, &legal).unwrap();
                assert!(((r.total - p.total) - (plus[index] / reference[index]).ln()).abs() < 1e-9);
                let high = g
                    .conservative_joint_kernel(&z0, &offset, &observation, &legal, 3.0, 2.0 + 1e-5)
                    .unwrap()
                    .score(&y, &legal)
                    .unwrap()
                    .1;
                let low = g
                    .conservative_joint_kernel(&z0, &offset, &observation, &legal, 3.0, 2.0 - 1e-5)
                    .unwrap()
                    .score(&y, &legal)
                    .unwrap()
                    .1;
                assert!((gradient + (high.total - low.total) / 2e-5).abs() < 1e-7);
            }
        }
        let centre = g
            .conservative_joint_kernel(&z0, &[0.0, 0.0], &observation, &legal, 3.0, 2.0)
            .unwrap();
        let (r, p, m) = centre.cell_distributions();
        assert_eq!(r, p);
        assert_eq!(r, m);
    }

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
    fn finite_gain_accepts_rounded_underflow_but_rejects_zero_factor() {
        // The overflow cell from the J2 failure: 38 positive subnormal units.
        let tiny = f64::from_bits(38);
        let ap = 0.5604997118117403;
        let am = 0.0010577122196328559;
        let r = [0.5, 0.5, tiny];
        let p = [0.51, 0.49, 0.0];
        let m = [0.49, 0.51, 0.0];
        let active = [true, true, false];
        let theta = Some(7.551564566292293);
        let q = joint_pair_with_gain(&r, &p, &m, &active, ap, am, theta).unwrap();
        assert_eq!(q[2].plus.to_bits(), 21);
        assert_eq!(q[2].minus, 0.0);
        assert_eq!(q[2].derivative, 0.0);
        assert!((q.iter().map(|v| v.plus).sum::<f64>() - ap).abs() < 1e-12);
        assert!((q.iter().map(|v| v.minus).sum::<f64>() - am).abs() < 1e-12);
        assert!(q.iter().map(|v| v.derivative).sum::<f64>().abs() < 1e-12);
        for (&reference, cell) in r.iter().zip(&q) {
            assert!((cell.plus + cell.minus - reference * (ap + am)).abs() < 1e-12);
        }
        let reflected = joint_pair_with_gain(&r, &m, &p, &active, am, ap, theta).unwrap();
        for (a, b) in q.iter().zip(&reflected) {
            assert_eq!(a.plus, b.minus);
            assert_eq!(a.minus, b.plus);
        }
        // A genuine zero factor at finite gain is still an error.
        assert!(matches!(
            joint_pair_with_gain(&r, &p, &m, &active, ap, 0.0, theta),
            Err(GeneratorError::InvalidProbabilityMass)
        ));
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
