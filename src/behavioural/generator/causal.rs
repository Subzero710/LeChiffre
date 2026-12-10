//! Full causal derivatives with reusable prepared observations and batched raw sums.
mod diagnostic;
use super::*;
use std::{collections::BTreeMap, sync::Arc};

// A block is only a GEMM workspace boundary, never a trajectory or optimizer boundary.
const PRODUCT_BLOCK: usize = 128;

pub(crate) struct CausalGradient(Gradients, MatrixProducts, MatrixProducts, usize);
impl CausalGradient {
    pub(crate) fn zero(model: &NeuralBehaviourGenerator) -> Self {
        Self(
            Gradients::new(&model.parameters),
            MatrixProducts::default(),
            MatrixProducts::default(),
            0,
        )
    }
    fn layers(&self) -> [&LayerGradients; 6] {
        let g = &self.0;
        [
            &g.state,
            &g.modulation_context,
            &g.modulation_latent,
            &g.action,
            &g.sizing,
            &g.timing,
        ]
    }
    #[cfg(test)]
    pub(crate) fn action_bias(&self, index: usize) -> f64 {
        self.0.action.bias[index]
    }
    fn check(&self) -> Result<(), GeneratorError> {
        if self
            .layers()
            .iter()
            .any(|g| g.weights.iter().chain(&g.bias).any(|x| !x.is_finite()))
        {
            return Err(GeneratorError::NonFiniteGradient);
        }
        Ok(())
    }
    pub(crate) fn flush(&mut self, model: &NeuralBehaviourGenerator) -> Result<(), GeneratorError> {
        if self.3 != 0 {
            self.1.add_to(&model.parameters, &mut self.0)?;
            self.2.add_to_weights(&model.parameters, &mut self.0)?;
            self.1.clear_rows();
            self.2.clear_rows();
            self.3 = 0;
        }
        self.check()
    }
    pub(crate) fn add_gradient(
        &mut self,
        model: &NeuralBehaviourGenerator,
        mut other: Self,
    ) -> Result<(), GeneratorError> {
        self.flush(model)?;
        other.flush(model)?;
        let g = &mut self.0;
        for (a, b) in [
            &mut g.state,
            &mut g.modulation_context,
            &mut g.modulation_latent,
            &mut g.action,
            &mut g.sizing,
            &mut g.timing,
        ]
        .into_iter()
        .zip(other.layers())
        {
            add(&mut a.weights, &b.weights);
            add(&mut a.bias, &b.bias);
        }
        self.check()
    }
    pub(crate) fn apply(
        mut self,
        adam: &mut Adam,
        model: &mut NeuralBehaviourGenerator,
    ) -> Result<(), GeneratorError> {
        self.flush(model)?;
        adam.apply_gradients(model, &self.0)
    }
}

pub(crate) struct CausalEvaluation {
    pub(crate) loss: ScoringLoss,
    pub(crate) probabilities: [f64; ACTION_COUNT],
    pub(crate) latent_gradient: Vec<f64>,
}

// All cached data depend only on the observation and exact legality, not G or Z.
// A dense grid is fully determined by its occupied first/last bin and count.
// For sparse grids use the full bounds as the cache key to preserve all holes.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum BasisKey {
    Dense(i128, i128, usize, usize),
    Sparse(i64, i64, i64, i64, usize),
}
#[derive(Default)]
pub(crate) struct CausalPreparation {
    bases: BTreeMap<BasisKey, Arc<[CubicBasisRow]>>,
}
struct PreparedSizing {
    ticks: usize,
    allin: bool,
    ordinary: Option<(usize, Arc<[CubicBasisRow]>)>,
}
pub(crate) struct CausalPrepared {
    context: Vec<f64>,
    kind: ActionKind,
    legal: LegalActionSpace,
    fraction: f64,
    timing: Option<f64>,
    sizing: Option<PreparedSizing>,
}
impl CausalPreparation {
    pub(crate) fn prepare(
        &mut self,
        model: &NeuralBehaviourGenerator,
        obs: &GeneratorObservation,
        legal: LegalActionSpace,
    ) -> Result<CausalPrepared, GeneratorError> {
        let (stack, to_call) = obs.validated_facts(legal)?;
        let amount = match obs.observed.kind {
            ActionKind::Fold | ActionKind::Check => 0.0,
            ActionKind::Call => to_call.min(stack),
            ActionKind::Bet | ActionKind::Raise => {
                stack
                    * obs
                        .observed
                        .sizing
                        .ok_or(GeneratorError::InvalidObservedWager)?
                        .amount_over_stack_before
            }
        };
        let sizing = if let Some(bounds) = legal.bounds(obs.observed.kind) {
            let grid = BbSizingGrid::new(bounds)?;
            let index = bounds.index(amount)?;
            let allin = index == grid.ticks;
            let ordinary = if !allin && grid.count > 1 {
                let width = model.parameters.sizing.output - 1;
                let key = if grid.dense {
                    BasisKey::Dense(
                        grid.bin_at(0),
                        grid.bin_at(grid.count - 1),
                        grid.count,
                        width,
                    )
                } else {
                    BasisKey::Sparse(
                        bounds.min_added_chips,
                        bounds.max_added_chips,
                        bounds.chip_unit,
                        bounds.big_blind_chips,
                        width,
                    )
                };
                let basis = match self.bases.entry(key) {
                    std::collections::btree_map::Entry::Occupied(e) => e.get().clone(),
                    std::collections::btree_map::Entry::Vacant(e) => {
                        let rows = (0..grid.count)
                            .map(|pos| {
                                let x = spline_coordinate(grid, pos, width);
                                if !x.is_finite() || x < 0.0 || x > (width - 3) as f64 {
                                    return Err(GeneratorError::InvalidWagerBounds);
                                }
                                Ok(cubic_basis_row(width, x))
                            })
                            .collect::<Result<Vec<_>, GeneratorError>>()?;
                        e.insert(Arc::from(rows)).clone()
                    }
                };
                Some((grid.position(index)?, basis))
            } else {
                None
            };
            Some(PreparedSizing {
                ticks: grid.ticks,
                allin,
                ordinary,
            })
        } else {
            None
        };
        Ok(CausalPrepared {
            context: encoded_context_features(
                obs.street,
                obs.actor_position,
                &obs.context_values,
                &obs.context_present,
            ),
            kind: obs.observed.kind,
            legal,
            fraction: f64::from(amount / stack),
            timing: obs
                .observed
                .decision_time_ms
                .map(|ms| f64::from(ms).ln_1p()),
            sizing,
        })
    }
}

// Reused for all decisions of one worker, including every ordinary sizing bin.
#[derive(Default)]
pub(crate) struct CausalWorkspace {
    logits: Vec<f64>,
    probabilities: Vec<f64>,
    directions: Vec<f64>,
    hidden: Vec<f64>,
    dhidden: Vec<f64>,
}

/// The sole transition of the causal pipeline. No objective acceptance test.
pub(crate) fn direct_transition(z: &[f64], gradient: &[f64]) -> Result<Vec<f64>, GeneratorError> {
    if z.len() != gradient.len() || z.is_empty() {
        return Err(GeneratorError::InvalidModelShape);
    }
    let next = z
        .iter()
        .zip(gradient)
        .map(|(x, g)| x - g)
        .collect::<Vec<_>>();
    if !z.iter().chain(gradient).chain(&next).all(|x| x.is_finite()) {
        return Err(GeneratorError::NonFiniteGradient);
    }
    Ok(next)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// A view of the trailing columns of a row-major weight matrix. BLAS accepts
// the original leading dimension, so neither the view nor zero context inputs
// need to be materialized. Output is accumulated with beta=1.
fn linear_add(layer: &DenseLayer, offset: usize, trans: bool, input: &[f64], output: &mut [f64]) {
    let n = layer.input - offset;
    assert!(n > 0);
    assert_eq!(input.len(), if trans { layer.output } else { n });
    assert_eq!(output.len(), if trans { n } else { layer.output });
    // SAFETY: all dimensions belong to a validated DenseLayer; the pointer
    // begins at a valid column and lda retains the full row stride.
    unsafe {
        cblas_dgemv(
            ROW_MAJOR,
            if trans { TRANS } else { NO_TRANS },
            layer.output as i32,
            n as i32,
            1.0,
            layer.weights_f64.as_ptr().add(offset),
            layer.input as i32,
            input.as_ptr(),
            1,
            1.0,
            output.as_mut_ptr(),
            1,
        );
    }
}
fn linear_direction(layer: &DenseLayer, offset: usize, v: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; layer.output];
    linear_add(layer, offset, false, v, &mut out);
    out
}
fn head_backward(layer: &DenseLayer, d: &[f64], hidden: &mut [f64]) {
    // Only hidden coordinates are differentiated, not the fixed conditional inputs.
    assert!(hidden.len() <= layer.input);
    assert_eq!(d.len(), layer.output);
    unsafe {
        cblas_dgemv(
            ROW_MAJOR,
            TRANS,
            layer.output as i32,
            hidden.len() as i32,
            1.0,
            layer.weights_f64.as_ptr(),
            layer.input as i32,
            d.as_ptr(),
            1,
            1.0,
            hidden.as_mut_ptr(),
            1,
        );
    }
}
fn product(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x * y).collect()
}
fn latent_pullback(p: &GeneratorParameters, pass: &ForwardPass, u: &[f64], dim: usize) -> Vec<f64> {
    let mut out = vec![0.0; dim];
    linear_add(&p.state, GENERATOR_CONTEXT_WIDTH, true, u, &mut out);
    linear_add(
        &p.modulation_latent,
        0,
        true,
        &product(u, &pass.context_factor),
        &mut out,
    );
    out
}

// The first product accumulates (delta + directional_delta) * input^T;
// the second accumulates delta * directional_input^T without a bias term.
// `direct=false` is used only by the independent mixed-derivative test.
fn record_pair(
    primary: &mut LayerProducts,
    tangent: &mut LayerProducts,
    x: &[f64],
    dx: Option<&[f64]>,
    d: &[f64],
    dd: Option<&[f64]>,
    direct: bool,
) -> Result<(), GeneratorError> {
    match dd {
        Some(dd) => {
            if direct {
                let sum = d.iter().zip(dd).map(|(a, b)| a + b).collect::<Vec<_>>();
                primary.record(x, &sum)?;
            } else {
                primary.record(x, dd)?;
            }
            if let Some(dx) = dx {
                tangent.record(dx, d)?;
            }
        }
        None => {
            assert!(direct);
            primary.record(x, d)?;
        }
    }
    Ok(())
}

fn sizing_derivatives(
    s: &PreparedSizing,
    raw: &[f64],
    draw: Option<&[f64]>,
    scratch: &mut CausalWorkspace,
) -> Result<(f64, Vec<f64>, Vec<f64>), GeneratorError> {
    sizing_width(raw)?;
    let mut d = vec![0.0; raw.len()];
    let mut dd = if draw.is_some() {
        d.clone()
    } else {
        Vec::new()
    };
    if s.ticks == 0 {
        return Ok((0.0, d, dd));
    }
    let mut loss = sizing_softplus(if s.allin { -raw[0] } else { raw[0] });
    d[0] = if s.allin {
        -sigmoid(-raw[0])
    } else {
        sigmoid(raw[0])
    };
    if let Some(v) = draw {
        dd[0] = sigmoid(raw[0]) * sigmoid(-raw[0]) * v[0];
    }
    if let Some((observed, basis)) = &s.ordinary {
        scratch.logits.clear();
        scratch.probabilities.clear();
        scratch.directions.clear();
        for row in basis.iter() {
            scratch
                .logits
                .push(dot(&row.weights, &raw[1 + row.first..1 + row.first + 4]));
        }
        if scratch.logits.iter().any(|x| !x.is_finite()) {
            return Err(GeneratorError::NonFiniteOutput);
        }
        let maximum = scratch
            .logits
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        scratch
            .probabilities
            .extend(scratch.logits.iter().map(|x| (x - maximum).exp()));
        let sum = scratch.probabilities.iter().sum::<f64>();
        if !sum.is_finite() || sum <= 0.0 {
            return Err(GeneratorError::InvalidProbabilityMass);
        }
        let log_sum = sum.ln();
        loss -= (scratch.logits[*observed] - maximum) - log_sum;
        // Same log-softmax as SizingShape; store each exponential once for
        // both first derivatives and the covariance product.
        for (q, logit) in scratch.probabilities.iter_mut().zip(&scratch.logits) {
            *q = ((logit - maximum) - log_sum).exp();
        }
        for (i, (row, &q)) in basis.iter().zip(&scratch.probabilities).enumerate() {
            let r = q - if i == *observed { 1.0 } else { 0.0 };
            for (j, &b) in row.weights.iter().enumerate() {
                d[1 + row.first + j] += b * r;
            }
        }
        if let Some(v) = draw {
            scratch.directions.extend(
                basis
                    .iter()
                    .map(|row| dot(&row.weights, &v[1 + row.first..1 + row.first + 4])),
            );
            let mean = dot(&scratch.probabilities, &scratch.directions);
            for ((row, &q), &t) in basis
                .iter()
                .zip(&scratch.probabilities)
                .zip(&scratch.directions)
            {
                let r = q * (t - mean);
                for (j, &b) in row.weights.iter().enumerate() {
                    dd[1 + row.first + j] += b * r;
                }
            }
        }
    }
    if !loss.is_finite() || d.iter().chain(&dd).any(|x| !x.is_finite()) {
        return Err(GeneratorError::NonFiniteGradient);
    }
    Ok((loss, d, dd))
}

impl NeuralBehaviourGenerator {
    pub(crate) fn causal_forward(
        &self,
        z: &[f64],
        row: &CausalPrepared,
        workspace: &mut CausalWorkspace,
    ) -> Result<CausalEvaluation, GeneratorError> {
        self.causal_differential_prepared(z, row, None, None, true, workspace)
            .map(|(e, _)| e)
    }
    /// Fused direct and mixed backward pass, with v=-future adjoint.
    pub(crate) fn causal_pullback(
        &self,
        z: &[f64],
        row: &CausalPrepared,
        v: &[f64],
        gradient: &mut CausalGradient,
        workspace: &mut CausalWorkspace,
    ) -> Result<Vec<f64>, GeneratorError> {
        if v.len() != z.len() || v.iter().any(|x| !x.is_finite()) {
            return Err(GeneratorError::NonFiniteGradient);
        }
        let tangent = if v.iter().all(|x| *x == 0.0) {
            None
        } else {
            Some(v)
        };
        self.causal_differential_prepared(z, row, tangent, Some(gradient), true, workspace)
            .map(|(_, hv)| hv)
    }
    #[cfg(test)]
    pub(crate) fn causal_evaluate(
        &self,
        z: &[f64],
        obs: &GeneratorObservation,
        legal: LegalActionSpace,
        mut gradient: Option<&mut CausalGradient>,
    ) -> Result<CausalEvaluation, GeneratorError> {
        let row = CausalPreparation::default().prepare(self, obs, legal)?;
        let (e, _) = self.causal_differential_prepared(
            z,
            &row,
            None,
            gradient.as_deref_mut(),
            true,
            &mut CausalWorkspace::default(),
        )?;
        if let Some(g) = gradient {
            g.flush(self)?;
        }
        Ok(e)
    }
    #[cfg(test)]
    pub(crate) fn causal_mixed(
        &self,
        z: &[f64],
        obs: &GeneratorObservation,
        legal: LegalActionSpace,
        v: &[f64],
        gradient: &mut CausalGradient,
    ) -> Result<Vec<f64>, GeneratorError> {
        let row = CausalPreparation::default().prepare(self, obs, legal)?;
        let (_, hv) = self.causal_differential_prepared(
            z,
            &row,
            Some(v),
            Some(gradient),
            false,
            &mut CausalWorkspace::default(),
        )?;
        gradient.flush(self)?;
        Ok(hv)
    }
    fn causal_differential_prepared(
        &self,
        z: &[f64],
        row: &CausalPrepared,
        v: Option<&[f64]>,
        mut gradient: Option<&mut CausalGradient>,
        direct: bool,
        ws: &mut CausalWorkspace,
    ) -> Result<(CausalEvaluation, Vec<f64>), GeneratorError> {
        if v.is_some_and(|v| v.len() != z.len() || v.iter().any(|x| !x.is_finite())) {
            return Err(GeneratorError::NonFiniteGradient);
        }
        let pass = self.forward_features_f64(z, row.context.clone(), row.legal)?;
        let p = &self.parameters;
        let h = &pass.state;
        let (dzfactor, dx, dh) = if let Some(v) = v {
            let dzfactor = linear_direction(&p.modulation_latent, 0, v);
            let mut da = linear_direction(&p.state, GENERATOR_CONTEXT_WIDTH, v);
            for ((a, c), d) in da.iter_mut().zip(&pass.context_factor).zip(&dzfactor) {
                *a += c * d;
            }
            let dh = h
                .iter()
                .zip(&da)
                .map(|(h, a)| (1.0 - h * h) * a)
                .collect::<Vec<_>>();
            let mut dx = vec![0.0; GENERATOR_CONTEXT_WIDTH];
            dx.extend_from_slice(v);
            (dzfactor, dx, dh)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };
        // Move the reusable small buffers out of the workspace while sizing
        // uses the reusable large-bin buffers. Return them after this decision.
        let mut hidden = std::mem::take(&mut ws.hidden);
        hidden.resize(h.len(), 0.0);
        hidden.fill(0.0);
        let mut dhidden = std::mem::take(&mut ws.dhidden);
        dhidden.resize(h.len(), 0.0);
        dhidden.fill(0.0);
        let probabilities = pass.probabilities;
        let k = usize::from(action_id(row.kind));
        if probabilities[k] <= 0.0 {
            return Err(GeneratorError::InvalidProbabilityMass);
        }
        let action_loss = -probabilities[k].ln();
        let mut d = probabilities;
        d[k] -= 1.0;
        head_backward(&p.action, &d, &mut hidden);
        let dd = v.map(|_| {
            let t = linear_direction(&p.action, 0, &dh);
            let mean = dot(&probabilities, &t);
            probabilities
                .iter()
                .zip(t)
                .map(|(q, t)| q * (t - mean))
                .collect::<Vec<_>>()
        });
        if let Some(dd) = &dd {
            head_backward(&p.action, dd, &mut dhidden);
        }
        if let Some(g) = gradient.as_deref_mut() {
            record_pair(
                &mut g.1.action,
                &mut g.2.action,
                h,
                v.map(|_| dh.as_slice()),
                &d,
                dd.as_deref(),
                direct,
            )?;
        }
        let mut sizing_loss = 0.0;
        if let Some(s) = &row.sizing {
            let input = sizing_input(h, row.kind);
            let raw = p.sizing.forward(&input);
            let dinput = v.map(|_| {
                let mut x = dh.clone();
                x.resize(input.len(), 0.0);
                x
            });
            let draw = dinput.as_ref().map(|x| linear_direction(&p.sizing, 0, x));
            let (loss, d, dd) = sizing_derivatives(s, &raw, draw.as_deref(), ws)?;
            sizing_loss = loss;
            head_backward(&p.sizing, &d, &mut hidden);
            if v.is_some() {
                head_backward(&p.sizing, &dd, &mut dhidden);
            }
            if let Some(g) = gradient.as_deref_mut() {
                record_pair(
                    &mut g.1.sizing,
                    &mut g.2.sizing,
                    &input,
                    dinput.as_deref(),
                    &d,
                    v.map(|_| dd.as_slice()),
                    direct,
                )?;
            }
        }
        let mut timing_loss = 0.0;
        if let Some(ms) = row.timing {
            let input = timing_input(h, row.kind, row.fraction);
            let raw = p.timing.forward(&input);
            let sigma = softplus(raw[1]) + MIN_TIMING_SCALE;
            let a = sigmoid(raw[1]);
            let r = raw[0] - ms;
            timing_loss = 0.5 * (r / sigma).powi(2) + sigma.ln() + 0.5 * (2.0 * PI).ln();
            let gs = 1.0 / sigma - r * r / sigma.powi(3);
            let d = [r / sigma.powi(2), gs * a];
            head_backward(&p.timing, &d, &mut hidden);
            let dinput = v.map(|_| {
                let mut x = dh.clone();
                x.resize(input.len(), 0.0);
                x
            });
            let dd = dinput.as_ref().map(|x| {
                let dr = linear_direction(&p.timing, 0, x);
                let ds = a * dr[1];
                let dgs = -ds / sigma.powi(2) - 2.0 * r * dr[0] / sigma.powi(3)
                    + 3.0 * r * r * ds / sigma.powi(4);
                [
                    dr[0] / sigma.powi(2) - 2.0 * r * ds / sigma.powi(3),
                    dgs * a + gs * a * sigmoid(-raw[1]) * dr[1],
                ]
            });
            if let Some(dd) = &dd {
                head_backward(&p.timing, dd, &mut dhidden);
            }
            if let Some(g) = gradient.as_deref_mut() {
                record_pair(
                    &mut g.1.timing,
                    &mut g.2.timing,
                    &input,
                    dinput.as_deref(),
                    &d,
                    dd.as_ref().map(|x| x.as_slice()),
                    direct,
                )?;
            }
        }
        let u = h
            .iter()
            .zip(&hidden)
            .map(|(s, g)| (1.0 - s * s) * g)
            .collect::<Vec<_>>();
        let du = v.map(|_| {
            (0..h.len())
                .map(|i| (1.0 - h[i] * h[i]) * dhidden[i] - 2.0 * h[i] * dh[i] * hidden[i])
                .collect::<Vec<_>>()
        });
        let latent_gradient = latent_pullback(p, &pass, &u, z.len());
        let hv = match &du {
            Some(du) => latent_pullback(p, &pass, du, z.len()),
            None => vec![0.0; z.len()],
        };
        if let Some(g) = gradient {
            record_pair(
                &mut g.1.state,
                &mut g.2.state,
                &pass.input,
                v.map(|_| dx.as_slice()),
                &u,
                du.as_deref(),
                direct,
            )?;
            let dc = product(&u, &pass.latent_factor);
            let ddc = du.as_ref().map(|du| {
                let mut a = product(du, &pass.latent_factor);
                add(&mut a, &product(&u, &dzfactor));
                a
            });
            record_pair(
                &mut g.1.modulation_context,
                &mut g.2.modulation_context,
                &row.context,
                None,
                &dc,
                ddc.as_deref(),
                direct,
            )?;
            let dz = product(&u, &pass.context_factor);
            let ddz = du.as_ref().map(|du| product(du, &pass.context_factor));
            record_pair(
                &mut g.1.modulation_latent,
                &mut g.2.modulation_latent,
                z,
                v,
                &dz,
                ddz.as_deref(),
                direct,
            )?;
            g.3 += 1;
            if g.3 == PRODUCT_BLOCK {
                g.flush(self)?;
            }
        }
        ws.hidden = hidden;
        ws.dhidden = dhidden;
        let total = action_loss + sizing_loss + timing_loss;
        if !total.is_finite() || latent_gradient.iter().chain(&hv).any(|x| !x.is_finite()) {
            return Err(GeneratorError::NonFiniteGradient);
        }
        Ok((
            CausalEvaluation {
                loss: ScoringLoss {
                    total,
                    action: action_loss,
                    sizing: sizing_loss,
                    timing: timing_loss,
                },
                probabilities,
                latent_gradient,
            },
            hv,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn observation() -> GeneratorObservation {
        let context = super::super::tests::ctx();
        let (context_values, context_present) = encode_context(&context);
        GeneratorObservation {
            street: context.street,
            actor_position: context.actor_position,
            context_values,
            context_present,
            observed: super::super::tests::observed_bet(5.0),
        }
    }
    #[test]
    fn direct_transition_is_the_raw_sum_without_acceptance_condition() {
        assert_eq!(
            direct_transition(&[1.0, 2.0], &[3.0, -4.0]).unwrap(),
            vec![-2.0, 6.0]
        );
        assert_eq!(
            direct_transition(&[1.0, 2.0], &[0.0, 0.0]).unwrap(),
            vec![1.0, 2.0]
        );
        assert!(direct_transition(&[1.0], &[f64::INFINITY]).is_err());
    }
    #[test]
    fn joint_mixed_and_latent_hessian_match_directional_differences() {
        let g = super::super::tests::model();
        let ordinary = observation();
        let legal = super::super::tests::legal();
        let mut allin = ordinary.clone();
        allin.observed = super::super::tests::observed_bet(80.0);
        let mut missing = ordinary.clone();
        missing.observed.decision_time_ms = None;
        let mut check = ordinary.clone();
        check.observed = ObservedAction::from_exact(
            &super::super::tests::ctx(),
            ExactAction {
                kind: ActionKind::Check,
                is_all_in: false,
                amount_added_bb: 0.0,
                highest_bet_after_bb: 0.0,
                decision_time_ms: Some(600),
            },
        )
        .unwrap();
        for obs in [ordinary, allin, missing, check] {
            let z = [0.25, -0.5];
            let v = [0.2, 0.3];
            let eps = 1e-5;
            let mut mixed = CausalGradient::zero(&g);
            let hv = g.causal_mixed(&z, &obs, legal, &v, &mut mixed).unwrap();
            let mut a = CausalGradient::zero(&g);
            let mut b = CausalGradient::zero(&g);
            let plus = std::array::from_fn::<_, 2, _>(|i| z[i] + eps * v[i]);
            let minus = std::array::from_fn::<_, 2, _>(|i| z[i] - eps * v[i]);
            let hi = g.causal_evaluate(&plus, &obs, legal, Some(&mut a)).unwrap();
            let lo = g
                .causal_evaluate(&minus, &obs, legal, Some(&mut b))
                .unwrap();
            for (i, &h) in hv.iter().enumerate() {
                let numeric = (hi.latent_gradient[i] - lo.latent_gradient[i]) / (2.0 * eps);
                assert!((h - numeric).abs() < 2e-6 * (1.0 + numeric.abs()));
            }
            for ((m, a), b) in mixed.layers().into_iter().zip(a.layers()).zip(b.layers()) {
                for ((x, y), z) in m
                    .weights
                    .iter()
                    .chain(&m.bias)
                    .zip(a.weights.iter().chain(&a.bias))
                    .zip(b.weights.iter().chain(&b.bias))
                {
                    let numeric = (y - z) / (2.0 * eps);
                    assert!(
                        (x - numeric).abs() < 2e-6 * (1.0 + numeric.abs()),
                        "{x} vs {numeric}"
                    );
                }
            }
            let profile = g.latent_config().profile(vec![0.25, -0.5]).unwrap();
            let old = g
                .evaluate_observation_encoded(&profile, &obs, &legal)
                .unwrap();
            let new = g.causal_evaluate(&z, &obs, legal, None).unwrap();
            assert!((new.loss.total - old.total).abs() < 1e-10);
            for (x, y) in new.latent_gradient.iter().zip(old.latent_gradient) {
                assert!((x - f64::from(y)).abs() < 1e-5 * (1.0 + x.abs()));
            }
        }
    }
    #[test]
    fn fused_blocks_match_separate_direct_and_mixed_gradients() {
        let model = super::super::tests::model();
        let obs = observation();
        let legal = super::super::tests::legal();
        let mut cache = CausalPreparation::default();
        let prepared = cache.prepare(&model, &obs, legal).unwrap();
        let mut ws = CausalWorkspace::default();
        let mut fused = CausalGradient::zero(&model);
        let mut separate = CausalGradient::zero(&model);
        for i in 0..(PRODUCT_BLOCK + 3) {
            let z = [0.25 + i as f64 * 1e-4, -0.5];
            let v = if i % 3 == 0 { [0.0, 0.0] } else { [0.2, -0.3] };
            model
                .causal_evaluate(&z, &obs, legal, Some(&mut separate))
                .unwrap();
            let expected = model
                .causal_mixed(&z, &obs, legal, &v, &mut separate)
                .unwrap();
            let actual = model
                .causal_pullback(&z, &prepared, &v, &mut fused, &mut ws)
                .unwrap();
            for (a, b) in actual.iter().zip(expected) {
                assert!((a - b).abs() < 1e-11 * (1.0 + b.abs()));
            }
        }
        fused.flush(&model).unwrap();
        for (a, b) in fused.layers().into_iter().zip(separate.layers()) {
            for (a, b) in a
                .weights
                .iter()
                .chain(&a.bias)
                .zip(b.weights.iter().chain(&b.bias))
            {
                assert!((a - b).abs() < 1e-9 * (1.0 + b.abs()), "{a} vs {b}");
            }
        }
    }
}
