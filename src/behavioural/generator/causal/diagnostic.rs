//! Read-only measurements of the existing causal differential.
use super::*;

pub(crate) struct CausalDecisionDiagnostic {
    pub(crate) evaluation: CausalEvaluation,
    pub(crate) head_gradients: [Vec<f64>; 3],
    pub(crate) preactivation: Vec<f64>,
    pub(crate) activation_derivative: Vec<f64>,
    pub(crate) timing: Option<Value>,
}

fn activation_snapshot(
    parameters: &GeneratorParameters,
    pass: &ForwardPass,
) -> (Vec<f64>, Vec<f64>) {
    let mut preactivation = parameters.state.forward(&pass.input);
    for ((a, &c), &z) in preactivation
        .iter_mut()
        .zip(&pass.context_factor)
        .zip(&pass.latent_factor)
    {
        *a += c * z;
    }
    let derivative = pass.state.iter().map(|h| 1.0 - h * h).collect();
    (preactivation, derivative)
}

impl NeuralBehaviourGenerator {
    pub(crate) fn causal_activation_snapshot(
        &self,
        z: &[f64],
        row: &CausalPrepared,
    ) -> Result<(Vec<f64>, Vec<f64>), GeneratorError> {
        let pass = self.forward_features_f64(z, row.context.clone(), row.legal)?;
        Ok(activation_snapshot(&self.parameters, &pass))
    }

    /// The three conditional losses are differentiated separately at the same Z.
    /// Their sum is compared to the unmodified production differential.
    pub(crate) fn causal_decision_diagnostic(
        &self,
        z: &[f64],
        row: &CausalPrepared,
        ws: &mut CausalWorkspace,
    ) -> Result<CausalDecisionDiagnostic, GeneratorError> {
        let evaluation = self.causal_forward(z, row, ws)?;
        let pass = self.forward_features_f64(z, row.context.clone(), row.legal)?;
        let p = &self.parameters;
        let h = &pass.state;
        let (preactivation, activation_derivative) = activation_snapshot(p, &pass);
        let pullback = |layer: &DenseLayer, delta: &[f64]| {
            let mut hidden = vec![0.0; h.len()];
            head_backward(layer, delta, &mut hidden);
            for (g, &d) in hidden.iter_mut().zip(&activation_derivative) {
                *g *= d;
            }
            latent_pullback(p, &pass, &hidden, z.len())
        };

        let mut action_delta = pass.probabilities;
        action_delta[usize::from(action_id(row.kind))] -= 1.0;
        let action = pullback(&p.action, &action_delta);

        let sizing = if let Some(s) = &row.sizing {
            let raw = p.sizing.forward(&sizing_input(h, row.kind));
            let (_, d, _) = sizing_derivatives(s, &raw, None, ws)?;
            pullback(&p.sizing, &d)
        } else {
            vec![0.0; z.len()]
        };

        let (timing_gradient, timing) = if let Some(target) = row.timing {
            let raw = p.timing.forward(&timing_input(h, row.kind, row.fraction));
            let sigma = softplus(raw[1]) + MIN_TIMING_SCALE;
            let a = sigmoid(raw[1]);
            let r = raw[0] - target;
            let gs = 1.0 / sigma - r * r / sigma.powi(3);
            let d = [r / sigma.powi(2), gs * a];
            let gradient = pullback(&p.timing, &d);
            if raw
                .iter()
                .chain(&d)
                .chain([&sigma, &gs])
                .any(|x| !x.is_finite())
            {
                return Err(GeneratorError::NonFiniteGradient);
            }
            (
                gradient,
                Some(json!({
                    "log_time_target": target,
                    "mu": raw[0],
                    "raw_scale": raw[1],
                    "sigma": sigma,
                    "d_nll_d_mu": d[0],
                    "d_nll_d_sigma": gs,
                    "d_nll_d_raw_scale": d[1],
                })),
            )
        } else {
            (vec![0.0; z.len()], None)
        };
        let head_gradients = [action, sizing, timing_gradient];
        if head_gradients
            .iter()
            .flatten()
            .chain(&preactivation)
            .chain(&activation_derivative)
            .any(|x| !x.is_finite())
        {
            return Err(GeneratorError::NonFiniteGradient);
        }
        Ok(CausalDecisionDiagnostic {
            evaluation,
            head_gradients,
            preactivation,
            activation_derivative,
            timing,
        })
    }

    /// The same analytic H_Z L v used by training, without a parameter gradient.
    pub(crate) fn causal_hessian_vector(
        &self,
        z: &[f64],
        row: &CausalPrepared,
        v: &[f64],
        ws: &mut CausalWorkspace,
    ) -> Result<Vec<f64>, GeneratorError> {
        if v.len() != z.len() || v.iter().any(|x| !x.is_finite()) {
            return Err(GeneratorError::NonFiniteGradient);
        }
        let tangent = if v.iter().all(|x| *x == 0.0) {
            None
        } else {
            Some(v)
        };
        self.causal_differential_prepared(z, row, tangent, None, true, ws)
            .map(|(_, hv)| hv)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::tests::{ctx, legal, model, observed_bet};
    use super::*;

    #[test]
    fn head_sum_and_read_only_hessian_match_production_differential() {
        let model = model();
        let context = ctx();
        let (context_values, context_present) = encode_context(&context);
        let obs = GeneratorObservation {
            street: context.street,
            actor_position: context.actor_position,
            context_values,
            context_present,
            observed: observed_bet(5.0),
        };
        let row = CausalPreparation::default()
            .prepare(&model, &obs, legal())
            .unwrap();
        let z = [0.25, -0.5];
        let v = [0.2, 0.3];
        let mut ws = CausalWorkspace::default();
        let d = model.causal_decision_diagnostic(&z, &row, &mut ws).unwrap();
        for (i, &g) in d.evaluation.latent_gradient.iter().enumerate() {
            let sum = d.head_gradients.iter().map(|head| head[i]).sum::<f64>();
            let scale = d
                .head_gradients
                .iter()
                .map(|head| head[i].abs())
                .sum::<f64>();
            assert!((sum - g).abs() <= 1e-12 * (1.0 + scale));
        }
        for (&a, &d) in d.preactivation.iter().zip(&d.activation_derivative) {
            let h = a.tanh();
            assert_eq!(d, 1.0 - h * h);
        }
        let mut gradient = CausalGradient::zero(&model);
        let expected = model
            .causal_pullback(&z, &row, &v, &mut gradient, &mut ws)
            .unwrap();
        let actual = model.causal_hessian_vector(&z, &row, &v, &mut ws).unwrap();
        assert_eq!(actual, expected);
    }
}
