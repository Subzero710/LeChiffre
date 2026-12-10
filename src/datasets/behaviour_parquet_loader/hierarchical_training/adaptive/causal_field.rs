//! Full chronological trajectories, a single predictive objective, and one
//! immutable generator snapshot per complete Train pass.
mod diagnostic;
use super::*;
use crate::behavioural::{
    BehaviourLatentConfig, CausalEvaluation, CausalGradient, CausalPreparation, CausalPrepared,
    CausalWorkspace, direct_transition,
};
use crate::datasets::behaviour_parquet_loader::CausalTrainingSource;
use data::decode_hands;
use metrics::line;

const FORMAT: &str = "lechiffre.causal-field.context-modulation.v1";
const DEPTHS: [usize; 8] = [0, 1, 2, 5, 10, 25, 50, 100];
const KNOWN: [u64; 6] = [3, 6, 8, 11, 13, 14];

fn invalid(message: impl Into<String>) -> HierarchicalTrainingError {
    HierarchicalTrainingError::InvalidAdaptiveCampaign(message.into())
}

struct Config {
    epochs: usize,
    held_out: u64,
    seed: u64,
    generator_lr: f64,
    z0_lr: f64,
}
impl Config {
    fn parse(value: &Value) -> Result<Self, HierarchicalTrainingError> {
        exact_keys(
            value,
            &[
                "epochs",
                "held_out_subject_id",
                "seed",
                "generator_lr",
                "z0_lr",
            ],
        )
        .map_err(invalid)?;
        let c = Self {
            epochs: dimension(&value["epochs"]).map_err(invalid)?,
            held_out: unsigned(&value["held_out_subject_id"]).map_err(invalid)?,
            seed: unsigned(&value["seed"]).map_err(invalid)?,
            generator_lr: number(&value["generator_lr"]).map_err(invalid)?,
            z0_lr: number(&value["z0_lr"]).map_err(invalid)?,
        };
        if c.epochs == 0
            || c.seed == 0
            || ![4, 5, 7].contains(&c.held_out)
            || c.generator_lr <= 0.0
            || c.z0_lr <= 0.0
        {
            return Err(invalid(
                "require positive epochs, seed and rates, with held-out subject 4, 5 or 7",
            ));
        }
        Ok(c)
    }
}

fn binding(
    dataset: &BehaviourParquetDataset,
    partitions: &DatasetPartitions,
    chronology: &VerifiedHandChronology,
) -> Result<Value, HierarchicalTrainingError> {
    chronology.check(dataset, partitions)?;
    let actual = json!({"dataset":dataset.dataset_fingerprint(),"manifest":partitions.manifest_fingerprint(),"chronology":chronology.fingerprint,"legality":dataset.legality_fingerprint()?});
    let expected = json!({"dataset":"472d5f02e2c2fbf557df9dfd828f225e","manifest":"f24c017a4ea4826a0f7981bd56f59a3a","chronology":"e2f435fb2d20a0bc34cd15edc488399b","legality":"df271a7ce5d17383059dc56f4c9868cb"});
    if actual != expected {
        return Err(invalid(
            "reference pilot dataset/manifest/chronology/legality fingerprint mismatch",
        ));
    }
    Ok(actual)
}

fn reference_selection(
    id: u64,
    support: &[Hand],
    query: &[Hand],
) -> Result<Value, HierarchicalTrainingError> {
    let expected = match id {
        3 => "00196c2fa456090e05f45169d1c6e066",
        6 => "8c1ab51af193f6cfee2816ddaa28dcbf",
        8 => "16dbaa8e41a20a08b18211a95d2f4ed5",
        11 => "bf1879834836230f45e1884243d11280",
        13 => "b1a3613d45529ec35127901f705a2804",
        14 => "58c14c92e1a33719e0cf758d73d8287f",
        7 => "bf48ad7ede1325244622405e80f773f9",
        4 => "1751a6ad6236fe72f7da294398baaea1",
        5 => "b893901068a95c98867a6daa792fa21e",
        _ => return Err(invalid(format!("unexpected reference subject {id}"))),
    };
    let keys = |hands: &[Hand]| {
        hands.iter().map(|h|json!({"hand_index":h.index,"chronological_rank":h.rank,"sequence_indexes":h.sequence_indexes})).collect::<Vec<_>>()
    };
    let selection = json!({"subject_id":id,"support":keys(support),"query":keys(query)});
    let fingerprint = data::fingerprint(selection.to_string().as_bytes());
    if fingerprint != expected {
        return Err(invalid(format!(
            "subject {id}: reference selection mismatch: {fingerprint}"
        )));
    }
    Ok(json!({"fingerprint":fingerprint,"selection":selection}))
}

fn reserve(
    dataset: &BehaviourParquetDataset,
    id: u64,
) -> Result<BTreeSet<u64>, HierarchicalTrainingError> {
    let memberships = dataset
        .subjects
        .get(&id)
        .ok_or(HierarchicalTrainingError::UnknownSubject(id))?;
    Ok(memberships
        .iter()
        .map(|m| dataset.hands[m.hand_slot].hand_index)
        .collect())
}

fn chronological(
    chronology: &VerifiedHandChronology,
    hands: &[Hand],
    id: u64,
) -> Result<(), HierarchicalTrainingError> {
    if hands.windows(2).any(|p| {
        p[0].rank >= p[1].rank || chronology.end(p[0].index) > chronology.start(p[1].index)
    }) {
        return Err(invalid(format!(
            "subject {id}: overlapping or unordered hands cannot form a completed-hand trajectory"
        )));
    }
    Ok(())
}

#[derive(Default, Clone, Copy)]
struct Measure {
    count: usize,
    nll: [f64; 3],
    confusion: [[u64; ACTION_COUNT]; ACTION_COUNT],
    corrected: u64,
    regressed: u64,
}
impl Measure {
    fn record(&mut self, e: &CausalEvaluation, row: &Decision, baseline: Option<usize>) {
        let target = usize::from(action_id(row.0.observed.kind));
        let predicted = predicted_action(&e.probabilities);
        self.count += 1;
        self.confusion[target][predicted] += 1;
        self.nll[0] += e.loss.action;
        self.nll[1] += e.loss.sizing;
        self.nll[2] += e.loss.timing;
        if let Some(b) = baseline {
            self.corrected += u64::from(b != target && predicted == target);
            self.regressed += u64::from(b == target && predicted != target);
        }
    }
    fn add(&mut self, other: Self) {
        self.count += other.count;
        self.corrected += other.corrected;
        self.regressed += other.regressed;
        for (a, b) in self.nll.iter_mut().zip(other.nll) {
            *a += b;
        }
        for (a, b) in self.confusion.iter_mut().zip(other.confusion) {
            for (x, y) in a.iter_mut().zip(b) {
                *x += y;
            }
        }
    }
    fn value(self) -> Result<Value, HierarchicalTrainingError> {
        let joint = self.nll.iter().sum::<f64>();
        if self.count == 0 || !joint.is_finite() || self.nll.iter().any(|v| !v.is_finite()) {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
        let correct = self
            .confusion
            .iter()
            .enumerate()
            .map(|(i, r)| r[i])
            .sum::<u64>();
        let actual =
            std::array::from_fn::<_, ACTION_COUNT, _>(|i| self.confusion[i].iter().sum::<u64>());
        let by_action = std::array::from_fn::<_, ACTION_COUNT, _>(|i| self.confusion[i][i]);
        let recall = std::array::from_fn::<_, ACTION_COUNT, _>(|i| {
            if actual[i] == 0 {
                None
            } else {
                Some(by_action[i] as f64 / actual[i] as f64)
            }
        });
        Ok(
            json!({"decisions":self.count,"correct":correct,"accuracy":correct as f64/self.count as f64,
            "action_order":["fold","check","call","bet","raise"],"actual_by_action":actual,"correct_by_action":by_action,"recall_by_action":recall,
            "nll_action_sum":self.nll[0],"nll_sizing_sum":self.nll[1],"nll_timing_sum":self.nll[2],"nll_joint_sum":joint,
            "confusion_target_by_prediction":self.confusion,"corrected_vs_z0":self.corrected,"new_errors_vs_z0":self.regressed}),
        )
    }
}

fn vector_add(a: &mut [f64], b: &[f64], factor: f64) -> Result<(), HierarchicalTrainingError> {
    if a.len() != b.len() {
        return Err(HierarchicalTrainingError::NonFiniteUpdate);
    }
    for (x, y) in a.iter_mut().zip(b) {
        *x += factor * y;
        if !x.is_finite() {
            return Err(HierarchicalTrainingError::NonFiniteUpdate);
        }
    }
    Ok(())
}

struct Frame {
    z: Vec<f64>,
    g: Vec<f64>,
}

fn prepare_hands(
    model: &NeuralBehaviourGenerator,
    hands: &[Hand],
    cache: &mut CausalPreparation,
) -> Result<Vec<Vec<CausalPrepared>>, HierarchicalTrainingError> {
    hands
        .iter()
        .map(|hand| {
            hand.decisions
                .iter()
                .map(|(obs, legal)| Ok(cache.prepare(model, obs, *legal)?))
                .collect()
        })
        .collect()
}

/// The same complete-hand transition in Train and replay.
fn hand_forward_prepared(
    model: &NeuralBehaviourGenerator,
    z: &[f64],
    rows: &[Decision],
    prepared: &[CausalPrepared],
    score: &mut Measure,
    ws: &mut CausalWorkspace,
) -> Result<Frame, HierarchicalTrainingError> {
    if rows.is_empty() || rows.len() != prepared.len() {
        return Err(invalid("empty or inconsistent prepared subject hand"));
    }
    let mut g = vec![0.0; z.len()];
    for (row, input) in rows.iter().zip(prepared) {
        let e = model.causal_forward(z, input, ws)?;
        score.record(&e, row, None);
        vector_add(&mut g, &e.latent_gradient, 1.0)?;
    }
    Ok(Frame { z: z.to_vec(), g })
}
#[cfg(test)]
fn hand_forward(
    model: &NeuralBehaviourGenerator,
    z: &[f64],
    rows: &[Decision],
    score: &mut Measure,
) -> Result<Frame, HierarchicalTrainingError> {
    let mut cache = CausalPreparation::default();
    let prepared = rows
        .iter()
        .map(|(obs, legal)| cache.prepare(model, obs, *legal))
        .collect::<Result<Vec<_>, _>>()?;
    hand_forward_prepared(
        model,
        z,
        rows,
        &prepared,
        score,
        &mut CausalWorkspace::default(),
    )
}

struct TrajectoryOutput<'a> {
    gradient: &'a mut CausalGradient,
    z0_gradient: &'a mut [f64],
    score: &'a mut Measure,
}

/// The reverse adjoint uses strictly future losses. The direct parameter
/// gradient and the mixed term share the forward/head computations.
fn trajectory_prepared(
    model: &NeuralBehaviourGenerator,
    z0: &[f64],
    hands: &[Hand],
    prepared: &[Vec<CausalPrepared>],
    output: TrajectoryOutput<'_>,
    progress: Option<(usize, u64)>,
) -> Result<(), HierarchicalTrainingError> {
    let TrajectoryOutput {
        gradient,
        z0_gradient,
        score,
    } = output;
    if hands.len() != prepared.len() {
        return Err(invalid("inconsistent prepared trajectory"));
    }
    let mut ws = CausalWorkspace::default();
    let mut z = z0.to_vec();
    let mut trace = Vec::with_capacity(hands.len());
    for (i, (hand, inputs)) in hands.iter().zip(prepared).enumerate() {
        let frame = hand_forward_prepared(model, &z, &hand.decisions, inputs, score, &mut ws)?;
        z = direct_transition(&z, &frame.g)?;
        trace.push(frame);
        if let Some((epoch, id)) = progress
            && ((i + 1) % 1024 == 0 || i + 1 == hands.len())
        {
            eprintln!(
                "causal epoch={epoch} subject={id} forward={}/{}",
                i + 1,
                hands.len()
            );
        }
    }
    let mut adjoint = vec![0.0; z0.len()];
    let mut next = adjoint.clone();
    let mut negative = adjoint.clone();
    for (i, (inputs, frame)) in prepared.iter().zip(&trace).rev().enumerate() {
        next.copy_from_slice(&adjoint);
        vector_add(&mut next, &frame.g, 1.0)?;
        for (x, a) in negative.iter_mut().zip(&adjoint) {
            *x = -a;
        }
        for input in inputs {
            let hv = model.causal_pullback(&frame.z, input, &negative, gradient, &mut ws)?;
            vector_add(&mut next, &hv, 1.0)?;
        }
        std::mem::swap(&mut adjoint, &mut next);
        if let Some((epoch, id)) = progress
            && ((i + 1) % 1024 == 0 || i + 1 == hands.len())
        {
            eprintln!(
                "causal epoch={epoch} subject={id} backward={}/{}",
                i + 1,
                hands.len()
            );
        }
    }
    gradient.flush(model)?;
    vector_add(z0_gradient, &adjoint, 1.0)
}
#[cfg(test)]
fn trajectory(
    model: &NeuralBehaviourGenerator,
    z0: &[f64],
    hands: &[Hand],
    gradient: &mut CausalGradient,
    z0_gradient: &mut [f64],
    score: &mut Measure,
) -> Result<(), HierarchicalTrainingError> {
    let prepared = prepare_hands(model, hands, &mut CausalPreparation::default())?;
    trajectory_prepared(
        model,
        z0,
        hands,
        &prepared,
        TrajectoryOutput {
            gradient,
            z0_gradient,
            score,
        },
        None,
    )
}

struct PreparedSubject<'a> {
    id: u64,
    hands: &'a [Hand],
    inputs: Vec<Vec<CausalPrepared>>,
}
struct SubjectResult {
    gradient: CausalGradient,
    z0_gradient: Vec<f64>,
    score: Measure,
}
fn epoch_gradient(
    model: &NeuralBehaviourGenerator,
    z0: &[f64],
    subjects: &[PreparedSubject<'_>],
    workers: usize,
    epoch: usize,
) -> Result<SubjectResult, HierarchicalTrainingError> {
    if workers == 0 || subjects.is_empty() {
        return Err(HierarchicalTrainingError::EmptyTraining);
    }
    // Each subject is a separate task, even with one worker. All workers see
    // the same immutable snapshot. The reduction order is always subject id.
    let cursor = std::sync::atomic::AtomicUsize::new(0);
    let results = std::thread::scope(
        |scope| -> Result<Vec<SubjectResult>, HierarchicalTrainingError> {
            let cursor = &cursor;
            let mut handles = Vec::new();
            for worker in 0..workers.min(subjects.len()) {
                handles.push(std::thread::Builder::new().name(format!("causal-{worker}")).spawn_scoped(scope,move ||->Result<Vec<(usize,SubjectResult)>,String>{
                let mut out=Vec::new();
                loop {
                    let i=cursor.fetch_add(1,std::sync::atomic::Ordering::Relaxed);
                    let Some(subject)=subjects.get(i) else{break;};
                    let mut r=SubjectResult{gradient:CausalGradient::zero(model),z0_gradient:vec![0.0;z0.len()],score:Measure::default()};
                    eprintln!("causal epoch={epoch} subject={} hands={} start",subject.id,subject.hands.len());
                    trajectory_prepared(model,z0,subject.hands,&subject.inputs,TrajectoryOutput{gradient:&mut r.gradient,z0_gradient:&mut r.z0_gradient,score:&mut r.score},Some((epoch,subject.id))).map_err(|e|format!("epoch {epoch}, subject {}: {e}",subject.id))?;
                    eprintln!("causal epoch={epoch} subject={} hands={} decisions={} complete",subject.id,subject.hands.len(),r.score.count);
                    out.push((i,r));
                }
                Ok(out)
            })?);
            }
            let mut result = Vec::new();
            // Join every worker, including when another returns an error.
            let mut error = None;
            for handle in handles {
                match handle.join() {
                    Ok(Ok(mut rows)) => result.append(&mut rows),
                    Ok(Err(e)) => {
                        if error.is_none() {
                            error = Some(invalid(e));
                        }
                    }
                    Err(_) => {
                        if error.is_none() {
                            error = Some(invalid("causal worker panicked"));
                        }
                    }
                }
            }
            if let Some(e) = error {
                return Err(e);
            }
            result.sort_unstable_by_key(|(i, _)| *i);
            if result.len() != subjects.len()
                || result.iter().enumerate().any(|(i, (j, _))| i != *j)
            {
                return Err(invalid("parallel subject coverage mismatch"));
            }
            Ok(result.into_iter().map(|(_, r)| r).collect())
        },
    )?;
    let mut total = SubjectResult {
        gradient: CausalGradient::zero(model),
        z0_gradient: vec![0.0; z0.len()],
        score: Measure::default(),
    };
    for r in results {
        total.gradient.add_gradient(model, r.gradient)?;
        vector_add(&mut total.z0_gradient, &r.z0_gradient, 1.0)?;
        total.score.add(r.score);
    }
    Ok(total)
}

// Adam applies to trainable Z0, never to the individual specialization state.
struct CentreAdam {
    m: Vec<f64>,
    v: Vec<f64>,
}
impl CentreAdam {
    fn update(
        &mut self,
        z: &mut [f64],
        g: &[f64],
        lr: f64,
        epoch: usize,
    ) -> Result<(), HierarchicalTrainingError> {
        let c1 = 1.0 - 0.9f64.powf(epoch as f64);
        let c2 = 1.0 - 0.999f64.powf(epoch as f64);
        for (((x, m), v), &d) in z.iter_mut().zip(&mut self.m).zip(&mut self.v).zip(g) {
            *m = 0.9 * *m + 0.1 * d;
            *v = 0.999 * *v + 0.001 * d * d;
            *x -= lr * (*m / c1) / ((*v / c2).sqrt() + 1e-8);
            if !x.is_finite() || !m.is_finite() || !v.is_finite() {
                return Err(HierarchicalTrainingError::NonFiniteUpdate);
            }
        }
        Ok(())
    }
}

impl BehaviourParquetDataset {
    pub fn train_causal_field<P: ExactLegalityProvider, W: Write>(
        &self,
        partitions: &DatasetPartitions,
        chronology: &VerifiedHandChronology,
        source: CausalTrainingSource<'_>,
        provider: &mut P,
        writer: &mut W,
        mut publish: impl FnMut(usize, &Value, &Value) -> Result<(), HierarchicalTrainingError>,
    ) -> Result<Value, HierarchicalTrainingError> {
        let (config, resume) = match source {
            CausalTrainingSource::Fresh(config) => (config, None),
            CausalTrainingSource::Resume(snapshot) => {
                (&snapshot["state"]["config"], Some(snapshot))
            }
        };
        let cfg = Config::parse(config)?;
        let data_binding = binding(self, partitions, chronology)?;
        let excluded = reserve(self, cfg.held_out)?;
        let train = TrainSet::prepare(self, partitions, chronology, &excluded, provider)?;
        for (&id, hands) in &train.subjects {
            chronological(chronology, hands, id)?;
        }
        if train
            .subjects
            .get(&cfg.held_out)
            .is_some_and(|h| !h.is_empty())
        {
            return Err(invalid("held-out subject present in Train"));
        }
        let latent = BehaviourLatentConfig::new(32).map_err(|e| invalid(e.to_string()))?;
        let (mut model, mut adam, mut z0, mut centre_adam, completed) = if let Some(resume) = resume
        {
            exact_keys(resume, &["id", "state"]).map_err(invalid)?;
            let r = &resume["state"];
            exact_keys(
                r,
                &[
                    "format",
                    "config",
                    "epoch",
                    "model",
                    "adam",
                    "centre_m",
                    "centre_v",
                    "epoch_report",
                ],
            )
            .map_err(invalid)?;
            if r["format"] != "lechiffre.causal-field.training.v1"
                || r["config"] != *config
                || resume["id"] != data::fingerprint(r.to_string().as_bytes())
            {
                return Err(invalid("invalid causal training snapshot identity/config"));
            }
            let epoch = dimension(&r["epoch"]).map_err(invalid)?;
            if epoch == 0 || epoch >= cfg.epochs {
                return Err(invalid("resume requires a completed, nonfinal epoch"));
            }
            let checkpoint = &r["model"];
            let state = &checkpoint["state"];
            exact_keys(checkpoint, &["id", "state"]).map_err(invalid)?;
            exact_keys(state, &["format", "config", "binding", "generator", "z0"])
                .map_err(invalid)?;
            let mut expected = config.clone();
            expected["epochs"] = json!(epoch);
            if state["format"] != FORMAT
                || state["config"] != expected
                || state["binding"] != data_binding
                || checkpoint["id"] != data::fingerprint(state.to_string().as_bytes())
            {
                return Err(invalid("resume model identity/data/config mismatch"));
            }
            let report = &r["epoch_report"];
            if report["record"] != "epoch"
                || report["epoch"] != json!(epoch)
                || report["optimizer_steps"] != json!(epoch)
                || report["checkpoint_id"] != checkpoint["id"]
                || report["z0_after_update"] != state["z0"]
            {
                return Err(invalid("resume epoch report mismatch"));
            }
            let model =
                NeuralBehaviourGenerator::from_checkpoint(&state["generator"]).map_err(invalid)?;
            let z0 = float_array(&state["z0"]).map_err(invalid)?;
            let m = float_array(&r["centre_m"]).map_err(invalid)?;
            let v = float_array(&r["centre_v"]).map_err(invalid)?;
            let adam = Adam::from_checkpoint(&r["adam"], &model).map_err(invalid)?;
            if model.latent_config().dimension() != 32
                || model.parameters().state.output_width() != 64
                || z0.len() != 32
                || m.len() != 32
                || v.len() != 32
                || v.iter().any(|x| *x < 0.0)
                || adam.steps() != epoch as u64
                || r["adam"]["learning_rate"] != json!(cfg.generator_lr)
            {
                return Err(invalid("invalid resume optimizer or model dimensions"));
            }
            (model, adam, z0, CentreAdam { m, v }, epoch)
        } else {
            let model = NeuralBehaviourGenerator::initialize(latent, 64, cfg.seed)?;
            let adam = Adam::new(&model, cfg.generator_lr)?;
            (
                model,
                adam,
                vec![0.0; 32],
                CentreAdam {
                    m: vec![0.0; 32],
                    v: vec![0.0; 32],
                },
                0,
            )
        };
        eprintln!(
            "causal preparing exact Train observations: {} decisions",
            train.count
        );
        let mut cache = CausalPreparation::default();
        let mut subjects = Vec::new();
        for (&id, hands) in &train.subjects {
            if !hands.is_empty() {
                subjects.push(PreparedSubject {
                    id,
                    hands,
                    inputs: prepare_hands(&model, hands, &mut cache)?,
                });
            }
        }
        drop(cache); // prepared observations retain shared Arc bases
        if subjects.is_empty() {
            return Err(HierarchicalTrainingError::EmptyTraining);
        }
        let workers = std::thread::available_parallelism()?
            .get()
            .min(subjects.len());
        eprintln!(
            "causal prepared: workers={workers} subjects={} completed_epochs={completed}",
            subjects.len()
        );
        line(
            writer,
            &json!({"record":"header","format":FORMAT,"config":config,"binding":data_binding,"train_decisions":train.count,
            "trajectory_lengths":train.subjects.iter().map(|(id,h)|json!({"subject":id,"hands":h.len(),"decisions":h.iter().map(|x|x.decisions.len()).sum::<usize>()})).collect::<Vec<_>>(),
            "objective":"sum_causal_joint_nll","transition":"z_minus_raw_hand_gradient","latent_dimension":32,"latent_precision":"f64","hidden":64,"optimizer_steps_per_epoch":1,"test_selected":false,"completed_epochs_at_start":completed,"workers":workers}),
        )?;
        writer.flush()?;
        let mut final_model = Value::Null;
        for epoch in completed + 1..=cfg.epochs {
            eprintln!("causal epoch={epoch}/{} start", cfg.epochs);
            let SubjectResult {
                gradient,
                z0_gradient,
                score,
            } = epoch_gradient(&model, &z0, &subjects, workers, epoch)?;
            if score.count != train.count {
                return Err(HierarchicalTrainingError::PopulationCoverageMismatch {
                    expected: train.count,
                    observed: score.count,
                });
            }
            let measure = score.value()?;
            gradient.apply(&mut adam, &mut model)?;
            centre_adam.update(&mut z0, &z0_gradient, cfg.z0_lr, epoch)?;
            let mut epoch_config = config.clone();
            epoch_config["epochs"] = json!(epoch);
            let state = json!({"format":FORMAT,"config":epoch_config,"binding":data_binding,"generator":model.checkpoint_value(),"z0":z0});
            let id = data::fingerprint(state.to_string().as_bytes());
            final_model = json!({"id":id,"state":state});
            let epoch_report = json!({"record":"epoch","epoch":epoch,"scores_before_update":measure,"z0_after_update":z0,"z0_gradient":z0_gradient,"optimizer_steps":adam.steps(),"checkpoint_id":final_model["id"]});
            let training_state = json!({"format":"lechiffre.causal-field.training.v1","config":config,"epoch":epoch,"model":final_model,"adam":adam.checkpoint_value(),"centre_m":centre_adam.m,"centre_v":centre_adam.v,"epoch_report":epoch_report});
            let training = json!({"id":data::fingerprint(training_state.to_string().as_bytes()),"state":training_state});
            publish(epoch, &final_model, &training)?;
            line(writer, &epoch_report)?;
            writer.flush()?;
            eprintln!(
                "causal epoch={epoch}/{} complete accuracy={} nll_joint_sum={}",
                cfg.epochs, measure["accuracy"], measure["nll_joint_sum"]
            );
        }
        line(
            writer,
            &json!({"record":"summary","complete":true,"checkpoint_id":final_model["id"],"epochs":cfg.epochs}),
        )?;
        Ok(final_model)
    }

    pub fn replay_causal_field<P: ExactLegalityProvider, W: Write>(
        &self,
        partitions: &DatasetPartitions,
        chronology: &VerifiedHandChronology,
        checkpoint: &Value,
        provider: &mut P,
        writer: &mut W,
    ) -> Result<(), HierarchicalTrainingError> {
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
            &json!({"record":"header","format":FORMAT,"checkpoint_id":checkpoint["id"],"binding":state["binding"],"held_out_subject_id":cfg.held_out,"depths":DEPTHS,"test_selected":false,"unseen_protocol":"retrospective_identity_holdout"}),
        )?;
        let mut aggregate = std::collections::BTreeMap::<(&str, usize), Measure>::new();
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
                        && (if known {
                            !excluded.contains(&idx)
                        } else {
                            excluded.contains(&idx)
                        })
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
                        |idx| partitions.contains_evaluation(EvaluationPartition::Validation, idx),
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
                &json!({"record":"selection","subject":id,"cohort":if known{"known"}else{"unseen"},"reference":selection}),
            )?;
            let query_rows = query.iter().flat_map(|h| &h.decisions).collect::<Vec<_>>();
            let mut cache = CausalPreparation::default();
            let support_inputs = prepare_hands(&model, &support, &mut cache)?;
            let query_inputs = query_rows
                .iter()
                .map(|row| cache.prepare(&model, &row.0, row.1))
                .collect::<Result<Vec<_>, _>>()?;
            let mut ws = CausalWorkspace::default();
            let mut baseline = Vec::with_capacity(query_rows.len());
            for input in &query_inputs {
                baseline.push(predicted_action(
                    &model.causal_forward(&z0, input, &mut ws)?.probabilities,
                ));
            }
            let mut z = z0.clone();
            let mut prefix = 0;
            for depth in DEPTHS {
                for (hand, inputs) in support[prefix..depth]
                    .iter()
                    .zip(&support_inputs[prefix..depth])
                {
                    let mut score = Measure::default();
                    let frame = hand_forward_prepared(
                        &model,
                        &z,
                        &hand.decisions,
                        inputs,
                        &mut score,
                        &mut ws,
                    )?;
                    let next = direct_transition(&z, &frame.g)?;
                    line(
                        writer,
                        &json!({"record":"transition","subject":id,"hand_index":hand.index,"z_before":z,"gradient_sum":frame.g,"z_after":next,"observed_hand":score.value()?}),
                    )?;
                    z = next;
                }
                prefix = depth;
                let mut score = Measure::default();
                for ((row, &b), input) in query_rows.iter().zip(&baseline).zip(&query_inputs) {
                    score.record(&model.causal_forward(&z, input, &mut ws)?, row, Some(b));
                }
                let cohort = if known { "known" } else { "unseen" };
                aggregate.entry((cohort, depth)).or_default().add(score);
                line(
                    writer,
                    &json!({"record":"subject","subject":id,"cohort":cohort,"depth":depth,"latent":z,"query":score.value()?}),
                )?;
            }
        }
        for ((cohort, depth), score) in aggregate {
            line(
                writer,
                &json!({"record":"cohort","cohort":cohort,"depth":depth,"query":score.value()?}),
            )?;
        }
        line(writer, &json!({"record":"summary","complete":true}))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::tests::decision;
    use super::*;
    use crate::behavioural::DenseLayer;

    fn test_hands() -> Vec<Hand> {
        [1u32, 2, 3]
            .into_iter()
            .enumerate()
            .map(|(i, ms)| Hand {
                index: i as u64,
                rank: i as u64,
                sequence_indexes: vec![0, 1],
                decisions: vec![decision(ms), decision(ms + 1)],
            })
            .collect()
    }

    fn loss(model: &NeuralBehaviourGenerator, z0: &[f64], hands: &[Hand]) -> f64 {
        let mut z = z0.to_vec();
        let mut score = Measure::default();
        for hand in hands {
            let frame = hand_forward(model, &z, &hand.decisions, &mut score).unwrap();
            z = direct_transition(&z, &frame.g).unwrap();
        }
        score.nll.iter().sum()
    }

    #[test]
    fn full_trajectory_derivative_matches_recomputed_trajectory() {
        let latent = BehaviourLatentConfig::new(4).unwrap();
        let g = NeuralBehaviourGenerator::initialize(latent, 8, 42).unwrap();
        // Small deterministic test weights isolate the derivative without
        // relying on saturation of an initial random trajectory.
        let small = |layer: &DenseLayer| {
            DenseLayer::new(
                layer.input_width(),
                layer.output_width(),
                layer.weights().iter().map(|w| w * 0.1).collect(),
                layer.biases().to_vec(),
            )
            .unwrap()
        };
        let mut p = g.parameters().clone();
        p.state = small(&p.state);
        p.modulation_context = small(&p.modulation_context);
        p.modulation_latent = small(&p.modulation_latent);
        p.action = small(&p.action);
        p.sizing = small(&p.sizing);
        p.timing = small(&p.timing);
        let g = NeuralBehaviourGenerator::new(latent, p).unwrap();
        let z0 = [0.1, -0.2, 0.3, -0.4];
        let hands = test_hands();
        let mut gradient = CausalGradient::zero(&g);
        let mut dz = vec![0.0; 4];
        let mut score = Measure::default();
        trajectory(&g, &z0, &hands, &mut gradient, &mut dz, &mut score).unwrap();
        assert_eq!(score.count, 6);
        assert_eq!(score.nll.iter().sum::<f64>(), loss(&g, &z0, &hands));
        for (i, &analytic) in dz.iter().enumerate() {
            let mut plus = z0;
            let mut minus = z0;
            plus[i] += 1e-5;
            minus[i] -= 1e-5;
            let numeric = (loss(&g, &plus, &hands) - loss(&g, &minus, &hands)) / 2e-5;
            assert!((analytic - numeric).abs() < 2e-6 * (1.0 + numeric.abs()));
        }
        let move_bias = |delta: f32| {
            let mut p = g.parameters().clone();
            let mut bias = p.action.biases().to_vec();
            bias[1] += delta;
            p.action = DenseLayer::new(
                p.action.input_width(),
                p.action.output_width(),
                p.action.weights().to_vec(),
                bias,
            )
            .unwrap();
            NeuralBehaviourGenerator::new(latent, p).unwrap()
        };
        let a = move_bias(0.001);
        let b = move_bias(-0.001);
        let width = f64::from(a.parameters().action.biases()[1])
            - f64::from(b.parameters().action.biases()[1]);
        let numeric = (loss(&a, &z0, &hands) - loss(&b, &z0, &hands)) / width;
        assert!((gradient.action_bias(1) - numeric).abs() < 1e-5 * (1.0 + numeric.abs()));
    }

    #[test]
    fn hand_gradient_is_summed_before_the_single_transition() {
        let g = NeuralBehaviourGenerator::initialize(BehaviourLatentConfig::new(4).unwrap(), 8, 42)
            .unwrap();
        let rows = [decision(1), decision(2)];
        let z = [0.1, 0.2, 0.3, 0.4];
        let f = hand_forward(&g, &z, &rows, &mut Measure::default()).unwrap();
        let a = g.causal_evaluate(&z, &rows[0].0, rows[0].1, None).unwrap();
        let b = g.causal_evaluate(&z, &rows[1].0, rows[1].1, None).unwrap();
        assert_eq!(
            f.g,
            a.latent_gradient
                .iter()
                .zip(b.latent_gradient)
                .map(|(x, y)| x + y)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            direct_transition(&z, &f.g).unwrap(),
            z.iter().zip(f.g).map(|(x, y)| x - y).collect::<Vec<_>>()
        );
    }
    #[test]
    fn worker_count_does_not_change_epoch_reduction() {
        let model =
            NeuralBehaviourGenerator::initialize(BehaviourLatentConfig::new(4).unwrap(), 8, 42)
                .unwrap();
        let z0 = [0.1, -0.2, 0.3, -0.4];
        let a = test_hands();
        let mut b = test_hands();
        let last = b.len() - 1;
        let first = b[0].decisions.clone();
        let last_rows = b[last].decisions.clone();
        b[0].decisions = last_rows;
        b[last].decisions = first;
        let mut cache = CausalPreparation::default();
        let subjects = [
            PreparedSubject {
                id: 3,
                hands: &a,
                inputs: prepare_hands(&model, &a, &mut cache).unwrap(),
            },
            PreparedSubject {
                id: 4,
                hands: &b,
                inputs: prepare_hands(&model, &b, &mut cache).unwrap(),
            },
        ];
        // Distinct decision sequences, in fixed task/reduction order.
        let serial = epoch_gradient(&model, &z0, &subjects, 1, 1).unwrap();
        let parallel = epoch_gradient(&model, &z0, &subjects, 2, 1).unwrap();
        assert_eq!(
            serial.score.value().unwrap(),
            parallel.score.value().unwrap()
        );
        assert_eq!(serial.z0_gradient, parallel.z0_gradient);
        let mut m1 = model.clone();
        let mut m2 = model.clone();
        let mut a1 = Adam::new(&m1, 0.0005).unwrap();
        let mut a2 = a1.clone();
        serial.gradient.apply(&mut a1, &mut m1).unwrap();
        parallel.gradient.apply(&mut a2, &mut m2).unwrap();
        assert_eq!(m1.parameters(), m2.parameters());
        assert_eq!(a1.checkpoint_value(), a2.checkpoint_value());
    }

    #[test]
    fn saved_optimizer_states_continue_the_same_update_sequence() {
        let mut model =
            NeuralBehaviourGenerator::initialize(BehaviourLatentConfig::new(4).unwrap(), 8, 42)
                .unwrap();
        let mut adam = Adam::new(&model, 0.0005).unwrap();
        let mut centre = CentreAdam {
            m: vec![0.0; 4],
            v: vec![0.0; 4],
        };
        let mut z0 = vec![0.1, -0.2, 0.3, -0.4];
        let hands = test_hands();
        let run = |model: &mut NeuralBehaviourGenerator,
                   adam: &mut Adam,
                   centre: &mut CentreAdam,
                   z0: &mut Vec<f64>,
                   epoch: usize| {
            let mut g = CausalGradient::zero(model);
            let mut dz = vec![0.0; 4];
            trajectory(model, z0, &hands, &mut g, &mut dz, &mut Measure::default()).unwrap();
            g.apply(adam, model).unwrap();
            centre.update(z0, &dz, 0.001, epoch).unwrap();
        };
        run(&mut model, &mut adam, &mut centre, &mut z0, 1);
        let saved = json!({"model":model.checkpoint_value(),"adam":adam.checkpoint_value(),"z0":z0,"m":centre.m,"v":centre.v});
        let restored: Value = serde_json::from_str(&saved.to_string()).unwrap();
        let mut model2 = NeuralBehaviourGenerator::from_checkpoint(&restored["model"]).unwrap();
        let mut adam2 = Adam::from_checkpoint(&restored["adam"], &model2).unwrap();
        let mut z02 = float_array(&restored["z0"]).unwrap();
        let mut centre2 = CentreAdam {
            m: float_array(&restored["m"]).unwrap(),
            v: float_array(&restored["v"]).unwrap(),
        };
        run(&mut model, &mut adam, &mut centre, &mut z0, 2);
        run(&mut model2, &mut adam2, &mut centre2, &mut z02, 2);
        assert_eq!(model.parameters(), model2.parameters());
        assert_eq!(adam.checkpoint_value(), adam2.checkpoint_value());
        assert_eq!(z0, z02);
        assert_eq!(centre.m, centre2.m);
        assert_eq!(centre.v, centre2.v);
    }
}
