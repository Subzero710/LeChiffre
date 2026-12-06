use super::*;
use std::collections::{BTreeMap, BTreeSet};

use crate::adapters::pokernow::chronology::{csv_hand_times, pokerlater_hand_times};

pub(super) type Decision = (GeneratorObservation, LegalActionSpace);

pub(super) struct Hand {
    pub(super) index: u64,
    pub(super) rank: u64,
    pub(super) sequence_indexes: Vec<u32>,
    pub(super) decisions: Vec<Decision>,
}

pub(super) fn fingerprint(bytes: &[u8]) -> String {
    let mut hash = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d_u128;
    for &byte in bytes {
        hash = (hash ^ u128::from(byte)).wrapping_mul(0x0000_0000_0100_0000_0000_0000_013b);
    }
    format!("{hash:032x}")
}

/// Times come from source hand-start/end events. The Parquet contains neither.
#[derive(Debug)]
pub struct VerifiedHandChronology {
    dataset_fingerprint: String,
    manifest_fingerprint: String,
    pub(super) fingerprint: String,
    ranks: HashMap<u64, u64>,
    times: HashMap<u64, (u64, u64)>,
}

impl VerifiedHandChronology {
    pub fn read(
        path: impl AsRef<Path>,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
    ) -> Result<Self, HierarchicalTrainingError> {
        let value: Value = serde_json::from_reader(File::open(path)?)?;
        Self::verify(&value, dataset, partitions)
    }

    /// Recover exact hand boundaries from the same session files and IDs used
    /// at ingestion. Publish only after the complete chronology passes verification.
    pub fn generate(
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        sessions: &[(PathBuf, String)],
    ) -> Result<Value, HierarchicalTrainingError> {
        let bad = HierarchicalTrainingError::InvalidAdaptiveCampaign;
        if sessions.is_empty() {
            return Err(bad(
                "provide the original session files and identifiers".into()
            ));
        }
        let retained: HashSet<&str> = dataset
            .hands
            .iter()
            .map(|hand| hand.hand_id.as_str())
            .collect();
        let mut by_id = HashMap::new();
        let mut sources = BTreeMap::new();
        let mut errors = Vec::new();
        for (path, session) in sessions {
            let result = (|| -> Result<_, String> {
                if session.trim().is_empty() {
                    return Err("empty original session identifier".into());
                }
                let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
                let (format, times) = match path.extension().and_then(|ext| ext.to_str()) {
                    Some("csv") => ("pokernow-csv", csv_hand_times(session, &text, &retained)),
                    Some("json") => (
                        "pokerlater-json",
                        pokerlater_hand_times(session, &text, &retained),
                    ),
                    _ => return Err("unsupported source file extension".into()),
                };
                let times = times?;
                let source = json!({
                    "format": format, "session_id": session,
                    "source_fingerprint": fingerprint(text.as_bytes()), "retained_hands": times.len(),
                });
                Ok((format, source, times))
            })();
            match result {
                Ok((format, source, times)) => {
                    if sources.insert((format, session), source).is_some() {
                        errors.push(format!("duplicate source identity {format} {session}"));
                    }
                    for (id, proof) in times {
                        if by_id.insert(id.clone(), proof).is_some() {
                            errors.push(format!(
                                "{id}: duplicate chronology evidence across sessions"
                            ));
                        }
                    }
                }
                Err(error) => errors.push(format!("{} ({session}): {error}", path.display())),
            }
        }
        if !errors.is_empty() {
            return Err(bad(format!(
                "source chronology errors (all supplied sessions scanned):\n{}",
                errors.join("\n")
            )));
        }
        let mut hands = Vec::with_capacity(dataset.hands.len());
        for hand in &dataset.hands {
            match by_id.get(hand.hand_id.as_str()) {
                Some(proof) => hands.push(json!({
                    "hand_id": hand.hand_id.as_str(), "hand_index": hand.hand_index,
                    "start_unix_ms": proof.start_unix_ms, "end_unix_ms": proof.end_unix_ms,
                })),
                None => errors.push(format!(
                    "{}: missing original hand-start or hand-end evidence",
                    hand.hand_id
                )),
            }
        }
        if !errors.is_empty() {
            return Err(bad(format!(
                "{} retained hands have no source evidence:\n{}",
                errors.len(),
                errors.join("\n")
            )));
        }
        let value = json!({
            "format": "lechiffre.hand-chronology.v2",
            "sources": sources.into_values().collect::<Vec<_>>(),
            "dataset_fingerprint": dataset.dataset_fingerprint(),
            "manifest_fingerprint": partitions.manifest_fingerprint(),
            "hands": hands,
        });
        Self::verify(&value, dataset, partitions)?;
        Ok(value)
    }

    pub(in super::super) fn verify(
        value: &Value,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
    ) -> Result<Self, HierarchicalTrainingError> {
        let invalid = HierarchicalTrainingError::InvalidAdaptiveCampaign;
        exact_keys(
            value,
            &[
                "format",
                "sources",
                "dataset_fingerprint",
                "manifest_fingerprint",
                "hands",
            ],
        )
        .map_err(invalid)?;
        let dataset_fingerprint = dataset.dataset_fingerprint();
        partitions
            .verify_dataset(dataset)
            .map_err(|_| HierarchicalTrainingError::TrainingPartitionChanged)?;
        if value["format"].as_str() != Some("lechiffre.hand-chronology.v2")
            || value["dataset_fingerprint"].as_str() != Some(dataset_fingerprint.as_str())
            || value["manifest_fingerprint"].as_str() != Some(partitions.manifest_fingerprint())
        {
            return Err(invalid(
                "chronology format, dataset or manifest fingerprint differs".into(),
            ));
        }
        let sources = value["sources"]
            .as_array()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| invalid("missing original source provenance".into()))?;
        let mut previous = None;
        let mut source_hands = 0_usize;
        for source in sources {
            exact_keys(
                source,
                &[
                    "format",
                    "session_id",
                    "source_fingerprint",
                    "retained_hands",
                ],
            )
            .map_err(invalid)?;
            let format = source["format"]
                .as_str()
                .filter(|s| matches!(*s, "pokernow-csv" | "pokerlater-json"))
                .ok_or_else(|| invalid("unknown chronology source format".into()))?;
            let session = source["session_id"]
                .as_str()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| invalid("missing chronology source session id".into()))?;
            if previous.is_some_and(|key| key >= (format, session))
                || !source["source_fingerprint"].as_str().is_some_and(|hash| {
                    hash.len() == 32 && hash.bytes().all(|b| b.is_ascii_hexdigit())
                })
            {
                return Err(invalid(
                    "ambiguous chronology source identity or fingerprint".into(),
                ));
            }
            previous = Some((format, session));
            source_hands = source_hands
                .checked_add(dimension(&source["retained_hands"]).map_err(invalid)?)
                .ok_or(HierarchicalTrainingError::CountOverflow)?;
        }
        let rows = value["hands"]
            .as_array()
            .filter(|r| r.len() == dataset.hands.len() && r.len() == source_hands)
            .ok_or_else(|| invalid("chronology must cover every retained hand".into()))?;

        let mut times = Vec::with_capacity(rows.len());
        let mut minimum_start = [u64::MAX; 3];
        let mut maximum_end = [0; 3];
        for (row, hand) in rows.iter().zip(&dataset.hands) {
            exact_keys(
                row,
                &["hand_id", "hand_index", "start_unix_ms", "end_unix_ms"],
            )
            .map_err(invalid)?;
            let start = unsigned(&row["start_unix_ms"]).map_err(invalid)?;
            let end = unsigned(&row["end_unix_ms"]).map_err(invalid)?;
            if row["hand_id"].as_str() != Some(hand.hand_id.as_str())
                || row["hand_index"].as_u64() != Some(hand.hand_index)
                || start >= end
            {
                return Err(invalid(format!(
                    "invalid identity or time bounds for hand {}",
                    hand.hand_id
                )));
            }
            let partition = if partitions.contains_train(hand.hand_index) {
                0
            } else if partitions
                .contains_evaluation(EvaluationPartition::Validation, hand.hand_index)
            {
                1
            } else if partitions.contains_evaluation(EvaluationPartition::Test, hand.hand_index) {
                2
            } else {
                return Err(HierarchicalTrainingError::TrainingPartitionChanged);
            };
            minimum_start[partition] = minimum_start[partition].min(start);
            maximum_end[partition] = maximum_end[partition].max(end);
            times.push((start, end));
        }
        let mut errors = Vec::new();
        for (left, right, name) in [(0, 1, "Train/Validation"), (1, 2, "Validation/Test")] {
            if maximum_end[left] > minimum_start[right] {
                errors.push(format!("{name}: latest earlier-partition end {} > earliest later-partition start {}; immutable split is not causal", maximum_end[left], minimum_start[right]));
            }
        }
        // The persisted index is an identity, not a clock. Sort source times,
        // keeping stable original IDs for joins and for all public report fields.
        let slots = chronological_slots(&times);
        let ranks = slots
            .iter()
            .enumerate()
            .map(|(rank, &slot)| (dataset.hands[slot].hand_index, rank as u64))
            .collect::<HashMap<_, _>>();
        let mut subject_ids = dataset.subjects.keys().copied().collect::<Vec<_>>();
        subject_ids.sort_unstable();
        for id in subject_ids {
            let mut members = dataset.subjects[&id]
                .iter()
                .map(|m| m.hand_slot)
                .collect::<Vec<_>>();
            members.sort_unstable_by_key(|&slot| ranks[&dataset.hands[slot].hand_index]);
            let mut latest = None::<usize>;
            for slot in members {
                if let Some(previous) = latest
                    && times[slot].0 < times[previous].1
                {
                    errors.push(format!(
                        "subject {id}: overlapping hands {} (end {}) and {} (start {})",
                        dataset.hands[previous].hand_id,
                        times[previous].1,
                        dataset.hands[slot].hand_id,
                        times[slot].0
                    ));
                }
                if latest.is_none_or(|previous| times[slot].1 > times[previous].1) {
                    latest = Some(slot);
                }
            }
        }
        if !errors.is_empty() {
            return Err(invalid(format!(
                "non-causal source chronology ({} violations):\n{}",
                errors.len(),
                errors.join("\n")
            )));
        }
        Ok(Self {
            dataset_fingerprint,
            manifest_fingerprint: partitions.manifest_fingerprint().to_owned(),
            fingerprint: fingerprint(value.to_string().as_bytes()),
            ranks,
            times: dataset
                .hands
                .iter()
                .zip(times)
                .map(|(hand, time)| (hand.hand_index, time))
                .collect(),
        })
    }

    pub(super) fn start(&self, hand_index: u64) -> u64 {
        self.times[&hand_index].0
    }

    pub(super) fn end(&self, hand_index: u64) -> u64 {
        self.times[&hand_index].1
    }

    pub(super) fn rank(&self, hand_index: u64) -> u64 {
        self.ranks[&hand_index]
    }

    pub(super) fn check(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
    ) -> Result<(), HierarchicalTrainingError> {
        if self.dataset_fingerprint != dataset.dataset_fingerprint()
            || self.manifest_fingerprint != partitions.manifest_fingerprint()
        {
            return Err(HierarchicalTrainingError::TrainingPartitionChanged);
        }
        Ok(())
    }
}

fn chronological_slots(times: &[(u64, u64)]) -> Vec<usize> {
    let mut slots = (0..times.len()).collect::<Vec<_>>();
    slots.sort_unstable_by_key(|&slot| (times[slot].0, times[slot].1, slot));
    slots
}

pub(super) fn reserved_hands(
    dataset: &BehaviourParquetDataset,
    config: &AdaptiveBlueprintConfig,
) -> Result<BTreeSet<u64>, HierarchicalTrainingError> {
    let mut reserve = BTreeSet::new();
    for id in &config.held_out_subjects {
        let memberships = dataset
            .subjects
            .get(id)
            .ok_or(HierarchicalTrainingError::UnknownSubject(*id))?;
        reserve.extend(
            memberships
                .iter()
                .map(|m| dataset.hands[m.hand_slot].hand_index),
        );
    }
    Ok(reserve)
}

/// Union of identity exclusion and the explicit causal training cutoff.
pub(super) fn training_exclusions(
    dataset: &BehaviourParquetDataset,
    chronology: &VerifiedHandChronology,
    config: &AdaptiveBlueprintConfig,
    reserve: &BTreeSet<u64>,
) -> BTreeSet<u64> {
    let mut excluded = reserve.clone();
    if let Some(cutoff) = config.training_end_unix_ms {
        excluded.extend(
            dataset
                .hands
                .iter()
                .filter(|hand| chronology.end(hand.hand_index) > cutoff)
                .map(|hand| hand.hand_index),
        );
    }
    excluded
}

/// One observation per real actor decision. No context uses any other action
/// from the same held-out hand during training, even when the actor is known.
pub(super) fn decode_hands<P: ExactLegalityProvider>(
    dataset: &BehaviourParquetDataset,
    chronology: &VerifiedHandChronology,
    id: u64,
    included: impl Fn(u64) -> bool,
    provider: &mut P,
) -> Result<Vec<Hand>, HierarchicalTrainingError> {
    let mut decoded = Vec::new();
    let memberships = dataset
        .subjects
        .get(&id)
        .ok_or(HierarchicalTrainingError::UnknownSubject(id))?;
    for membership in memberships {
        let hand = &dataset.hands[membership.hand_slot];
        if !included(hand.hand_index) {
            continue;
        }
        let observed = hand.materialize(membership.subject_position);
        let mut decisions = Vec::new();
        let mut sequence_indexes = Vec::new();
        for row in subject_decisions(&observed) {
            let obs = decode_decision(&observed, row)?;
            let legal = lookup(provider, id, &observed, row)?;
            obs.validate_legality(legal)?;
            decisions.push((obs, legal));
            sequence_indexes.push(observed.sequence_indexes()[row]);
        }
        if !decisions.is_empty() {
            decoded.push(Hand {
                index: hand.hand_index,
                rank: chronology.rank(hand.hand_index),
                sequence_indexes,
                decisions,
            });
        }
    }
    decoded.sort_unstable_by_key(|hand| hand.rank);
    Ok(decoded)
}

pub(super) struct TrainSet {
    pub(super) subjects: BTreeMap<u64, Vec<Hand>>,
    pub(super) count: usize,
}

impl TrainSet {
    pub(super) fn prepare<P: ExactLegalityProvider>(
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        chronology: &VerifiedHandChronology,
        reserve: &BTreeSet<u64>,
        provider: &mut P,
    ) -> Result<Self, HierarchicalTrainingError> {
        let included = |idx| partitions.contains_train(idx) && !reserve.contains(&idx);
        let subjects: BTreeMap<_, _> = dataset
            .subjects
            .keys()
            .map(|&id| {
                Ok((
                    id,
                    decode_hands(dataset, chronology, id, included, provider)?,
                ))
            })
            .collect::<Result<_, HierarchicalTrainingError>>()?;
        let count = subjects.values().flatten().map(|h| h.decisions.len()).sum();
        let expected = dataset
            .hands
            .iter()
            .filter(|hand| included(hand.hand_index))
            .map(|hand| hand.sequence_indexes.len())
            .sum();
        if count != expected {
            return Err(HierarchicalTrainingError::PopulationCoverageMismatch {
                expected,
                observed: count,
            });
        }
        if count == 0 {
            return Err(HierarchicalTrainingError::EmptyTraining);
        }
        Ok(Self { subjects, count })
    }

    pub(super) fn population(&self) -> Vec<&Decision> {
        let mut hands = self
            .subjects
            .iter()
            .flat_map(|(&id, hands)| hands.iter().map(move |hand| (id, hand)))
            .collect::<Vec<_>>();
        hands.sort_unstable_by_key(|(id, hand)| (hand.rank, *id));
        hands
            .into_iter()
            .flat_map(|(_, hand)| &hand.decisions)
            .collect()
    }
}

pub(super) struct ProbePanel {
    pub(super) probes: Vec<JointProbe>,
    pub(super) selection: Vec<Value>,
}

pub(super) fn probe_contexts<P: ExactLegalityProvider>(
    dataset: &BehaviourParquetDataset,
    chronology: &VerifiedHandChronology,
    included: impl Fn(u64) -> bool,
    count: usize,
    provider: &mut P,
) -> Result<ProbePanel, HierarchicalTrainingError> {
    // Use the same deterministic ranks and actor order as the population fit.
    // The caller supplies exactly one partition for the panel.
    let mut hands = dataset
        .subjects
        .iter()
        .flat_map(|(&id, rows)| rows.iter().map(move |row| (id, row)))
        .filter(|(_, row)| included(dataset.hands[row.hand_slot].hand_index))
        .collect::<Vec<_>>();
    hands.sort_unstable_by_key(|(id, row)| {
        (
            chronology.rank(dataset.hands[row.hand_slot].hand_index),
            *id,
        )
    });
    let total: usize = dataset
        .hands
        .iter()
        .filter(|hand| included(hand.hand_index))
        .map(|hand| hand.sequence_indexes.len())
        .sum();
    let ranks = probe_ranks(total, count)?;
    let mut index = 0;
    let mut probes = Vec::with_capacity(count);
    let mut selection = Vec::with_capacity(count);
    for (id, row) in hands {
        let hand = dataset.hands[row.hand_slot].materialize(row.subject_position);
        for decision in subject_decisions(&hand) {
            if ranks.get(probes.len()) == Some(&index) {
                let obs = decode_decision(&hand, decision)?;
                let legal = lookup(provider, id, &hand, decision)?;
                let probe = JointProbe::new(&obs, legal)?;
                selection.push(json!({
                    "subject_id": id, "hand_index": dataset.hands[row.hand_slot].hand_index,
                    "sequence_index": hand.sequence_indexes()[decision],
                    "encoded_context": probe.context(),
                }));
                probes.push(probe);
            }
            index += 1;
        }
        if probes.len() == count {
            return Ok(ProbePanel { probes, selection });
        }
    }
    Err(HierarchicalTrainingError::PopulationCoverageMismatch {
        expected: total,
        observed: index,
    })
}

pub(super) fn probe_ranks(
    total: usize,
    count: usize,
) -> Result<Vec<usize>, HierarchicalTrainingError> {
    if count == 0 || count > total {
        return Err(HierarchicalTrainingError::InvalidAdaptiveCampaign(format!(
            "requested {count} fixed contexts from {total} eligible decisions"
        )));
    }
    Ok((0..count)
        .map(|i| (i as u128 * total as u128 / count as u128) as usize)
        .collect())
}

pub(super) struct Episode<'a> {
    pub(super) subject: u64,
    pub(super) support: &'a [Hand],
    pub(super) query: &'a [Hand],
}

pub(super) fn episodes<'a>(
    train: &'a TrainSet,
    subjects: &[u64],
    config: TrainingEpisodeConfig,
) -> Result<Vec<Episode<'a>>, HierarchicalTrainingError> {
    let needed = config
        .support_hands
        .checked_add(config.query_hands)
        .ok_or(HierarchicalTrainingError::CountOverflow)?;
    let mut episodes = Vec::new();
    for &id in subjects {
        let hands = &train.subjects[&id];
        if hands.len() < needed {
            return Err(HierarchicalTrainingError::InsufficientHistory {
                subject: id,
                required: needed,
                available: hands.len(),
            });
        }
        for first in (config.support_hands..hands.len()).step_by(config.query_hands) {
            episodes.push(Episode {
                subject: id,
                support: &hands[first - config.support_hands..first],
                query: &hands[first..first.saturating_add(config.query_hands).min(hands.len())],
            });
        }
    }
    episodes.sort_unstable_by_key(|ep| (ep.query[0].rank, ep.subject));
    Ok(episodes)
}

/// Rotate through other subjects and their episode windows without storing
/// stale profiles between optimizer steps.
pub(super) struct EpisodePartners {
    groups: Vec<Vec<usize>>,
    positions: Vec<(usize, usize)>,
}

impl EpisodePartners {
    pub(super) fn new(episodes: &[Episode<'_>]) -> Result<Self, HierarchicalTrainingError> {
        let mut by_subject = BTreeMap::<u64, Vec<usize>>::new();
        for (i, ep) in episodes.iter().enumerate() {
            by_subject.entry(ep.subject).or_default().push(i);
        }
        if by_subject.len() < 2 {
            return Err(HierarchicalTrainingError::InvalidAdaptiveCampaign(
                "inter-player geometry requires at least two subjects with eligible Train episodes"
                    .into(),
            ));
        }
        let groups = by_subject.into_values().collect::<Vec<_>>();
        let mut positions = vec![(0, 0); episodes.len()];
        for (group, indexes) in groups.iter().enumerate() {
            for (within, &episode) in indexes.iter().enumerate() {
                positions[episode] = (group, within);
            }
        }
        Ok(Self { groups, positions })
    }

    pub(super) fn partner(&self, episode: usize, epoch: usize) -> usize {
        let (group, within) = self.positions[episode];
        let alternatives = self.groups.len() - 1;
        let advance = 1 + (epoch % alternatives + within % alternatives) % alternatives;
        let other = &self.groups[(group + advance) % self.groups.len()];
        let round = epoch / alternatives;
        other[(round % other.len() + within % other.len()) % other.len()]
    }
}

#[cfg(test)]
mod chronology_tests {
    use super::*;

    #[test]
    fn ingestion_order_is_not_temporal_order() {
        // A tournament is imported after a later cash session. Tied starts
        // are deterministic for different players; overlapping membership is
        // rejected separately in VerifiedHandChronology::verify.
        assert_eq!(
            chronological_slots(&[(100, 110), (300, 310), (200, 210), (200, 205)]),
            vec![0, 3, 2, 1]
        );
    }
}
