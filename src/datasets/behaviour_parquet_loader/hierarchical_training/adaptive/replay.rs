use super::*;
use data::{ProbePanel, decode_hands, probe_contexts};

const PANEL_NAMES: [&str; 2] = ["train_reference", "heldout"];

pub(super) fn panel_name(index: usize) -> &'static str {
    PANEL_NAMES[index]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cohort {
    Known,
    HeldOut,
}

impl Cohort {
    fn name(self) -> &'static str {
        match self {
            Self::Known => "known",
            Self::HeldOut => "unseen",
        }
    }
}

/// Common frozen-model evaluation selection. Cohort labels denote V14 exposure.
#[derive(Debug, Clone)]
pub struct AdaptiveReplayConfig {
    partition: Option<EvaluationPartition>,
    cohort: Cohort,
    subjects: Vec<u64>,
    history_window: usize,
    max_prefix: usize,
    heldout_probe_contexts: usize,
}

impl AdaptiveReplayConfig {
    pub(super) fn historical(&self) -> bool {
        self.partition.is_none()
    }

    pub fn from_value(value: &Value) -> Result<Self, HierarchicalTrainingError> {
        let bad = HierarchicalTrainingError::InvalidAdaptiveCampaign;
        exact_keys(
            value,
            &[
                "partition",
                "cohort",
                "subject_ids",
                "history_window",
                "max_prefix",
                "heldout_probe_contexts",
            ],
        )
        .map_err(bad)?;
        let partition = match value["partition"].as_str() {
            Some("validation") => Some(EvaluationPartition::Validation),
            Some("test") => Some(EvaluationPartition::Test),
            Some("reserved_history") => None,
            _ => {
                return Err(bad(
                    "replay partition must be validation, test or reserved_history".into(),
                ));
            }
        };
        let cohort = match value["cohort"].as_str() {
            Some("known") => Cohort::Known,
            Some("unseen") => Cohort::HeldOut,
            _ => return Err(bad("replay cohort must be known or unseen".into())),
        };
        let subjects = value["subject_ids"]
            .as_array()
            .ok_or_else(|| bad("replay subject_ids must be an array".into()))?
            .iter()
            .map(unsigned)
            .collect::<Result<Vec<_>, _>>()
            .map_err(bad)?;
        let history_window = dimension(&value["history_window"]).map_err(bad)?;
        let max_prefix = dimension(&value["max_prefix"]).map_err(bad)?;
        let heldout_probe_contexts = dimension(&value["heldout_probe_contexts"]).map_err(bad)?;
        if partition.is_none() && (cohort != Cohort::HeldOut || subjects.len() != 1) {
            return Err(bad(
                "reserved_history requires exactly one unseen subject".into()
            ));
        }
        if subjects.is_empty() || subjects.iter().collect::<BTreeSet<_>>().len() != subjects.len() {
            return Err(bad(
                "replay requires a nonempty cohort of unique subject IDs".into(),
            ));
        }
        if max_prefix == 0 || max_prefix > history_window || history_window > MAX_REPLAY_HANDS {
            return Err(bad(
                "require 1 <= max_prefix <= history_window <= 100".into()
            ));
        }
        if heldout_probe_contexts == 0 {
            return Err(bad(
                "replay requires a positive held-out geometry panel size".into(),
            ));
        }
        Ok(Self {
            partition,
            cohort,
            subjects,
            history_window,
            max_prefix,
            heldout_probe_contexts,
        })
    }
}

fn split_reserved_history(
    mut history: Vec<Hand>,
    window: usize,
    subject: u64,
) -> Result<(Vec<Hand>, Vec<Hand>), HierarchicalTrainingError> {
    if history.len() <= window {
        return Err(HierarchicalTrainingError::InsufficientHistory {
            subject,
            required: window + 1,
            available: history.len(),
        });
    }
    let query = history.split_off(window);
    Ok((history, query))
}

pub(super) struct ReplaySubject {
    pub(super) id: u64,
    pub(super) support: Vec<Hand>,
    pub(super) query: Vec<Hand>,
}

pub(super) struct ReplaySelection {
    pub(super) subjects: Vec<ReplaySubject>,
    pub(super) panels: [ProbePanel; 2],
    pub(super) report: Value,
    pub(super) fingerprint: String,
    pub(super) max_prefix: usize,
    cohort: Cohort,
}

impl ReplaySelection {
    pub(super) fn prepare<P: ExactLegalityProvider>(
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        chronology: &VerifiedHandChronology,
        campaign: &AdaptiveBlueprintConfig,
        replay: &AdaptiveReplayConfig,
        provider: &mut P,
    ) -> Result<Self, HierarchicalTrainingError> {
        let bad = HierarchicalTrainingError::InvalidAdaptiveCampaign;
        chronology.check(dataset, partitions)?;
        let reserve = data::reserved_hands(dataset, campaign)?;
        let excluded = data::training_exclusions(dataset, chronology, campaign, &reserve);
        if replay.historical() && campaign.held_out_subjects != replay.subjects {
            return Err(bad(
                "reserved_history must match the single fully reserved subject".into(),
            ));
        }
        let is_unseen = replay.cohort == Cohort::HeldOut;
        for &id in &replay.subjects {
            if campaign.held_out_subjects.contains(&id) != is_unseen {
                return Err(bad(format!(
                    "subject {id} is incompatible with the requested V14 cohort {}",
                    replay.cohort.name(),
                )));
            }
        }
        let train_panel = probe_contexts(
            dataset,
            chronology,
            |idx| partitions.contains_train(idx) && !excluded.contains(&idx),
            campaign.probe_count,
            provider,
        )?;
        let mut subjects = Vec::with_capacity(replay.subjects.len());
        let mut subject_selections = Vec::with_capacity(replay.subjects.len());
        let hand_keys = |hands: &[Hand]| {
            hands
                .iter()
                .map(|hand| {
                    json!({
                        "hand_index": hand.index,
                    "chronological_rank": hand.rank,
                        "sequence_indexes": hand.sequence_indexes,
                    })
                })
                .collect::<Vec<_>>()
        };
        for &id in &replay.subjects {
            let mut history = decode_hands(
                dataset,
                chronology,
                id,
                |idx| {
                    partitions.contains_train(idx)
                        && if is_unseen {
                            reserve.contains(&idx)
                        } else {
                            !excluded.contains(&idx)
                        }
                },
                provider,
            )?;
            let (support, query) = if let Some(partition) = replay.partition {
                let from = history.len().checked_sub(replay.history_window).ok_or(
                    HierarchicalTrainingError::InsufficientHistory {
                        subject: id,
                        required: replay.history_window,
                        available: history.len(),
                    },
                )?;
                let support = history.split_off(from);
                let query = decode_hands(
                    dataset,
                    chronology,
                    id,
                    |idx| partitions.contains_evaluation(partition, idx),
                    provider,
                )?;
                if query.is_empty() {
                    return Err(HierarchicalTrainingError::EmptyEvaluationSubject(
                        id, partition,
                    ));
                }
                (support, query)
            } else {
                split_reserved_history(history, replay.history_window, id)?
            };
            let last_support = support.last().ok_or_else(|| bad("empty support".into()))?;
            if chronology.end(last_support.index) > chronology.start(query[0].index) {
                return Err(bad("support overlaps query in wall-clock time".into()));
            }
            if let Some(cutoff) = campaign.training_end_unix_ms
                && cutoff > chronology.start(query[0].index)
            {
                return Err(bad("causal training cutoff follows the first query".into()));
            }
            subject_selections.push(json!({
                "subject_id": id, "support": hand_keys(&support), "query": hand_keys(&query),
            }));
            subjects.push(ReplaySubject { id, support, query });
        }
        let query_hands: BTreeSet<_> = subjects
            .iter()
            .flat_map(|subject| subject.query.iter().map(|hand| hand.index))
            .collect();
        let heldout_panel = probe_contexts(
            dataset,
            chronology,
            |idx| match replay.partition {
                Some(partition) => partitions.contains_evaluation(partition, idx),
                None => query_hands.contains(&idx),
            },
            replay.heldout_probe_contexts,
            provider,
        )?;
        let partition_name = match replay.partition {
            Some(EvaluationPartition::Validation) => "validation",
            Some(EvaluationPartition::Test) => "test",
            None => "reserved_history",
        };
        let report = json!({
            "partition": partition_name,
            "temporal_protocol": if replay.historical() {
                if campaign.training_end_unix_ms.is_some() { "prospective_at_query_start" } else { "retrospective_identity_holdout" }
            } else { "global_chronological_partition" },
            "training_end_unix_ms": campaign.training_end_unix_ms,
            "v14_cohort": replay.cohort.name(),
            "dataset_fingerprint": dataset.dataset_fingerprint(),
            "manifest_fingerprint": partitions.manifest_fingerprint(),
            "chronology_fingerprint": chronology.fingerprint,
            "legality_fingerprint": dataset.legality_fingerprint()?,
            "history_window": replay.history_window,
            "max_prefix": replay.max_prefix,
            "held_out_subject_ids": campaign.held_out_subjects,
            "subjects": subject_selections,
            "panels": {
                "train_reference": train_panel.selection,
                "heldout": heldout_panel.selection,
            },
        });
        let fingerprint = data::fingerprint(report.to_string().as_bytes());
        Ok(Self {
            subjects,
            panels: [train_panel, heldout_panel],
            report,
            fingerprint,
            max_prefix: replay.max_prefix,
            cohort: replay.cohort,
        })
    }

    pub(super) fn validation_only(
        replay: &AdaptiveReplayConfig,
    ) -> Result<(), HierarchicalTrainingError> {
        if replay.partition != Some(EvaluationPartition::Validation) {
            return Err(HierarchicalTrainingError::InvalidAdaptiveCampaign(
                "radius calibration requires Validation; Test is reserved for final replay".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn model_exposure(&self, trainer: &HierarchicalTrainer) -> &'static str {
        if !trainer.is_adaptive_blueprint() {
            "included_in_v13_population_train"
        } else if self.cohort == Cohort::HeldOut {
            "excluded_from_v14_training"
        } else {
            "included_in_v14_population_train"
        }
    }
}

impl HierarchicalTrainer {
    pub(super) fn check_replay_model(
        &self,
        dataset: &BehaviourParquetDataset,
        partitions: &DatasetPartitions,
        chronology: &VerifiedHandChronology,
        config: &AdaptiveBlueprintConfig,
    ) -> Result<(), HierarchicalTrainingError> {
        self.check_evaluation_dataset(dataset, partitions)?;
        if self.is_locked_analyzer() {
            return Err(HierarchicalTrainingError::InvalidPhaseOrHistory);
        }
        match &self.adaptive_campaign {
            Some(campaign)
                if campaign.config == *config && campaign.chronology == chronology.fingerprint =>
            {
                Ok(())
            }
            None if self.completed_epochs() == (100, 0, 0) => Ok(()),
            _ => Err(HierarchicalTrainingError::InvalidAdaptiveCampaign(
                "campaign or chronology mismatch, or checkpoint is not the V13 B100 reference"
                    .into(),
            )),
        }
    }
}

#[cfg(test)]
mod reserved_history_tests {
    use super::*;

    #[test]
    fn reserved_history_uses_first_support_and_disjoint_later_query() {
        let make = || {
            (0..5)
                .map(|rank| Hand {
                    index: 10 - rank,
                    rank,
                    sequence_indexes: vec![],
                    decisions: vec![],
                })
                .collect::<Vec<_>>()
        };
        let (support, query) = split_reserved_history(make(), 2, 7).unwrap();
        assert_eq!(
            support.iter().map(|h| h.index).collect::<Vec<_>>(),
            vec![10, 9]
        );
        assert_eq!(
            query.iter().map(|h| h.index).collect::<Vec<_>>(),
            vec![8, 7, 6]
        );
        assert!(split_reserved_history(make(), 5, 7).is_err());
    }

    #[test]
    fn reserved_history_cannot_be_known_or_calibration() {
        let mut value = json!({"partition":"reserved_history", "cohort":"unseen", "subject_ids":[7], "history_window":100, "max_prefix":100, "heldout_probe_contexts":32});
        let replay = AdaptiveReplayConfig::from_value(&value).unwrap();
        assert!(replay.historical());
        assert!(ReplaySelection::validation_only(&replay).is_err());
        value["cohort"] = json!("known");
        assert!(AdaptiveReplayConfig::from_value(&value).is_err());
        value["cohort"] = json!("unseen");
        value["subject_ids"] = json!([7, 9]);
        assert!(AdaptiveReplayConfig::from_value(&value).is_err());
    }
}
