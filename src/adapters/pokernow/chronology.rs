use std::collections::HashSet;

use super::*;

#[derive(Clone, Copy)]
pub(crate) struct SourceHandTimes {
    pub(crate) start_unix_ms: u64,
    pub(crate) end_unix_ms: u64,
}

fn csv_time(value: &str, hand: &str) -> Result<u64, String> {
    let timestamp = chrono::DateTime::parse_from_rfc3339(value)
        .map_err(|_| format!("{hand}: invalid RFC 3339 timestamp in PokerNow at field"))?;
    let nanos = timestamp.timestamp_subsec_nanos();
    if nanos >= 1_000_000_000 || !nanos.is_multiple_of(1_000_000) {
        return Err(format!(
            "{hand}: PokerNow at field is not exactly representable in Unix milliseconds"
        ));
    }
    u64::try_from(timestamp.timestamp_millis())
        .map_err(|_| format!("{hand}: timestamp precedes the Unix epoch"))
}

fn marker_number<'a>(entry: &'a str, prefix: &str) -> Result<&'a str, String> {
    entry
        .strip_prefix(prefix)
        .and_then(|rest| rest.split_whitespace().next())
        .filter(|number| number.parse::<u64>().is_ok())
        .ok_or_else(|| format!("invalid hand number in a PokerNow {prefix} marker"))
}

pub(crate) fn csv_hand_times(
    session: &str,
    text: &str,
    retained: &HashSet<&str>,
) -> Result<HashMap<String, SourceHandTimes>, String> {
    const START: &str = "-- starting hand #";
    const END: &str = "-- ending hand #";
    let mut rows = parse_csv(text).map_err(|err| err.to_string())?;
    rows.sort_unstable_by_key(|row| row.order);
    let mut active = None::<(String, String, &CsvRow)>;
    let mut last_retained_end = None::<String>;
    let mut times = HashMap::new();
    let mut errors = Vec::new();
    for row in &rows {
        if row.entry.starts_with(START) {
            if let Some((id, _, _)) = active.take() {
                errors.push(format!("{id}: missing ending marker before next hand"));
            }
            last_retained_end = None;
            // Use exactly the ingestion identity convention, without parsing the dealer.
            // An unidentifiable source marker cannot contribute evidence; the global
            // coverage check rejects any retained ID not recovered from its source.
            let Ok(source_hand_id) = parse_start_identity(&row.entry) else {
                continue;
            };
            let id = format!("PokerNow:{session}:{source_hand_id}");
            if retained.contains(id.as_str()) {
                match marker_number(&row.entry, START) {
                    Ok(number) => active = Some((id, number.to_owned(), row)),
                    Err(error) => errors.push(format!("{id}: {error}")),
                }
            }
        } else if row.entry.starts_with(END) {
            if let Some((id, expected, first)) = active.take() {
                let evidence = (|| {
                    let number = marker_number(&row.entry, END)?;
                    if number != expected || row.order <= first.order {
                        return Err(format!("{id}: ending marker does not match its start"));
                    }
                    let start_unix_ms = csv_time(&first.at, &id)?;
                    let end_unix_ms = csv_time(&row.at, &id)?;
                    if end_unix_ms <= start_unix_ms {
                        return Err(format!("{id}: end time must follow start time"));
                    }
                    Ok(SourceHandTimes {
                        start_unix_ms,
                        end_unix_ms,
                    })
                })();
                match evidence {
                    Ok(proof) => {
                        last_retained_end = Some(expected);
                        if times.insert(id.clone(), proof).is_some() {
                            errors.push(format!("{id}: duplicate chronology evidence"));
                        }
                    }
                    Err(error) => errors.push(error),
                }
            } else if let Some(expected) = &last_retained_end
                && marker_number(&row.entry, END).is_ok_and(|number| number == expected.as_str())
            {
                errors.push(format!(
                    "PokerNow:{session}: duplicate ending marker for hand number {expected}"
                ));
            }
        }
    }
    if let Some((id, _, _)) = active {
        errors.push(format!("{id}: missing ending marker"));
    }
    if !errors.is_empty() {
        return Err(errors.join("\n"));
    }
    Ok(times)
}

fn pokerlater_time(value: &Value) -> Option<u64> {
    let milliseconds = value.as_u64()?;
    chrono::DateTime::<chrono::Utc>::from_timestamp_millis(i64::try_from(milliseconds).ok()?)?;
    Some(milliseconds)
}

fn pokerlater_bounds(hand: &Value, id: &str) -> Result<SourceHandTimes, String> {
    if hand["final"]["phase"].as_str() != Some("complete") {
        return Err(format!("{id}: PokerLater source hand is incomplete"));
    }
    let start_unix_ms = pokerlater_time(&hand["startedAt"])
        .ok_or_else(|| format!("{id}: missing or invalid PokerLater startedAt"))?;
    let entries = hand["final"]["entries"]
        .as_array()
        .ok_or_else(|| format!("{id}: missing PokerLater final.entries"))?;
    let mut completions = entries
        .iter()
        .filter(|e| e["kind"].as_str() == Some("handComplete"));
    let end_unix_ms = completions
        .next()
        .and_then(|entry| pokerlater_time(&entry["at"]))
        .ok_or_else(|| format!("{id}: missing or invalid PokerLater handComplete.at"))?;
    if completions.next().is_some() || end_unix_ms <= start_unix_ms {
        return Err(format!("{id}: invalid or ambiguous PokerLater completion"));
    }
    for entry in entries {
        let at = pokerlater_time(&entry["at"])
            .ok_or_else(|| format!("{id}: invalid PokerLater event timestamp: {}", entry["seq"]))?;
        // Revealing cards after the game ends is legal in the observed source
        // format and is not a decision consumed by the behavioural adapter.
        if at < start_unix_ms
            || (at > end_unix_ms && entry["kind"].as_str() != Some("showdownReveal"))
        {
            return Err(format!(
                "{id}: PokerLater event {} ({}) at {at} outside [{start_unix_ms}, {end_unix_ms}]",
                entry["seq"], entry["kind"]
            ));
        }
    }
    Ok(SourceHandTimes {
        start_unix_ms,
        end_unix_ms,
    })
}

pub(crate) fn pokerlater_hand_times(
    session: &str,
    text: &str,
    retained: &HashSet<&str>,
) -> Result<HashMap<String, SourceHandTimes>, String> {
    let root = parse_pokerlater_log(text).map_err(|err| err.to_string())?;
    let hands = pokerlater_hands(&root).map_err(|err| err.to_string())?;
    let mut times = HashMap::new();
    let mut errors = Vec::new();
    for hand in hands {
        let id = format!("PokerLater:{session}:{}", pokerlater_source_hand_id(hand));
        if !retained.contains(id.as_str()) {
            continue;
        }
        match pokerlater_bounds(hand, &id) {
            Ok(proof) => {
                if times.insert(id.clone(), proof).is_some() {
                    errors.push(format!("{id}: duplicate PokerLater chronology evidence"));
                }
            }
            Err(error) => errors.push(error),
        }
    }
    if !errors.is_empty() {
        return Err(errors.join("\n"));
    }
    Ok(times)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn pokernow_uses_at_in_reverse_csv_and_rejects_missing_or_mismatched_end() {
        let retained = HashSet::from(["PokerNow:s:example"]);
        let input = concat!(
            "entry,at,order\n",
            "-- ending hand #7 --,2026-01-01T01:00:01.125+01:00,160\n",
            "\"-- starting hand #7 (id: example) (dealer: \"\"Alice\"\") --\",2026-01-01T00:00:00.100Z,100\n",
        );
        let times = csv_hand_times("s", input, &retained).unwrap()["PokerNow:s:example"];
        assert_eq!(times.start_unix_ms, 1_767_225_600_100);
        assert_eq!(times.end_unix_ms - times.start_unix_ms, 1025);
        let missing = input
            .lines()
            .filter(|line| !line.starts_with("-- ending"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(csv_hand_times("s", &missing, &retained).is_err());
        assert!(
            csv_hand_times(
                "s",
                &input.replace("ending hand #7", "ending hand #8"),
                &retained
            )
            .is_err()
        );
        assert!(csv_hand_times("s", &input.replace("00.100Z", "00.1001Z"), &retained).is_err());
    }

    #[test]
    fn pokerlater_requires_explicit_completion_and_rejects_ambiguous_boundaries() {
        let retained = HashSet::from(["PokerLater:s:42"]);
        let make_log = |entries| {
            json!({
                "format": "pokerlater-session-log", "version": 1,
                "hands": [{
                    "handNo": 42, "startedAt": 1_767_225_600_000_u64,
                    "final": {"phase": "complete", "entries": entries}
                }]
            })
            .to_string()
        };
        let action = json!({"kind": "potAward", "at": 1_767_225_600_590_u64});
        let completion = json!({"kind": "handComplete", "at": 1_767_225_600_600_u64});
        let valid = make_log(vec![action.clone(), completion.clone()]);
        let times = pokerlater_hand_times("s", &valid, &retained).unwrap()["PokerLater:s:42"];
        assert_eq!(times.start_unix_ms, 1_767_225_600_000);
        assert_eq!(times.end_unix_ms - times.start_unix_ms, 600);
        assert!(pokerlater_hand_times("s", &make_log(vec![action]), &retained).is_err());
        let duplicate = make_log(vec![completion.clone(), completion]);
        assert!(pokerlater_hand_times("s", &duplicate, &retained).is_err());
    }
    #[test]
    fn excluded_bad_dealer_and_reused_display_number_do_not_break_identity() {
        let retained = HashSet::from(["PokerNow:s:accepted", "PokerNow:s:second"]);
        let input = concat!(
            "entry,at,order\n",
            "-- starting hand #1 (id: excluded) --,invalid,10\n",
            "-- ending hand #1 --,invalid,20\n",
            "-- starting hand #1 (id: accepted) --,2026-01-01T00:00:00Z,30\n",
            "-- ending hand #1 --,2026-01-01T00:00:01Z,40\n",
            "-- starting hand #1 (id: second) --,2026-01-01T00:00:02Z,50\n",
            "-- ending hand #1 --,2026-01-01T00:00:03Z,60\n",
        );
        let result = csv_hand_times("s", input, &retained).unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(
            result["PokerNow:s:accepted"].start_unix_ms,
            1_767_225_600_000
        );
        assert_eq!(result["PokerNow:s:second"].end_unix_ms, 1_767_225_603_000);
        assert!(
            csv_hand_times(
                "s",
                &format!("{input}-- ending hand #1 --,2026-01-01T00:00:04Z,70\n"),
                &retained
            )
            .is_err()
        );
        assert!(
            csv_hand_times("s", &input.replace("id: second", "id: accepted"), &retained).is_err()
        );
    }

    #[test]
    fn late_reveal_is_not_a_late_decision() {
        let retained = HashSet::from(["PokerLater:s:42"]);
        let start = 1_767_225_600_000_u64;
        let end = start + 62_208;
        let log = |kind: &str, at: Value| {
            json!({
                "format": "pokerlater-session-log", "version": 1,
                "hands": [{"handNo": 42, "startedAt": start,
                    "final": {"phase": "complete", "entries": [
                        {"kind": "handComplete", "at": end}, {"kind": kind, "at": at}
                    ]}}]
            })
            .to_string()
        };
        let times =
            pokerlater_hand_times("s", &log("showdownReveal", json!(end + 3016)), &retained)
                .unwrap();
        assert_eq!(times["PokerLater:s:42"].end_unix_ms, end);
        for (kind, at) in [
            ("fold", json!(end + 1)),
            ("potAward", json!(end + 1)),
            ("unknown", json!(end + 1)),
            ("showdownReveal", json!(start - 1)),
            ("showdownReveal", Value::Null),
        ] {
            assert!(pokerlater_hand_times("s", &log(kind, at), &retained).is_err());
        }
    }
}
