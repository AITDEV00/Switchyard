// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use switchyard_protocol::Request;

use crate::algorithms::fall_through::caller_scope;
use crate::algorithms::util::tool_signals::{FailingSet, ToolSignals, failing_set_delta};

pub const MAX_LEDGER_ENTRIES: usize = 4096;
pub const LEDGER_TTL: Duration = Duration::from_secs(30 * 60);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutcomeClass {
    Progress,
    NoProgress,
    Regression,
    Unattributable,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OutcomeReason {
    VerifiedGreenAfterEdit,
    VerificationFailed,
    Loop,
    HardFailure,
    UnverifiedEdit,
    Activity,
    NoSignal,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OutcomeObservation {
    pub class: OutcomeClass,
    pub reason: OutcomeReason,
    pub failing_set: FailingSet,
}

#[derive(Clone, Debug, Default)]
struct SessionLedger {
    last_seen: Option<Instant>,
    tier: Option<String>,
    rounds_in_tier: u32,
    progress_streak: u32,
    recovery_streak: u32,
    regression_streak: u32,
    last_outcome: Option<OutcomeClass>,
    continuity_known: bool,
    switches: u32,
    last_rank: Option<u32>,
    last_direction: Option<i8>,
    reversals: u32,
    pinned: bool,
    failing_set: FailingSet,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LedgerSnapshot {
    pub tier: Option<String>,
    pub rounds_in_tier: u32,
    pub progress_streak: u32,
    pub recovery_streak: u32,
    pub regression_streak: u32,
    pub continuity_known: bool,
    pub last_outcome: Option<OutcomeClass>,
    pub agent_switches: u32,
    pub session_switches: u32,
    pub reversals: u32,
    pub pinned: bool,
    pub failing_set: FailingSet,
}

impl LedgerSnapshot {
    pub fn recovery_ready_with(&self, min_recovery_streak: u32) -> bool {
        self.recovery_streak >= min_recovery_streak
            && self.regression_streak == 0
            && self.continuity_known
    }
}

#[derive(Debug)]
pub struct SessionLedgerStore {
    entries: Mutex<BTreeMap<String, SessionLedger>>,
    session_switches: Mutex<BTreeMap<String, u32>>,
    max_entries: usize,
    ttl: Duration,
}

impl Default for SessionLedgerStore {
    fn default() -> Self {
        Self::new(MAX_LEDGER_ENTRIES, LEDGER_TTL)
    }
}

impl SessionLedgerStore {
    pub fn new(max_entries: usize, ttl: Duration) -> Self {
        Self {
            entries: Mutex::new(BTreeMap::new()),
            session_switches: Mutex::new(BTreeMap::new()),
            max_entries: max_entries.max(1),
            ttl,
        }
    }

    pub fn record(
        &self,
        request: &Request,
        tier: &str,
        rank: u32,
        observation: OutcomeObservation,
    ) -> LedgerSnapshot {
        let Some(key) = scoped_key(request) else {
            return LedgerSnapshot {
                tier: Some(tier.to_string()),
                continuity_known: false,
                ..LedgerSnapshot::default()
            };
        };
        let session_key = session_scoped_key(request);
        let now = Instant::now();
        let mut entries = self.entries.lock();
        entries.retain(|_, ledger| {
            ledger
                .last_seen
                .is_some_and(|last_seen| now.saturating_duration_since(last_seen) <= self.ttl)
        });
        if !entries.contains_key(&key)
            && entries.len() >= self.max_entries
            && let Some(oldest_key) = entries
                .iter()
                .min_by_key(|(_, ledger)| ledger.last_seen)
                .map(|(key, _)| key.clone())
        {
            entries.remove(&oldest_key);
        }
        let ledger = entries.entry(key).or_default();
        let continuity_known = ledger.last_seen.is_some();
        if ledger.tier.as_deref() != Some(tier) {
            let previous_rank = ledger.last_rank;
            let previous_tier = ledger.tier.replace(tier.to_string());
            if previous_tier.is_some() {
                ledger.switches = ledger.switches.saturating_add(1);
                ledger.rounds_in_tier = 0;
                ledger.progress_streak = 0;
                ledger.recovery_streak = 0;
                ledger.regression_streak = 0;
                ledger.last_outcome = None;
                ledger.failing_set = FailingSet::Unknown;
                let direction =
                    previous_rank.map(|previous_rank| if rank > previous_rank { 1 } else { -1 });
                if let (Some(previous_direction), Some(direction)) =
                    (ledger.last_direction, direction)
                    && previous_direction != direction
                {
                    ledger.reversals = ledger.reversals.saturating_add(1);
                    if ledger.reversals >= 2 {
                        ledger.pinned = true;
                    }
                }
                ledger.last_direction = direction;
                if let Some(session_key) = &session_key {
                    let mut switches = self.session_switches.lock();
                    if switches.len() >= self.max_entries
                        && !switches.contains_key(session_key)
                        && let Some(oldest) = switches.keys().next().cloned()
                    {
                        switches.remove(&oldest);
                    }
                    let count = switches.entry(session_key.clone()).or_insert(0);
                    *count = count.saturating_add(1);
                }
            }
            ledger.last_rank = Some(rank);
        }
        ledger.rounds_in_tier = ledger.rounds_in_tier.saturating_add(1);
        ledger.continuity_known = continuity_known;
        ledger.last_seen = Some(now);
        let shrunk = observation.reason == OutcomeReason::VerificationFailed
            && failing_set_delta(&ledger.failing_set, &observation.failing_set)
                .is_some_and(|delta| delta.is_clean_shrink());
        let effective_class = if shrunk {
            OutcomeClass::Progress
        } else {
            observation.class
        };
        ledger.failing_set = observation.failing_set.clone();
        match effective_class {
            OutcomeClass::Progress => {
                ledger.progress_streak = ledger.progress_streak.saturating_add(1);
                ledger.recovery_streak = ledger.recovery_streak.saturating_add(1);
                ledger.regression_streak = 0;
                if ledger.pinned && ledger.progress_streak >= 3 {
                    ledger.pinned = false;
                }
            }
            OutcomeClass::Regression => {
                ledger.regression_streak = ledger.regression_streak.saturating_add(1);
                ledger.progress_streak = 0;
                ledger.recovery_streak = 0;
            }
            OutcomeClass::NoProgress => {
                ledger.progress_streak = 0;
                ledger.recovery_streak = 0;
            }
            OutcomeClass::Unattributable => {}
        }
        ledger.last_outcome = Some(effective_class);
        LedgerSnapshot {
            tier: ledger.tier.clone(),
            rounds_in_tier: ledger.rounds_in_tier,
            progress_streak: ledger.progress_streak,
            recovery_streak: ledger.recovery_streak,
            regression_streak: ledger.regression_streak,
            continuity_known: ledger.continuity_known,
            last_outcome: ledger.last_outcome,
            agent_switches: ledger.switches,
            session_switches: session_key
                .as_ref()
                .and_then(|key| self.session_switches.lock().get(key).copied())
                .unwrap_or(0),
            reversals: ledger.reversals,
            pinned: ledger.pinned,
            failing_set: ledger.failing_set.clone(),
        }
    }

    pub fn remove(&self, request: &Request) {
        let Some(key) = scoped_key(request) else {
            return;
        };
        self.entries.lock().remove(&key);
        if let Some(session_key) = session_scoped_key(request) {
            self.session_switches.lock().remove(&session_key);
        }
    }

    pub fn peek(&self, request: &Request, tier: &str) -> LedgerSnapshot {
        let Some(key) = scoped_key(request) else {
            return LedgerSnapshot {
                tier: Some(tier.to_string()),
                ..LedgerSnapshot::default()
            };
        };
        let entries = self.entries.lock();
        let Some(ledger) = entries.get(&key) else {
            return LedgerSnapshot {
                tier: Some(tier.to_string()),
                ..LedgerSnapshot::default()
            };
        };
        let session_switches = session_scoped_key(request)
            .and_then(|session_key| self.session_switches.lock().get(&session_key).copied())
            .unwrap_or(0);
        LedgerSnapshot {
            tier: ledger.tier.clone(),
            rounds_in_tier: ledger.rounds_in_tier,
            progress_streak: ledger.progress_streak,
            recovery_streak: ledger.recovery_streak,
            regression_streak: ledger.regression_streak,
            continuity_known: ledger.continuity_known,
            last_outcome: ledger.last_outcome,
            agent_switches: ledger.switches,
            session_switches,
            reversals: ledger.reversals,
            pinned: ledger.pinned,
            failing_set: ledger.failing_set.clone(),
        }
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.entries.lock().len()
    }
}

pub fn classify_tool_signals(signals: Option<&ToolSignals>) -> OutcomeObservation {
    let Some(signals) = signals else {
        return OutcomeObservation {
            class: OutcomeClass::Unattributable,
            reason: OutcomeReason::NoSignal,
            failing_set: FailingSet::Unknown,
        };
    };
    if signals.loop_repeated_result
        || signals.loop_repeated_call
        || signals.loop_alternating
        || signals.loop_error_streak
        || signals.same_file_churn
        || signals.semantic_actions.loop_repeated_read
    {
        return OutcomeObservation {
            class: OutcomeClass::NoProgress,
            reason: OutcomeReason::Loop,
            failing_set: signals.failing_set.clone(),
        };
    }
    if signals.verification_failed {
        return OutcomeObservation {
            class: OutcomeClass::Regression,
            reason: OutcomeReason::VerificationFailed,
            failing_set: signals.failing_set.clone(),
        };
    }
    if signals.severity >= 0.7 && signals.edits_since_verification {
        return OutcomeObservation {
            class: OutcomeClass::Regression,
            reason: OutcomeReason::HardFailure,
            failing_set: signals.failing_set.clone(),
        };
    }
    if signals.tests_passed
        && !signals.edits_since_verification
        && (signals.edit_count > 0 || signals.write_count > 0)
    {
        return OutcomeObservation {
            class: OutcomeClass::Progress,
            reason: OutcomeReason::VerifiedGreenAfterEdit,
            failing_set: signals.failing_set.clone(),
        };
    }
    if signals.edits_since_verification {
        return OutcomeObservation {
            class: OutcomeClass::NoProgress,
            reason: OutcomeReason::UnverifiedEdit,
            failing_set: signals.failing_set.clone(),
        };
    }
    OutcomeObservation {
        class: OutcomeClass::Unattributable,
        reason: OutcomeReason::Activity,
        failing_set: signals.failing_set.clone(),
    }
}

fn session_scoped_key(request: &Request) -> Option<String> {
    let metadata = request.metadata.as_ref()?;
    let session = metadata.session_id.as_deref().filter(|id| !id.is_empty())?;
    let caller_scope = caller_scope(request).unwrap_or("");
    Some(format!("{caller_scope}\u{1f}{session}"))
}

fn scoped_key(request: &Request) -> Option<String> {
    let metadata = request.metadata.as_ref()?;
    let session = metadata.session_id.as_deref().filter(|id| !id.is_empty())?;
    let agent = metadata.agent_id.as_deref().unwrap_or("");
    let task = metadata.task_id.as_deref().unwrap_or("");
    let caller_scope = caller_scope(request).unwrap_or("");
    Some(format!(
        "{caller_scope}\u{1f}{session}\u{1f}{agent}\u{1f}{task}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use switchyard_protocol::Metadata;

    fn request(session: &str, caller_scope: &str) -> Request {
        let mut headers = http::HeaderMap::new();
        headers.insert(
            "x-switchyard-caller-scope",
            http::HeaderValue::from_str(caller_scope).expect("valid scope"),
        );
        Request {
            metadata: Some(Metadata {
                session_id: Some(session.to_string()),
                http_headers: Some(headers),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    fn observation(class: OutcomeClass) -> OutcomeObservation {
        OutcomeObservation {
            class,
            reason: OutcomeReason::Activity,
            failing_set: FailingSet::Unknown,
        }
    }

    #[test]
    fn recovery_requires_consecutive_progress_and_keeps_continuity_on_noise() {
        let store = SessionLedgerStore::default();
        let req = request("s1", "caller-a");
        let first = store.record(&req, "fast", 0, observation(OutcomeClass::Progress));
        assert!(!first.recovery_ready_with(2), "cold start is not recovery");
        let second = store.record(&req, "fast", 0, observation(OutcomeClass::Progress));
        assert!(second.recovery_ready_with(2));
        let noisy = store.record(&req, "fast", 0, observation(OutcomeClass::Unattributable));
        assert_eq!(noisy.recovery_streak, 2);
        let failed = store.record(&req, "fast", 0, observation(OutcomeClass::Regression));
        assert_eq!(failed.recovery_streak, 0);
        assert!(!failed.recovery_ready_with(2));
    }

    #[test]
    fn caller_scope_and_agent_isolate_ledgers() {
        let store = SessionLedgerStore::default();
        let a = store.record(
            &request("s1", "caller-a"),
            "fast",
            0,
            observation(OutcomeClass::Progress),
        );
        let b = store.record(
            &request("s1", "caller-b"),
            "fast",
            0,
            observation(OutcomeClass::Progress),
        );
        assert!(!a.recovery_ready_with(2));
        assert!(!b.recovery_ready_with(2));
        assert_eq!(store.len(), 2);
    }

    #[test]
    fn caller_scope_whitespace_and_oversize_normalize_like_fallthrough() {
        assert_eq!(
            scoped_key(&request("s1", "  caller-a  ")),
            scoped_key(&request("s1", "caller-a")),
            "surrounding whitespace is trimmed before keying"
        );
        let oversized = "x".repeat(129);
        let without_scope = Request {
            metadata: Some(Metadata {
                session_id: Some("s1".to_string()),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(
            scoped_key(&request("s1", &oversized)),
            scoped_key(&without_scope),
            "an oversized caller scope is rejected as if absent"
        );
    }

    #[test]
    fn tier_change_resets_tenure_streaks() {
        let store = SessionLedgerStore::default();
        let req = request("s1", "caller-a");
        store.record(&req, "fast", 0, observation(OutcomeClass::Progress));
        store.record(&req, "fast", 0, observation(OutcomeClass::Progress));
        let switched = store.record(&req, "balanced", 10, observation(OutcomeClass::Progress));
        assert_eq!(switched.rounds_in_tier, 1);
        assert_eq!(switched.recovery_streak, 1);
        assert!(!switched.recovery_ready_with(2));
    }

    #[test]
    fn signals_classify_loop_and_verification_outcomes() {
        let signals = ToolSignals {
            loop_repeated_call: true,
            ..ToolSignals::default()
        };
        assert_eq!(
            classify_tool_signals(Some(&signals)).class,
            OutcomeClass::NoProgress
        );
        let failed = ToolSignals {
            verification_failed: true,
            ..ToolSignals::default()
        };
        assert_eq!(
            classify_tool_signals(Some(&failed)).reason,
            OutcomeReason::VerificationFailed
        );
        let green = ToolSignals {
            tests_passed: true,
            edit_count: 1,
            ..ToolSignals::default()
        };
        assert_eq!(
            classify_tool_signals(Some(&green)).class,
            OutcomeClass::Progress
        );
    }
    #[test]
    fn repeated_direction_reversals_pin_the_session() {
        let store = SessionLedgerStore::default();
        let req = request("s1", "caller-a");
        let _ = store.record(&req, "fast", 0, observation(OutcomeClass::Progress));
        let _ = store.record(&req, "balanced", 10, observation(OutcomeClass::Progress));
        let _ = store.record(&req, "fast", 0, observation(OutcomeClass::Progress));
        let pinned = store.record(&req, "balanced", 10, observation(OutcomeClass::Progress));
        assert_eq!(pinned.reversals, 2);
        assert!(pinned.pinned);
        let _ = store.record(&req, "balanced", 10, observation(OutcomeClass::Progress));
        let recovered = store.record(&req, "balanced", 10, observation(OutcomeClass::Progress));
        assert_eq!(recovered.progress_streak, 3);
        assert!(!recovered.pinned);
    }

    #[test]
    fn failing_set_shrink_counts_as_recovery_only_without_new_failures() {
        let store = SessionLedgerStore::default();
        let req = request("s1", "caller-a");
        let failing = OutcomeObservation {
            class: OutcomeClass::Regression,
            reason: OutcomeReason::VerificationFailed,
            failing_set: FailingSet::Known(vec!["test_a".into(), "test_b".into()]),
        };
        let _ = store.record(&req, "fast", 0, failing.clone());
        let shrunk = OutcomeObservation {
            failing_set: FailingSet::Known(vec!["test_a".into()]),
            ..failing.clone()
        };
        let progress = store.record(&req, "fast", 0, shrunk);
        assert_eq!(progress.progress_streak, 1);
        assert_eq!(progress.recovery_streak, 1);
        assert_eq!(progress.last_outcome, Some(OutcomeClass::Progress));
        let regressed = OutcomeObservation {
            failing_set: FailingSet::Known(vec!["test_a".into(), "test_b".into()]),
            ..failing.clone()
        };
        let reset = store.record(&req, "fast", 0, regressed);
        assert_eq!(reset.progress_streak, 0);
        assert_eq!(reset.recovery_streak, 0);
    }

    #[test]
    fn task_id_isolates_ledger_state() {
        let store = SessionLedgerStore::default();
        let mut first = request("s1", "caller-a");
        first.metadata.as_mut().expect("metadata").task_id = Some("task-1".into());
        let mut second = request("s1", "caller-a");
        second.metadata.as_mut().expect("metadata").task_id = Some("task-2".into());
        let _ = store.record(&first, "fast", 0, observation(OutcomeClass::Progress));
        let other = store.record(&second, "fast", 0, observation(OutcomeClass::Progress));
        assert!(!other.recovery_ready_with(2));
        let first_again = store.record(&first, "fast", 0, observation(OutcomeClass::Progress));
        assert!(first_again.recovery_ready_with(2));
    }
}
