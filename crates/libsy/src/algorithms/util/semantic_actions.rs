// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure semantic projection of tool steps into canonical actions, targets, and
//! round-grouped read coverage.

use std::collections::{BTreeMap, BTreeSet};

use sha2::{Digest, Sha256};

pub(crate) const MAX_TRACKED_ROUNDS: usize = 256;
pub(crate) const MAX_TRACKED_TARGETS: usize = 128;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub(crate) enum ActionKind {
    Read,
    Mutate,
    Verify,
    Plan,
    Other,
}

impl ActionKind {
    pub(crate) fn project(reads: bool, mutates: bool, verifies: bool, plan: bool) -> Self {
        if verifies {
            Self::Verify
        } else if mutates {
            Self::Mutate
        } else if reads {
            Self::Read
        } else if plan {
            Self::Plan
        } else {
            Self::Other
        }
    }
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct CanonicalTarget(String);

impl CanonicalTarget {
    pub(crate) fn parse(raw: &str) -> Option<Self> {
        let normalized = normalize_target(raw)?;
        let mut hasher = Sha256::new();
        hasher.update(b"switchyard-semantic-target-v1\0");
        hasher.update(normalized.as_bytes());
        let digest = hex::encode(hasher.finalize());
        Some(Self(format!("v1:{}", &digest[..16])))
    }
}

fn normalize_target(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_matches('"').trim_matches('\'');
    if trimmed.is_empty() {
        return None;
    }
    let slash = trimmed.replace('\\', "/");
    let absolute = slash.starts_with('/');
    let collapse = slash
        .split('/')
        .fold(Vec::<&str>::new(), |mut parts, part| {
            match part {
                "" | "." => {}
                ".." => {
                    parts.pop();
                }
                other => parts.push(other),
            }
            parts
        });
    if collapse.is_empty() {
        return None;
    }
    let joined = collapse.join("/");
    Some(if absolute {
        format!("/{joined}")
    } else {
        joined
    })
}

#[derive(Clone, Debug)]
pub(crate) struct ProjectedStep<'a> {
    pub(crate) round: usize,
    pub(crate) kind: ActionKind,
    pub(crate) target: Option<&'a CanonicalTarget>,
    pub(crate) mutates: bool,
    pub(crate) result_digest: &'a str,
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct ActionSummary {
    pub(crate) action_rounds: u32,
    pub(crate) action_kinds: BTreeSet<ActionKind>,
    pub(crate) distinct_targets: u32,
    pub(crate) edited_files: u32,
    pub(crate) edited_files_read_before: u32,
    pub(crate) uncovered_edits: u32,
    pub(crate) repeated_read_incidents: u32,
    pub(crate) stale_read_incidents: u32,
    pub(crate) loop_repeated_read: bool,
}

impl ActionSummary {
    pub(crate) fn action_kind_count(&self) -> u8 {
        u8::try_from(self.action_kinds.len()).unwrap_or(u8::MAX)
    }
}

#[derive(Default)]
struct RoundBucket<'a> {
    kinds: BTreeSet<ActionKind>,
    read_targets: BTreeMap<&'a CanonicalTarget, &'a str>,
    mutate_targets: BTreeSet<&'a CanonicalTarget>,
}

#[derive(Clone, Copy)]
struct DriftState<'a> {
    last_digest: &'a str,
    same_digest_streak: u32,
    mutated_since_read: bool,
}

pub(crate) fn summarize_actions<'a, I>(steps: I) -> ActionSummary
where
    I: IntoIterator<Item = ProjectedStep<'a>>,
{
    let rounds = collect_rounds(steps);
    let mut summary = ActionSummary::default();
    let mut seen_targets: BTreeSet<&'a CanonicalTarget> = BTreeSet::new();
    let mut read_seen: BTreeSet<&'a CanonicalTarget> = BTreeSet::new();
    let mut edited_seen: BTreeSet<&'a CanonicalTarget> = BTreeSet::new();
    let mut drift: BTreeMap<&'a CanonicalTarget, DriftState<'a>> = BTreeMap::new();
    for bucket in rounds.values() {
        summary.action_kinds.extend(bucket.kinds.iter().copied());
        summary.action_rounds = summary.action_rounds.saturating_add(1);
        for target in &bucket.mutate_targets {
            let Some(target) = track_target(target, &mut seen_targets) else {
                continue;
            };
            if edited_seen.insert(target) {
                if read_seen.contains(target) {
                    summary.edited_files_read_before =
                        summary.edited_files_read_before.saturating_add(1);
                } else {
                    summary.uncovered_edits = summary.uncovered_edits.saturating_add(1);
                }
            }
            let state = drift.entry(target).or_insert(DriftState {
                last_digest: "",
                same_digest_streak: 0,
                mutated_since_read: true,
            });
            state.mutated_since_read = true;
            state.same_digest_streak = 0;
        }
        for (target, digest) in &bucket.read_targets {
            let Some(target) = track_target(target, &mut seen_targets) else {
                continue;
            };
            let repeated = read_seen.contains(target);
            read_seen.insert(target);
            if !repeated {
                drift.insert(
                    target,
                    DriftState {
                        last_digest: digest,
                        same_digest_streak: 1,
                        mutated_since_read: false,
                    },
                );
                continue;
            }
            summary.repeated_read_incidents = summary.repeated_read_incidents.saturating_add(1);
            let state = drift.entry(target).or_insert(DriftState {
                last_digest: digest,
                same_digest_streak: 1,
                mutated_since_read: false,
            });
            if state.mutated_since_read {
                state.mutated_since_read = false;
                state.last_digest = digest;
                state.same_digest_streak = 1;
            } else if state.last_digest == *digest {
                summary.stale_read_incidents = summary.stale_read_incidents.saturating_add(1);
                state.same_digest_streak = state.same_digest_streak.saturating_add(1);
                summary.loop_repeated_read |= state.same_digest_streak >= 3;
            } else {
                state.last_digest = digest;
                state.same_digest_streak = 1;
            }
        }
    }
    summary.distinct_targets = u32::try_from(seen_targets.len()).unwrap_or(u32::MAX);
    summary.edited_files = u32::try_from(edited_seen.len()).unwrap_or(u32::MAX);
    summary
}

fn collect_rounds<'a, I>(steps: I) -> BTreeMap<usize, RoundBucket<'a>>
where
    I: IntoIterator<Item = ProjectedStep<'a>>,
{
    let mut rounds: BTreeMap<usize, RoundBucket<'a>> = BTreeMap::new();
    for step in steps {
        if !rounds.contains_key(&step.round) && rounds.len() >= MAX_TRACKED_ROUNDS {
            continue;
        }
        let bucket = rounds.entry(step.round).or_default();
        bucket.kinds.insert(step.kind);
        if step.mutates {
            bucket.kinds.insert(ActionKind::Mutate);
        }
        if let Some(target) = step.target {
            if step.mutates {
                if bucket.mutate_targets.len() < MAX_TRACKED_TARGETS
                    || bucket.mutate_targets.contains(target)
                {
                    bucket.mutate_targets.insert(target);
                }
            } else if step.kind == ActionKind::Read
                && (bucket.read_targets.len() < MAX_TRACKED_TARGETS
                    || bucket.read_targets.contains_key(target))
            {
                bucket
                    .read_targets
                    .entry(target)
                    .or_insert(step.result_digest);
            }
        }
    }
    rounds
}

fn track_target<'a>(
    target: &'a CanonicalTarget,
    seen: &mut BTreeSet<&'a CanonicalTarget>,
) -> Option<&'a CanonicalTarget> {
    if seen.contains(target) || seen.len() < MAX_TRACKED_TARGETS {
        seen.insert(target);
        Some(target)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(raw: &str) -> CanonicalTarget {
        CanonicalTarget::parse(raw).expect("valid target")
    }

    fn step<'a>(
        round: usize,
        kind: ActionKind,
        target: Option<&'a CanonicalTarget>,
        mutates: bool,
        result_digest: &'a str,
    ) -> ProjectedStep<'a> {
        ProjectedStep {
            round,
            kind,
            target,
            mutates,
            result_digest,
        }
    }

    #[test]
    fn canonical_target_normalizes_path_spelling_and_hides_raw_path() {
        let dotted = target("./src/lib.rs");
        let windows = target(r"src\lib.rs");
        assert_eq!(dotted, windows);
        assert_ne!(dotted, target("src/main.rs"));
        assert_ne!(dotted, target("/src/lib.rs"));
        assert!(!dotted.0.contains("src"));
        assert!(dotted.0.len() <= 19);
    }

    #[test]
    fn action_kind_projection_prefers_verify_then_mutate_then_read_then_plan() {
        assert_eq!(
            ActionKind::project(true, true, true, true),
            ActionKind::Verify
        );
        assert_eq!(
            ActionKind::project(true, true, false, true),
            ActionKind::Mutate
        );
        assert_eq!(
            ActionKind::project(true, false, false, true),
            ActionKind::Read
        );
        assert_eq!(
            ActionKind::project(false, false, false, true),
            ActionKind::Plan
        );
        assert_eq!(
            ActionKind::project(false, false, false, false),
            ActionKind::Other
        );
    }

    #[test]
    fn parallel_actions_in_one_round_do_not_inflate_counts_or_cover_same_round_edits() {
        let a = target("src/a.rs");
        let b = target("src/b.rs");
        let summary = summarize_actions([
            step(1, ActionKind::Read, Some(&a), false, "same"),
            step(1, ActionKind::Read, Some(&a), false, "same"),
            step(1, ActionKind::Mutate, Some(&b), true, "edited"),
            step(1, ActionKind::Read, Some(&b), false, "read"),
        ]);
        assert_eq!(summary.action_rounds, 1);
        assert_eq!(summary.action_kind_count(), 2);
        assert_eq!(summary.distinct_targets, 2);
        assert_eq!(summary.edited_files, 1);
        assert_eq!(summary.edited_files_read_before, 0);
        assert_eq!(summary.uncovered_edits, 1);
        assert_eq!(summary.repeated_read_incidents, 0);
        assert_eq!(summary.stale_read_incidents, 0);
        assert!(!summary.loop_repeated_read);
    }

    #[test]
    fn earlier_round_read_covers_edit_while_other_edit_stays_uncovered() {
        let a = target("src/a.rs");
        let b = target("src/b.rs");
        let summary = summarize_actions([
            step(1, ActionKind::Read, Some(&a), false, "a"),
            step(2, ActionKind::Mutate, Some(&a), true, "edit-a"),
            step(2, ActionKind::Mutate, Some(&a), true, "edit-a-2"),
            step(2, ActionKind::Mutate, Some(&b), true, "edit-b"),
        ]);
        assert_eq!(summary.edited_files, 2);
        assert_eq!(summary.edited_files_read_before, 1);
        assert_eq!(summary.uncovered_edits, 1);
    }

    #[test]
    fn repeated_unchanged_reads_across_rounds_are_stale_drift_loop() {
        let a = target("src/a.rs");
        let summary = summarize_actions([
            step(1, ActionKind::Read, Some(&a), false, "same"),
            step(2, ActionKind::Read, Some(&a), false, "same"),
            step(3, ActionKind::Read, Some(&a), false, "same"),
        ]);
        assert_eq!(summary.repeated_read_incidents, 2);
        assert_eq!(summary.stale_read_incidents, 2);
        assert!(summary.loop_repeated_read);
    }

    #[test]
    fn repeated_reads_with_changing_results_do_not_become_a_loop() {
        let a = target("src/a.rs");
        let summary = summarize_actions([
            step(1, ActionKind::Read, Some(&a), false, "one"),
            step(2, ActionKind::Read, Some(&a), false, "two"),
            step(3, ActionKind::Read, Some(&a), false, "three"),
        ]);
        assert_eq!(summary.repeated_read_incidents, 2);
        assert_eq!(summary.stale_read_incidents, 0);
        assert!(!summary.loop_repeated_read);
    }

    #[test]
    fn mutation_resets_stale_read_chain() {
        let a = target("src/a.rs");
        let summary = summarize_actions([
            step(1, ActionKind::Read, Some(&a), false, "same"),
            step(2, ActionKind::Read, Some(&a), false, "same"),
            step(3, ActionKind::Mutate, Some(&a), true, "edit"),
            step(4, ActionKind::Read, Some(&a), false, "same"),
        ]);
        assert_eq!(summary.repeated_read_incidents, 2);
        assert_eq!(summary.stale_read_incidents, 1);
        assert!(!summary.loop_repeated_read);
    }

    #[test]
    fn mutating_one_target_does_not_reset_another_targets_read_chain() {
        let a = target("src/a.rs");
        let b = target("src/b.rs");
        let summary = summarize_actions([
            step(1, ActionKind::Read, Some(&a), false, "a"),
            step(1, ActionKind::Read, Some(&b), false, "b"),
            step(2, ActionKind::Read, Some(&b), false, "b"),
            step(3, ActionKind::Mutate, Some(&a), true, "edit-a"),
            step(4, ActionKind::Read, Some(&b), false, "b"),
        ]);
        assert_eq!(summary.repeated_read_incidents, 2);
        assert_eq!(summary.stale_read_incidents, 2);
        assert!(summary.loop_repeated_read);
    }

    #[test]
    fn mutation_restarts_the_loop_chain_for_the_mutated_target() {
        let a = target("src/a.rs");
        let summary = summarize_actions([
            step(1, ActionKind::Read, Some(&a), false, "same"),
            step(2, ActionKind::Read, Some(&a), false, "same"),
            step(3, ActionKind::Mutate, Some(&a), true, "edit"),
            step(4, ActionKind::Read, Some(&a), false, "same"),
            step(5, ActionKind::Read, Some(&a), false, "same"),
            step(6, ActionKind::Read, Some(&a), false, "same"),
        ]);
        assert_eq!(summary.repeated_read_incidents, 4);
        assert_eq!(summary.stale_read_incidents, 3);
        assert!(summary.loop_repeated_read);
    }
}
