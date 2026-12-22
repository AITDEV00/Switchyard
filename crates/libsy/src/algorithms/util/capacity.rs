// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use switchyard_protocol::{Category, Request};

use crate::core::algorithm::Driver;

pub(crate) const TIER_CAPACITY_HEADER: &str = "x-switchyard-tier-capacity";
const MAX_SNAPSHOT_SCHEMA_VERSION: u32 = 1;
const MAX_FUTURE_SKEW_MS: u64 = 5_000;

#[derive(Clone, Copy, Debug)]
pub(crate) struct CapacityPolicy {
    pub max_escalation_rho: f64,
    pub min_escalation_headroom: f64,
    pub max_snapshot_age_ms: u64,
    pub max_snapshot_bytes: usize,
    pub max_escalation_failure_rate: f64,
}

impl Default for CapacityPolicy {
    fn default() -> Self {
        Self {
            max_escalation_rho: 0.80,
            min_escalation_headroom: 0.10,
            max_snapshot_age_ms: 60_000,
            max_snapshot_bytes: 16 * 1024,
            max_escalation_failure_rate: 0.25,
        }
    }
}

#[derive(Clone, Debug, Default, Deserialize)]
pub(crate) struct CapacitySnapshot {
    schema_version: Option<u32>,
    #[serde(default)]
    tiers: BTreeMap<String, TierCapacity>,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct TierCapacity {
    healthy: Option<bool>,
    rho: Option<f64>,
    headroom: Option<f64>,
    in_flight: Option<u64>,
    capacity: Option<u64>,
    updated_at_ms: Option<u64>,
    latency_ms_p50: Option<f64>,
    latency_ms_p90: Option<f64>,
    ttft_ms_p50: Option<f64>,
    failure_rate: Option<f64>,
}

impl TierCapacity {
    fn metrics_are_well_formed(&self) -> bool {
        let finite_nonnegative =
            |value: Option<f64>| value.is_none_or(|value| value.is_finite() && value >= 0.0);
        if !finite_nonnegative(self.latency_ms_p50)
            || !finite_nonnegative(self.latency_ms_p90)
            || !finite_nonnegative(self.ttft_ms_p50)
        {
            return false;
        }
        if let (Some(p50), Some(p90)) = (self.latency_ms_p50, self.latency_ms_p90)
            && p50 > p90
        {
            return false;
        }
        self.failure_rate
            .is_none_or(|rate| rate.is_finite() && (0.0..=1.0).contains(&rate))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum CapacityDecision {
    Allowed,
    Denied,
    Unknown,
}

#[derive(Clone, Debug)]
enum SnapshotState {
    Missing,
    Invalid,
    Present(CapacitySnapshot),
}

impl CapacitySnapshot {
    fn decision(&self, tier: &str, policy: CapacityPolicy) -> CapacityDecision {
        if self
            .schema_version
            .is_some_and(|version| version > MAX_SNAPSHOT_SCHEMA_VERSION)
        {
            return CapacityDecision::Denied;
        }
        let Some(entry) = self.tiers.get(tier) else {
            return CapacityDecision::Denied;
        };
        if entry.healthy != Some(true) || !entry.metrics_are_well_formed() {
            return CapacityDecision::Denied;
        }
        if entry
            .failure_rate
            .is_some_and(|rate| rate > policy.max_escalation_failure_rate)
        {
            return CapacityDecision::Denied;
        }
        if let Some(updated_at_ms) = entry.updated_at_ms {
            let now = now_ms();
            if updated_at_ms > now.saturating_add(MAX_FUTURE_SKEW_MS)
                || now.saturating_sub(updated_at_ms) > policy.max_snapshot_age_ms
            {
                return CapacityDecision::Denied;
            }
        }
        let rho = entry
            .rho
            .filter(|value| value.is_finite() && (0.0..=1.0).contains(value));
        let headroom = entry
            .headroom
            .filter(|value| value.is_finite() && (0.0..=1.0).contains(value));
        if let (Some(rho), Some(headroom)) = (rho, headroom) {
            if let (Some(in_flight), Some(capacity)) = (entry.in_flight, entry.capacity)
                && capacity > 0
            {
                let derived = in_flight as f64 / capacity as f64;
                if !derived.is_finite() || (derived - rho).abs() > 0.05 {
                    return CapacityDecision::Denied;
                }
            }
            return if rho <= policy.max_escalation_rho && headroom >= policy.min_escalation_headroom
            {
                CapacityDecision::Allowed
            } else {
                CapacityDecision::Denied
            };
        }
        CapacityDecision::Unknown
    }
}

fn read_snapshot(request: &Request, policy: CapacityPolicy) -> SnapshotState {
    let Some(headers) = request
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.http_headers.as_ref())
    else {
        return SnapshotState::Missing;
    };
    let Some(value) = headers.get(TIER_CAPACITY_HEADER) else {
        return SnapshotState::Missing;
    };
    let Ok(raw) = value.to_str() else {
        return SnapshotState::Invalid;
    };
    if raw.len() > policy.max_snapshot_bytes {
        return SnapshotState::Invalid;
    }
    match serde_json::from_str::<CapacitySnapshot>(raw) {
        Ok(snapshot) => SnapshotState::Present(snapshot),
        Err(_) => SnapshotState::Invalid,
    }
}

pub(crate) fn escalation_decision(request: &Request, tier: &str) -> CapacityDecision {
    let policy = CapacityPolicy::default();
    match read_snapshot(request, policy) {
        SnapshotState::Missing => CapacityDecision::Unknown,
        SnapshotState::Invalid => CapacityDecision::Denied,
        SnapshotState::Present(snapshot) => snapshot.decision(tier, policy),
    }
}

pub(crate) fn allows_escalation(request: &Request, tier: &str) -> Option<bool> {
    let policy = CapacityPolicy::default();
    match read_snapshot(request, policy) {
        SnapshotState::Missing => None,
        SnapshotState::Invalid => Some(false),
        SnapshotState::Present(snapshot) => Some(matches!(
            snapshot.decision(tier, policy),
            CapacityDecision::Allowed | CapacityDecision::Unknown
        )),
    }
}

pub(crate) fn clamp_category(request: &Request, driver: &Driver, chosen: Category) -> Category {
    if chosen == Category::Efficient {
        return chosen;
    }
    let allowed = |tier: &str| escalation_decision(request, tier) != CapacityDecision::Denied;
    if allowed(chosen.as_str()) {
        return chosen;
    }
    for candidate in [Category::Capable, Category::Efficient] {
        if candidate == chosen || driver.models_for(&candidate).is_empty() {
            continue;
        }
        if candidate == Category::Efficient || allowed(candidate.as_str()) {
            return candidate;
        }
    }
    chosen
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| u64::try_from(duration.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use switchyard_protocol::Metadata;

    fn request_with_snapshot(body: &str) -> Request {
        let mut headers = http::HeaderMap::new();
        headers.insert(
            TIER_CAPACITY_HEADER,
            http::HeaderValue::from_str(body).expect("valid header"),
        );
        Request {
            metadata: Some(Metadata {
                http_headers: Some(headers),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn missing_header_disables_the_gate() {
        assert_eq!(allows_escalation(&Request::default(), "capable"), None);
    }

    #[test]
    fn saturated_or_stale_tiers_reject_optional_escalation() {
        let saturated = request_with_snapshot(
            r#"{"tiers":{"capable":{"healthy":true,"rho":0.91,"headroom":0.09,"updated_at_ms":9999999999999}}}"#,
        );
        assert_eq!(allows_escalation(&saturated, "capable"), Some(false));
        assert_eq!(allows_escalation(&saturated, "reasoner"), Some(false));

        let stale = request_with_snapshot(
            r#"{"tiers":{"capable":{"healthy":true,"rho":0.1,"headroom":0.9,"updated_at_ms":1}}}"#,
        );
        assert_eq!(allows_escalation(&stale, "capable"), Some(false));
    }

    #[test]
    fn healthy_tier_with_headroom_allows_escalation() {
        let healthy = request_with_snapshot(
            r#"{"tiers":{"capable":{"healthy":true,"rho":0.2,"headroom":0.8}}}"#,
        );
        assert_eq!(allows_escalation(&healthy, "capable"), Some(true));
    }

    #[test]
    fn malformed_snapshot_is_conservative() {
        let malformed = request_with_snapshot("not-json");
        assert_eq!(allows_escalation(&malformed, "capable"), Some(false));
    }

    #[test]
    fn missing_health_or_finite_values_are_not_optimistic() {
        let unknown = request_with_snapshot(r#"{"tiers":{"capable":{"rho":0.1,"headroom":0.9}}}"#);
        assert_eq!(allows_escalation(&unknown, "capable"), Some(false));

        let non_finite = request_with_snapshot(
            r#"{"tiers":{"capable":{"healthy":true,"rho":0.1,"headroom":0.9,"updated_at_ms":1e400}}}"#,
        );
        assert_eq!(allows_escalation(&non_finite, "capable"), Some(false));
    }

    #[test]
    fn incompatible_schema_and_future_snapshots_are_rejected() {
        let v2 = request_with_snapshot(
            r#"{"schema_version":2,"tiers":{"capable":{"healthy":true,"rho":0.1,"headroom":0.9}}}"#,
        );
        assert_eq!(allows_escalation(&v2, "capable"), Some(false));

        let future = request_with_snapshot(
            r#"{"tiers":{"capable":{"healthy":true,"rho":0.1,"headroom":0.9,"updated_at_ms":9999999999999}}}"#,
        );
        assert_eq!(allows_escalation(&future, "capable"), Some(false));
    }

    #[test]
    fn oversized_snapshot_is_rejected() {
        let padding = "x".repeat(20_000);
        let oversized = request_with_snapshot(&format!(
            r#"{{"source":"{padding}","tiers":{{"capable":{{"healthy":true,"rho":0.1,"headroom":0.9}}}}}}"#
        ));
        assert_eq!(allows_escalation(&oversized, "capable"), Some(false));
    }

    #[test]
    fn inconsistent_in_flight_and_rho_are_rejected() {
        let inconsistent = request_with_snapshot(
            r#"{"tiers":{"capable":{"healthy":true,"rho":0.1,"headroom":0.9,"in_flight":8,"capacity":8}}}"#,
        );
        assert_eq!(allows_escalation(&inconsistent, "capable"), Some(false));
    }

    #[test]
    fn degraded_and_source_fields_do_not_hide_explicit_saturation() {
        let snapshot = request_with_snapshot(
            r#"{"schema_version":1,"source":"router_only","degraded":"cooldown_unavailable","tiers":{"capable":{"healthy":false,"rho":0.1,"headroom":0.9}}}"#,
        );
        assert_eq!(allows_escalation(&snapshot, "capable"), Some(false));
    }
    #[test]
    fn invalid_latency_and_failure_metrics_are_rejected() {
        let negative = request_with_snapshot(
            r#"{"tiers":{"capable":{"healthy":true,"rho":0.1,"headroom":0.9,"latency_ms_p50":-1}}}"#,
        );
        assert_eq!(allows_escalation(&negative, "capable"), Some(false));

        let inverted = request_with_snapshot(
            r#"{"tiers":{"capable":{"healthy":true,"rho":0.1,"headroom":0.9,"latency_ms_p50":900,"latency_ms_p90":100}}}"#,
        );
        assert_eq!(allows_escalation(&inverted, "capable"), Some(false));

        let bad_failure_rate = request_with_snapshot(
            r#"{"tiers":{"capable":{"healthy":true,"rho":0.1,"headroom":0.9,"failure_rate":1.5}}}"#,
        );
        assert_eq!(allows_escalation(&bad_failure_rate, "capable"), Some(false));

        let valid = request_with_snapshot(
            r#"{"tiers":{"capable":{"healthy":true,"rho":0.1,"headroom":0.9,"latency_ms_p50":100,"latency_ms_p90":900,"ttft_ms_p50":50,"failure_rate":0.05}}}"#,
        );
        assert_eq!(allows_escalation(&valid, "capable"), Some(true));
    }
    #[test]
    fn high_failure_rate_denies_and_missing_load_is_unknown_not_denied() {
        let high_failure = request_with_snapshot(
            r#"{"tiers":{"capable":{"healthy":true,"rho":0.1,"headroom":0.9,"failure_rate":0.3}}}"#,
        );
        assert_eq!(
            escalation_decision(&high_failure, "capable"),
            CapacityDecision::Denied
        );
        let unknown_load = request_with_snapshot(r#"{"tiers":{"capable":{"healthy":true}}}"#);
        assert_eq!(
            escalation_decision(&unknown_load, "capable"),
            CapacityDecision::Unknown
        );
    }
}
