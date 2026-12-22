// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use switchyard_protocol::{Category, Request};

use crate::core::algorithm::Driver;

pub(crate) const TIER_CAPACITY_HEADER: &str = "x-switchyard-tier-capacity";
const MAX_ESCALATION_RHO: f64 = 0.80;
const MIN_ESCALATION_HEADROOM: f64 = 0.10;
const MAX_SNAPSHOT_AGE_MS: u64 = 60_000;

#[derive(Clone, Debug, Default, Deserialize)]
pub(crate) struct CapacitySnapshot {
    #[serde(default)]
    tiers: BTreeMap<String, TierCapacity>,
}

#[derive(Clone, Debug, Default, Deserialize)]
struct TierCapacity {
    healthy: Option<bool>,
    rho: Option<f64>,
    headroom: Option<f64>,
    updated_at_ms: Option<u64>,
}

impl CapacitySnapshot {
    fn allows_escalation(&self, tier: &str) -> bool {
        let Some(entry) = self.tiers.get(tier) else {
            return false;
        };
        if entry.healthy == Some(false) {
            return false;
        }
        if let Some(updated_at_ms) = entry.updated_at_ms {
            let now = now_ms();
            if updated_at_ms > now || now.saturating_sub(updated_at_ms) > MAX_SNAPSHOT_AGE_MS {
                return false;
            }
        }
        entry.rho.unwrap_or(1.0) <= MAX_ESCALATION_RHO
            && entry.headroom.unwrap_or(0.0) >= MIN_ESCALATION_HEADROOM
    }
}

pub(crate) fn snapshot(request: &Request) -> Option<CapacitySnapshot> {
    let headers = request.metadata.as_ref()?.http_headers.as_ref()?;
    let raw = headers.get(TIER_CAPACITY_HEADER)?.to_str().ok()?;
    Some(serde_json::from_str(raw).unwrap_or_default())
}

pub(crate) fn allows_escalation(request: &Request, tier: &str) -> Option<bool> {
    snapshot(request).map(|snapshot| snapshot.allows_escalation(tier))
}

pub(crate) fn clamp_category(request: &Request, driver: &Driver, chosen: Category) -> Category {
    if chosen == Category::Efficient {
        return chosen;
    }
    let Some(snapshot) = snapshot(request) else {
        return chosen;
    };
    if snapshot.allows_escalation(chosen.as_str()) {
        return chosen;
    }
    for candidate in [Category::Capable, Category::Efficient] {
        if candidate == chosen || driver.models_for(&candidate).is_empty() {
            continue;
        }
        if candidate == Category::Efficient || snapshot.allows_escalation(candidate.as_str()) {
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
        assert!(snapshot(&Request::default()).is_none());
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
}
