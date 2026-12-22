// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tier de gating for the legacy stage cascade adapter.

/// Per-tier input capabilities the legacy cascade config carries.
///
/// `None` leaves the tier unconstrained, which is the default for routes whose
/// tiers are chosen to fit together. An explicit `false` removes the tier from
/// requests using that input.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TierCapabilities {
    /// Whether the efficient tier accepts image input.
    pub efficient_vision: Option<bool>,
    /// Whether the capable tier accepts image input.
    pub capable_vision: Option<bool>,
    /// Whether the reasoner tier accepts image input.
    pub reasoner_vision: Option<bool>,
}

impl TierCapabilities {
    /// Whether any tier is explicitly constrained.
    pub fn is_constrained(&self) -> bool {
        [
            self.efficient_vision,
            self.capable_vision,
            self.reasoner_vision,
        ]
        .into_iter()
        .any(|vision| vision.is_some())
    }
}
