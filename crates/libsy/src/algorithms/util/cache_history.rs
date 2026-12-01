// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, VecDeque};

use switchyard_costs::Pricing;
use switchyard_protocol::{ModelId, Usage};

const RECENT_TURNS: usize = 8;

/// Per-agent input usage observed inside one Stage session.
#[derive(Clone, Debug, Default)]
pub struct StageCacheHistory(HashMap<String, AgentHistory>);

#[derive(Clone, Debug, Default)]
struct AgentHistory {
    served: Option<ModelId>,
    models: HashMap<ModelId, VecDeque<InputTokens>>,
}

#[derive(Clone, Copy, Debug)]
struct InputTokens {
    total: u64,
    cached: u64,
    continued: bool,
}

impl InputTokens {
    fn from_usage(usage: &Usage, continued: bool) -> Option<Self> {
        let cached = usage.cached_input_tokens()?;
        let total = usage
            .input_tokens?
            .checked_add(cached)?
            .checked_add(usage.cache_creation_input_tokens().unwrap_or(0))?;
        (total > 0).then_some(Self {
            total,
            cached,
            continued,
        })
    }
}

impl StageCacheHistory {
    pub(crate) fn record(&mut self, agent: Option<&str>, model: &ModelId, usage: Option<&Usage>) {
        let agent = agent.unwrap_or_default();
        let history = match self.0.get_mut(agent) {
            Some(history) => history,
            None => self.0.entry(agent.to_owned()).or_default(),
        };
        let continued = history.served.as_ref() == Some(model);
        if !continued {
            history.served = Some(model.clone());
        }
        if let Some(tokens) = usage.and_then(|usage| InputTokens::from_usage(usage, continued)) {
            if let Some(window) = history.models.get_mut(model) {
                if window.len() == RECENT_TURNS {
                    window.pop_front();
                }
                window.push_back(tokens);
            } else {
                history
                    .models
                    .insert(model.clone(), VecDeque::from([tokens]));
            }
        } else {
            history.models.remove(model);
        }
    }

    /// Returns the last serving model and the fraction of input cost saved by staying.
    /// Both estimates use the same next prompt, so its token count cancels.
    pub(crate) fn savings_on_switch(
        &self,
        agent: Option<&str>,
        switch: &ModelId,
        pricing: &Pricing,
    ) -> Option<(&ModelId, f64)> {
        let history = self.0.get(agent.unwrap_or_default())?;
        let stay = history.served.as_ref()?;
        if stay == switch {
            return None;
        }
        let unit_cost = |model: &ModelId| {
            let window = history.models.get(model)?;
            // Two same-model continuations give a warmer estimate for staying.
            // Returning to a model uses its whole window, including cold turns.
            let continuations_only =
                model == stay && window.iter().filter(|t| t.continued).nth(1).is_some();
            let (total, cached) = window
                .iter()
                .filter(|turn| !continuations_only || turn.continued)
                .try_fold((0_u64, 0_u64), |(total, cached), turn| {
                    Some((
                        total.checked_add(turn.total)?,
                        cached.checked_add(turn.cached)?,
                    ))
                })?;
            Some(pricing.estimate_input_cost(model.as_str(), total, cached)? / total as f64)
        };
        let stay_cost = unit_cost(stay)?;
        let switch_cost = unit_cost(switch)?;
        (switch_cost > stay_cost).then(|| (stay, (switch_cost - stay_cost) / switch_cost))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stay_uses_two_recent_continuations_and_return_uses_the_full_window() {
        let a = ModelId::from("a");
        let b = ModelId::from("b");
        let prices = Pricing::parse(br#"{"prices":[{"models":["a","b"],"input":1,"cache_read":0,"output":1,"cache_write":1}]}"#).unwrap();
        let mut history = StageCacheHistory::default();
        let record = |history: &mut StageCacheHistory, model: &ModelId, regular, cached| {
            history.record(
                None,
                model,
                Some(&Usage {
                    input_tokens: Some(regular),
                    cache: Usage::cache_details(Some(cached), None),
                    ..Default::default()
                }),
            );
        };
        let saved =
            |history: &StageCacheHistory| history.savings_on_switch(None, &b, &prices).unwrap().1;
        record(&mut history, &b, 100, 0);
        record(&mut history, &b, 0, 100);
        record(&mut history, &b, 0, 100);
        record(&mut history, &a, 60, 40);
        record(&mut history, &a, 0, 100);
        assert!((saved(&history) - 0.1).abs() < 1e-10);

        record(&mut history, &a, 60, 140);
        assert!((saved(&history) - 0.4).abs() < 1e-10);
        record(&mut history, &b, 100, 0);
        record(&mut history, &a, 100, 0);
        assert!((saved(&history) - 0.6).abs() < 1e-10);

        for _ in 0..RECENT_TURNS {
            record(&mut history, &b, 100, 0);
            record(&mut history, &a, 50, 50);
        }
        assert!((saved(&history) - 0.5).abs() < 1e-10);
    }

    #[test]
    fn requires_reported_usage_known_prices_and_a_cheaper_stay() {
        let a = ModelId::from("a");
        let b = ModelId::from("b");
        let prices = Pricing::parse(br#"{"prices":[{"models":["a","b"],"input":10,"cache_read":0,"output":50,"cache_write":20}]}"#).unwrap();
        let mut history = StageCacheHistory::default();
        let usage = |input, cached, writes| Usage {
            input_tokens: Some(input),
            cache: Usage::cache_details(cached, writes),
            ..Usage::default()
        };
        // Both models must have observations, and a reported zero is usable.
        history.record(None, &b, Some(&usage(500, Some(0), None)));
        assert!(history.savings_on_switch(None, &a, &prices).is_none());
        history.record(None, &a, Some(&usage(0, Some(200), Some(100))));
        history.record(None, &a, Some(&usage(100, Some(0), None)));
        let (previous, saved) = history.savings_on_switch(None, &b, &prices).unwrap();
        assert_eq!(previous, &a);
        assert!((saved - 0.5).abs() < 1e-10);
        assert!(history.savings_on_switch(None, &a, &prices).is_none());
        assert!(
            history
                .savings_on_switch(None, &b, &Pricing::default())
                .is_none()
        );

        history.record(None, &a, None);
        assert!(history.savings_on_switch(None, &b, &prices).is_none());
        history.record(None, &a, Some(&usage(500, Some(0), None)));
        assert!(history.savings_on_switch(None, &b, &prices).is_none());

        history.record(None, &b, Some(&usage(10, None, None)));
        history.record(None, &a, Some(&usage(0, Some(1_000), None)));
        assert!(history.savings_on_switch(None, &b, &prices).is_none());
    }
}
