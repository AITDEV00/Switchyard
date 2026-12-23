// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

export * from "./algorithm.js";
export { TranslationEngine, TranslationError, WireFormat } from "./translation.js";

/** Text and tool activity used for routing, in Switchyard's message format. */
export type RoutingContent =
  | { type: "text"; text: string }
  | { type: "tool_call"; id: string; name: string; arguments: Record<string, unknown> }
  | { type: "tool_result"; tool_call_id: string; content: readonly RoutingContent[]; is_error: boolean };

export interface RoutingMessage {
  role: "system" | "developer" | "user" | "assistant" | "tool";
  content: readonly RoutingContent[];
}

export interface DecisionRequest {
  model?: string | null;
  input: RoutingMessage[];
  questions: Record<string, DecisionQuestion>;
}

export interface DecisionQuestion {
  instructions: string;
  kind:
    | { type: "boolean"; data: { true_description?: unknown; false_description?: unknown } }
    | { type: "choice"; data: { options: { id: string; description: string }[] } }
    | { type: "score"; data: { levels: unknown[] } };
}

export interface DecisionResponse {
  id?: string | null;
  model?: string | null;
  answers: Record<string, DecisionAnswer>;
  usage?: {
    input_tokens?: number | null;
    cached_input_tokens?: number | null;
    cache_creation_input_tokens?: number | null;
    output_tokens?: number | null;
    total_tokens?: number | null;
    reasoning_tokens?: number | null;
  };
}

export interface DecisionAnswer {
  value:
    | { type: "boolean"; data: { type: "value"; data: boolean } | { type: "probability_true"; data: number } }
    | { type: "choice"; data: { selected: string; probabilities?: Record<string, number> | null } }
    | { type: "score"; data: { value: number; probabilities?: number[] | null } };
  provider_confidence?: number | null;
}