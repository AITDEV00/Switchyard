// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request modality facts an algorithm needs before selecting targets.
//!
//! The normalized [`LlmRequest`](switchyard_protocol::LlmRequest) is the one
//! representation every inbound format decodes into, so this is where a
//! routing algorithm learns what a request carries without re-parsing wire
//! JSON. Content scans recurse into tool results because a tool can return
//! media, and instructions are covered because a prompt handed to the next
//! model is part of what that model must accept.

use switchyard_protocol::{ContentBlock, LlmRequest};

/// The input modalities and hard requirements a request actually uses.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RequestCapabilityFacts {
    /// Any image block in the conversation, instructions, or tool results.
    pub has_images: bool,
    /// Any audio block in the conversation, instructions, or tool results.
    pub has_audio: bool,
    /// Any video block in the conversation, instructions, or tool results.
    pub has_video: bool,
    /// Any file attachment in the conversation, instructions, or tool results.
    pub has_files: bool,
    /// Whether the request declares tools to the model.
    pub has_tools: bool,
    /// Conservative input plus output token estimate for context-window fit.
    pub estimated_context_tokens: u64,
}

impl RequestCapabilityFacts {
    /// Scans the whole effective conversation: instructions, messages, and
    /// media nested inside tool-result content.
    pub fn of(request: &LlmRequest) -> Self {
        let mut facts = Self {
            has_tools: !request.tools.is_empty(),
            ..Self::default()
        };
        let mut text_bytes: u64 = 0;
        for content in request
            .instructions
            .iter()
            .map(|instruction| instruction.content.as_slice())
            .chain(
                request
                    .messages
                    .iter()
                    .map(|message| message.content.as_slice()),
            )
        {
            scan(content, &mut facts, &mut text_bytes);
        }
        if !request.tools.is_empty() {
            text_bytes = text_bytes.saturating_add(
                serde_json::to_string(&request.tools)
                    .map(|tools| tools.len() as u64)
                    .unwrap_or(0),
            );
        }
        let media_tokens = (facts.has_images as u64) * 512
            + (facts.has_audio as u64) * 512
            + (facts.has_video as u64) * 1024
            + (facts.has_files as u64) * 512;
        let text_tokens = text_bytes.div_ceil(4);
        facts.estimated_context_tokens = text_tokens
            .saturating_add(media_tokens)
            .saturating_add(request.output.max_output_tokens.unwrap_or(0));
        facts
    }
}

fn scan(content: &[ContentBlock], facts: &mut RequestCapabilityFacts, text_bytes: &mut u64) {
    for block in content {
        match block {
            ContentBlock::Text { text }
            | ContentBlock::Reasoning { text, .. }
            | ContentBlock::Refusal { text } => {
                *text_bytes = text_bytes.saturating_add(text.len() as u64);
            }
            ContentBlock::Image { .. } => facts.has_images = true,
            ContentBlock::Audio { .. } => facts.has_audio = true,
            ContentBlock::Video { .. } => facts.has_video = true,
            ContentBlock::File { .. } => facts.has_files = true,
            ContentBlock::ToolCall(call) => {
                *text_bytes = text_bytes.saturating_add(
                    call.arguments.to_string().len() as u64 + call.name.len() as u64,
                );
            }
            ContentBlock::ToolResult(result) => scan(&result.content, facts, text_bytes),
            ContentBlock::Unknown { raw, .. } => {
                *text_bytes = text_bytes.saturating_add(raw.to_string().len() as u64);
            }
            ContentBlock::Mcp(mcp) => {
                *text_bytes = text_bytes.saturating_add(
                    serde_json::to_string(mcp)
                        .map(|value| value.len() as u64)
                        .unwrap_or(0),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use switchyard_protocol::{
        ContentBlock, ImageSource, InstructionBlock, LlmRequest, Message, Role, ToolResult,
    };

    fn text(content: &str) -> ContentBlock {
        ContentBlock::Text {
            text: content.to_string(),
        }
    }

    fn image_request(content: Vec<ContentBlock>) -> LlmRequest {
        LlmRequest {
            messages: vec![Message::new(Role::User, content)],
            ..LlmRequest::default()
        }
    }

    #[test]
    fn text_only_request_has_no_facts() {
        let request = image_request(vec![text("hello")]);
        let facts = RequestCapabilityFacts::of(&request);
        assert!(!facts.has_images);
        assert!(!facts.has_audio);
        assert!(!facts.has_video);
        assert!(!facts.has_files);
        assert!(!facts.has_tools);
        assert!(facts.estimated_context_tokens > 0);
    }

    #[test]
    fn a_current_turn_url_image_counts() {
        let request = image_request(vec![
            text("what is this"),
            ContentBlock::Image {
                source: ImageSource::Url {
                    url: "https://example.test/x.png".to_string(),
                    detail: None,
                },
            },
        ]);
        assert!(RequestCapabilityFacts::of(&request).has_images);
    }

    #[test]
    fn a_base64_image_counts() {
        let request = image_request(vec![
            text("decode"),
            ContentBlock::Image {
                source: ImageSource::Base64 {
                    media_type: Some("image/png".to_string()),
                    data: "aGVsbG8=".to_string(),
                },
            },
        ]);
        assert!(RequestCapabilityFacts::of(&request).has_images);
    }

    #[test]
    fn a_historical_image_counts() {
        let mut request = image_request(vec![text("earlier turn")]);
        request.messages.insert(
            0,
            Message::new(
                Role::User,
                vec![ContentBlock::Image {
                    source: ImageSource::Url {
                        url: "https://example.test/old.png".to_string(),
                        detail: None,
                    },
                }],
            ),
        );
        assert!(RequestCapabilityFacts::of(&request).has_images);
    }

    #[test]
    fn a_tool_result_image_counts() {
        let mut request = image_request(vec![text("run the tool")]);
        request.messages.push(Message::new(
            Role::Tool,
            vec![ContentBlock::ToolResult(ToolResult {
                tool_call_id: "call_1".to_string(),
                content: vec![ContentBlock::Image {
                    source: ImageSource::Url {
                        url: "https://example.test/shot.png".to_string(),
                        detail: None,
                    },
                }],
                is_error: None,
            })],
        ));
        assert!(RequestCapabilityFacts::of(&request).has_images);
    }

    #[test]
    fn an_image_in_instructions_counts() {
        let request = LlmRequest {
            instructions: vec![InstructionBlock {
                role: Role::System,
                content: vec![ContentBlock::Image {
                    source: ImageSource::Url {
                        url: "https://example.test/ref.png".to_string(),
                        detail: None,
                    },
                }],
            }],
            ..LlmRequest::default()
        };
        assert!(RequestCapabilityFacts::of(&request).has_images);
    }
}
