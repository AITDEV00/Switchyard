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

/// The input modalities a request actually uses, as decoded content.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RequestCapabilityFacts {
    /// Any image block in the conversation, instructions, or tool results.
    pub has_images: bool,
}

impl RequestCapabilityFacts {
    /// Scans the whole effective conversation: instructions, messages, and
    /// media nested inside tool-result content.
    pub fn of(request: &LlmRequest) -> Self {
        let mut facts = Self::default();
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
            scan(content, &mut facts);
        }
        facts
    }
}

// Recurses into tool-result content the same way translation does: a block
// either decides a fact or, when it can nest, hands its content down.
fn scan(content: &[ContentBlock], facts: &mut RequestCapabilityFacts) {
    for block in content {
        match block {
            ContentBlock::Image { .. } => facts.has_images = true,
            ContentBlock::ToolResult(result) => scan(&result.content, facts),
            _ => {}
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
        assert_eq!(
            RequestCapabilityFacts::of(&request),
            RequestCapabilityFacts { has_images: false }
        );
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
