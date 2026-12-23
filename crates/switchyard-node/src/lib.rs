// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Node bindings for routing algorithms and buffered JSON translation.

mod algorithm;
mod translation;

// The JS wrapper turns these prefixes into public Error codes.
fn error(code: &str, message: impl std::fmt::Display) -> napi::Error {
    napi::Error::from_reason(format!("{code}: {message}"))
}

fn routing_error(message: impl std::fmt::Display) -> napi::Error {
    error("ERR_ROUTING", message)
}

fn parse<T: serde::de::DeserializeOwned>(json: &str) -> napi::Result<T> {
    serde_json::from_str(json).map_err(|err| error("ERR_INVALID_REQUEST", err))
}
