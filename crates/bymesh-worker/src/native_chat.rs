use crate::transformer::Executor;
use axum::{
    body::Body,
    http::header,
    response::{IntoResponse, Response},
};
use bymesh_protocol::{
    ChatChoice, ChatCompletionRequest, ChatCompletionResponse, ChatMessage, ChatUsage, Tokenizer,
};
use bytes::Bytes;
use serde_json::json;
use std::{convert::Infallible, sync::Arc};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use uuid::Uuid;

pub(crate) struct NativeChatBackend {
    pub(crate) executor: Arc<Executor>,
    pub(crate) tokenizer: Arc<Tokenizer>,
    pub(crate) model_id: String,
}

impl NativeChatBackend {
    pub(crate) async fn chat(&self, request: ChatCompletionRequest) -> Response {
        if request.messages.is_empty() {
            return error_response("messages cannot be empty");
        }
        if request.stream {
            return self.stream(request);
        }
        let backend = Arc::new(self.clone_backend());
        let worker = backend.clone();
        match tokio::task::spawn_blocking(move || generate(&worker, &request, |_| Ok(()))).await {
            Ok(Ok(generated)) => axum::Json(ChatCompletionResponse {
                id: format!("chatcmpl-{}", Uuid::new_v4()),
                object: "chat.completion".into(),
                model: backend.model_id.clone(),
                choices: vec![ChatChoice {
                    index: 0,
                    message: ChatMessage {
                        role: "assistant".into(),
                        content: generated.content,
                    },
                    finish_reason: "stop".into(),
                }],
                usage: Some(ChatUsage {
                    prompt_tokens: generated.prompt_tokens as u32,
                    completion_tokens: generated.completion_tokens as u32,
                    total_tokens: (generated.prompt_tokens + generated.completion_tokens) as u32,
                }),
            })
            .into_response(),
            Ok(Err(error)) => error_response(&error),
            Err(error) => error_response(&format!("native executor failed: {error}")),
        }
    }

    fn stream(&self, request: ChatCompletionRequest) -> Response {
        let backend = Arc::new(self.clone_backend());
        let id = format!("chatcmpl-{}", Uuid::new_v4());
        let model = backend.model_id.clone();
        let (sender, receiver) = mpsc::channel::<Result<Bytes, Infallible>>(16);
        tokio::task::spawn_blocking(move || {
            let first = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
            });
            let _ = sender.blocking_send(Ok(Bytes::from(format!("data: {first}\n\n"))));
            let result = generate(&backend, &request, |text| {
                let chunk = json!({
                    "id": id,
                    "object": "chat.completion.chunk",
                    "model": backend.model_id,
                    "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": null}]
                });
                let _ = sender.blocking_send(Ok(Bytes::from(format!("data: {chunk}\n\n"))));
                Ok(())
            });
            if let Err(error) = result {
                let chunk = json!({"error": error});
                let _ = sender.blocking_send(Ok(Bytes::from(format!("data: {chunk}\n\n"))));
            }
            let done = json!({
                "id": id,
                "object": "chat.completion.chunk",
                "model": backend.model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
            });
            let _ =
                sender.blocking_send(Ok(Bytes::from(format!("data: {done}\n\ndata: [DONE]\n\n"))));
        });
        Response::builder()
            .status(200)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .header(header::CACHE_CONTROL, "no-cache")
            .body(Body::from_stream(ReceiverStream::new(receiver)))
            .expect("valid SSE headers")
    }

    fn clone_backend(&self) -> NativeChatBackend {
        NativeChatBackend {
            executor: self.executor.clone(),
            tokenizer: self.tokenizer.clone(),
            model_id: self.model_id.clone(),
        }
    }
}

fn generate(
    backend: &NativeChatBackend,
    request: &ChatCompletionRequest,
    mut on_token: impl FnMut(&str) -> Result<(), Infallible>,
) -> Result<GeneratedText, String> {
    let prompt = prompt_for(request, &backend.tokenizer);
    let prompt_tokens = backend.tokenizer.encode(&prompt, true);
    if prompt_tokens.is_empty() {
        return Err("tokenizer produced an empty prompt".into());
    }
    let session_id = Uuid::new_v4();
    let max_tokens = request.max_tokens.unwrap_or(128).clamp(1, 4096) as usize;
    let temperature = request.temperature.unwrap_or(0.0).max(0.0);
    let top_p = request.top_p.unwrap_or(1.0).clamp(0.01, 1.0);
    let result = (|| {
        let mut logits = backend
            .executor
            .generate_logits(session_id, &prompt_tokens)
            .map_err(|error| error.to_string())?;
        let vocabulary = backend.executor.vocab_size();
        let mut output = String::new();
        let mut completion_tokens = 0;
        for _ in 0..max_tokens {
            let last = &logits[logits.len().saturating_sub(vocabulary)..];
            let token = sample(last, temperature, top_p);
            if Some(token) == backend.tokenizer.eos() {
                break;
            }
            completion_tokens += 1;
            let text = backend.tokenizer.decode_token(token);
            if !text.is_empty() {
                on_token(&text).map_err(|_| "stream encerrado pelo cliente".to_owned())?;
                output.push_str(&text);
            }
            logits = backend
                .executor
                .generate_logits(session_id, &[token])
                .map_err(|error| error.to_string())?;
        }
        Ok(GeneratedText {
            content: output,
            prompt_tokens: prompt_tokens.len(),
            completion_tokens,
        })
    })();
    let _ = backend.executor.clear_session(session_id);
    result
}

struct GeneratedText {
    content: String,
    prompt_tokens: usize,
    completion_tokens: usize,
}

fn prompt_for(request: &ChatCompletionRequest, tokenizer: &Tokenizer) -> String {
    if tokenizer.has_token("<|im_start|>") && tokenizer.has_token("<|im_end|>") {
        let mut prompt = String::new();
        for message in &request.messages {
            prompt.push_str("<|im_start|>");
            prompt.push_str(&message.role);
            prompt.push('\n');
            prompt.push_str(&message.content);
            prompt.push_str("<|im_end|>\n");
        }
        prompt.push_str("<|im_start|>assistant\n");
        prompt
    } else {
        request
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n"
    }
}

fn sample(logits: &[f32], temperature: f32, top_p: f32) -> u32 {
    if temperature <= f32::EPSILON {
        return logits
            .iter()
            .enumerate()
            .max_by(|(_, left), (_, right)| {
                left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(index, _)| index as u32)
            .unwrap_or_default();
    }
    let maximum = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probabilities = logits
        .iter()
        .enumerate()
        .map(|(index, value)| (index as u32, ((*value - maximum) / temperature).exp()))
        .collect::<Vec<_>>();
    let total = probabilities.iter().map(|(_, value)| *value).sum::<f32>();
    for (_, value) in &mut probabilities {
        *value /= total.max(f32::EPSILON);
    }
    probabilities.sort_by(|left, right| {
        right
            .1
            .partial_cmp(&left.1)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut nucleus = Vec::new();
    let mut cumulative = 0.0;
    for candidate in probabilities {
        cumulative += candidate.1;
        nucleus.push(candidate);
        if cumulative >= top_p {
            break;
        }
    }
    let total = nucleus
        .iter()
        .map(|(_, probability)| *probability)
        .sum::<f32>();
    let random = u64::from_le_bytes(
        Uuid::new_v4().as_bytes()[..8]
            .try_into()
            .expect("UUID has eight leading bytes"),
    ) as f32
        / u64::MAX as f32;
    let target = random * total;
    let mut accumulated = 0.0;
    for (token, probability) in nucleus {
        accumulated += probability;
        if accumulated >= target {
            return token;
        }
    }
    0
}

fn error_response(message: &str) -> Response {
    (
        axum::http::StatusCode::BAD_GATEWAY,
        axum::Json(json!({"error": message})),
    )
        .into_response()
}
