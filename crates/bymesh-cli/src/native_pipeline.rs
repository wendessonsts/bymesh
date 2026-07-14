use crate::{commands::node_probe, draft::OllamaDraft, tunnel::SshTunnel};
use anyhow::{Context, Result, bail};
use axum::{
    body::Body,
    http::header,
    response::{IntoResponse, Response},
};
use bymesh_protocol::grpc::{
    CloseSessionRequest, FramePacket, OpenSessionRequest as GrpcOpenSessionRequest,
    RollbackSessionRequest, by_mesh_worker_client::ByMeshWorkerClient,
};
use bymesh_protocol::{
    ChatChoice, ChatCompletionRequest, ChatCompletionResponse, ChatMessage, ChatUsage,
    ExecutionFrame, FRAME_FLAG_LOGITS, FRAME_FLAG_TOKEN_IDS, FRAME_FLAG_TRANSFORMER, FrameSpec,
    LayerRange, ModelManifest, PlanKind, Tokenizer, Transport,
};
use serde_json::json;
use std::time::Instant;
use tonic::{Request, transport::Channel};
use uuid::Uuid;

struct Stage {
    range: LayerRange,
    channel: Channel,
}

pub(crate) struct DraftOptions {
    pub(crate) model: String,
    pub(crate) endpoint: String,
    pub(crate) tokens: usize,
}

pub(crate) struct NativePipeline {
    model_id: String,
    tokenizer: Tokenizer,
    stages: Vec<Stage>,
    _tunnels: Vec<SshTunnel>,
    vocab_size: usize,
    draft: Option<OllamaDraft>,
    draft_tokens: usize,
}

impl NativePipeline {
    pub(crate) async fn build(
        manifest: &ModelManifest,
        model_id: &str,
        local_grpc_endpoint: &str,
        rpc_ids: &[String],
        nodes: &[bymesh_protocol::NodeRecord],
        draft_options: Option<DraftOptions>,
    ) -> Result<Self> {
        let tokenizer_data = manifest
            .tokenizer
            .as_ref()
            .context("model has no preserved GGUF tokenizer")?;
        let tokenizer = Tokenizer::new(tokenizer_data)?;
        let config = manifest
            .transformer_config
            .as_ref()
            .context("model has no Transformer configuration")?;
        let selected = nodes
            .iter()
            .filter(|node| rpc_ids.iter().any(|id| id == &node.id))
            .cloned()
            .collect::<Vec<_>>();
        let (local_range, assignments) = if rpc_ids.is_empty() {
            (
                LayerRange {
                    first: 0,
                    last: config.layers.saturating_sub(1),
                },
                Vec::new(),
            )
        } else {
            let plans = bymesh_edge::planner::plan(
                manifest,
                &bymesh_edge::discover_local_hardware(),
                &selected,
            )?;
            let plan = plans
                .iter()
                .find(|plan| {
                    matches!(
                        plan.kind,
                        PlanKind::DistributedPipeline | PlanKind::LayerSplit
                    )
                })
                .context("no viable distributed native plan for the selected nodes")?;
            let local_range = plan
                .local_layers
                .clone()
                .context("native plan has no local stage")?;
            if plan.assignments.len() != rpc_ids.len() {
                bail!(
                    "the plan requires {} VPSs, but {} were provided",
                    plan.assignments.len(),
                    rpc_ids.len()
                );
            }
            (local_range, plan.assignments.clone())
        };
        let local_channel = Channel::from_shared(local_grpc_endpoint.to_owned())?
            .connect()
            .await
            .context("native local gRPC Worker unavailable")?;
        let mut stages = vec![Stage {
            range: local_range,
            channel: local_channel,
        }];
        let mut tunnels = Vec::new();
        for (assignment, node_id) in assignments.iter().zip(rpc_ids) {
            if &assignment.node_id != node_id {
                bail!(
                    "node order differs from the plan: expected {}, received {}",
                    assignment.node_id,
                    node_id
                );
            }
            let node = nodes
                .iter()
                .find(|node| &node.id == node_id)
                .with_context(|| format!("node not found in the plan: {node_id}"))?;
            let tunnel = if node.address.transport == Transport::SshTunnel {
                Some(SshTunnel::connect(node).await?)
            } else {
                None
            };
            let endpoint = match tunnel.as_ref() {
                Some(tunnel) => tunnel.grpc_endpoint(),
                None => node_probe::direct_grpc_endpoint(
                    &node.address.endpoint,
                    node.address.grpc_endpoint.as_deref(),
                )?,
            };
            let channel = node_probe::connect_grpc(node, endpoint).await?;
            if let Some(tunnel) = tunnel {
                tunnels.push(tunnel);
            }
            stages.push(Stage {
                range: assignment.layers.clone(),
                channel,
            });
        }
        let draft_tokens = draft_options
            .as_ref()
            .map(|options| options.tokens.clamp(2, 32))
            .unwrap_or(8);
        let draft = draft_options
            .map(|options| OllamaDraft::new(&options.endpoint, &options.model))
            .transpose()?;
        Ok(Self {
            model_id: model_id.into(),
            tokenizer,
            stages,
            _tunnels: tunnels,
            vocab_size: config.vocab_size as usize,
            draft,
            draft_tokens,
        })
    }

    pub(crate) async fn chat(&self, request: ChatCompletionRequest) -> Response {
        if request.messages.is_empty() {
            return error_response("messages cannot be empty");
        }
        let started = Instant::now();
        match self.generate(&request).await {
            Ok(generated) => {
                tracing::info!(model = %self.model_id, elapsed_ms = started.elapsed().as_secs_f64() * 1000.0, "distributed native chat completed");
                let response = ChatCompletionResponse {
                    id: format!("chatcmpl-{}", Uuid::new_v4()),
                    object: "chat.completion".into(),
                    model: self.model_id.clone(),
                    choices: vec![ChatChoice {
                        index: 0,
                        message: ChatMessage {
                            role: "assistant".into(),
                            content: generated.content.clone(),
                        },
                        finish_reason: "stop".into(),
                    }],
                    usage: Some(ChatUsage {
                        prompt_tokens: generated.prompt_tokens as u32,
                        completion_tokens: generated.completion_tokens as u32,
                        total_tokens: (generated.prompt_tokens + generated.completion_tokens)
                            as u32,
                    }),
                };
                if request.stream {
                    let chunk = json!({
                        "id": response.id,
                        "object": "chat.completion.chunk",
                        "model": response.model,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": generated.content}, "finish_reason": "stop"}]
                    });
                    Response::builder()
                        .status(200)
                        .header(header::CONTENT_TYPE, "text/event-stream")
                        .body(Body::from(format!("data: {chunk}\n\ndata: [DONE]\n\n")))
                        .expect("valid SSE headers")
                } else {
                    axum::Json(response).into_response()
                }
            }
            Err(error) => error_response(&error.to_string()),
        }
    }

    async fn generate(&self, request: &ChatCompletionRequest) -> Result<GeneratedText> {
        let prompt = prompt_for(request, &self.tokenizer);
        let prompt_tokens = self.tokenizer.encode(&prompt, true);
        if prompt_tokens.is_empty() {
            bail!("tokenizer produced an empty prompt");
        }
        let mut session_ids = self.open_sessions(&request.model).await?;
        let result = self
            .generate_with_sessions(request, &mut session_ids, &prompt_tokens)
            .await;
        self.close_sessions(&session_ids).await;
        result.map(|(content, completion_tokens)| GeneratedText {
            content,
            prompt_tokens: prompt_tokens.len(),
            completion_tokens,
        })
    }

    async fn close_sessions(&self, session_ids: &[Uuid]) {
        for (stage, session_id) in self.stages.iter().zip(session_ids) {
            let mut client = ByMeshWorkerClient::new(stage.channel.clone());
            let _ = client
                .close_session(Request::new(CloseSessionRequest {
                    session_id: session_id.to_string(),
                }))
                .await;
        }
    }

    async fn open_sessions(&self, model_id: &str) -> Result<Vec<Uuid>> {
        let mut sessions = Vec::with_capacity(self.stages.len());
        for stage in &self.stages {
            let mut client = ByMeshWorkerClient::new(stage.channel.clone());
            let session = client
                .open_session(Request::new(GrpcOpenSessionRequest {
                    model_id: model_id.into(),
                }))
                .await?
                .into_inner();
            sessions.push(session.session_id.parse()?);
        }
        Ok(sessions)
    }

    async fn generate_with_sessions(
        &self,
        request: &ChatCompletionRequest,
        sessions: &mut Vec<Uuid>,
        prompt_tokens: &[u32],
    ) -> Result<(String, usize)> {
        let max_tokens = request.max_tokens.unwrap_or(128).clamp(1, 4096) as usize;
        let temperature = request.temperature.unwrap_or(0.0).max(0.0);
        let top_p = request.top_p.unwrap_or(1.0).clamp(0.01, 1.0);
        let prompt = prompt_for(request, &self.tokenizer);
        let mut sequence = 1;
        let mut history = prompt_tokens.to_vec();
        let mut logits = self
            .execute_with_recovery(&request.model, sessions, sequence, &history, &history)
            .await?;
        sequence += 1;
        let mut output = String::new();
        let mut completion_tokens = 0;

        let mut draft_active = self.draft.is_some() && temperature <= f32::EPSILON;
        while draft_active && completion_tokens < max_tokens {
            let draft = self.draft.as_ref().expect("active draft has a provider");
            let proposal_text = match draft
                .propose(&format!("{prompt}{output}"), self.draft_tokens)
                .await
            {
                Ok(text) => text,
                Err(error) => {
                    tracing::warn!(%error, model = %draft.model, "draft unavailable; continuing without speculative decoding");
                    draft_active = false;
                    continue;
                }
            };
            let candidate = self
                .tokenizer
                .encode(&proposal_text, false)
                .into_iter()
                .take(self.draft_tokens)
                .collect::<Vec<_>>();
            if candidate.is_empty() {
                draft_active = false;
                continue;
            }

            let base_length = history.len();
            let batch_logits = self
                .execute_with_recovery(&request.model, sessions, sequence, &candidate, &history)
                .await?;
            if batch_logits.len() != candidate.len() * self.vocab_size {
                bail!("draft verification returned incomplete logits");
            }

            let mut accepted = 0;
            let mut correction = None;
            let mut candidate_eos = false;
            for (index, token) in candidate.iter().enumerate() {
                let predicted = if index == 0 {
                    last_row(&logits, self.vocab_size)
                } else {
                    logits_row(&batch_logits, self.vocab_size, index - 1)
                };
                let expected = sample(predicted, 0.0, 1.0);
                if expected != *token {
                    correction = Some(expected);
                    break;
                }
                accepted += 1;
                if Some(*token) == self.tokenizer.eos() {
                    candidate_eos = true;
                    break;
                }
            }

            if let Err(error) = self
                .rollback_sessions(sessions, sequence, base_length + accepted)
                .await
            {
                tracing::warn!(%error, "speculative rollback unavailable; rebuilding sessions");
                logits = self
                    .rebuild_sessions(&request.model, sessions, &history)
                    .await?;
                sequence = 2;
                draft_active = false;
                continue;
            }
            history.extend_from_slice(&candidate[..accepted]);
            for token in candidate.iter().take(accepted) {
                if Some(*token) == self.tokenizer.eos() {
                    break;
                }
                output.push_str(&self.tokenizer.decode_token(*token));
                completion_tokens += 1;
                if completion_tokens >= max_tokens {
                    break;
                }
            }
            if candidate_eos || completion_tokens >= max_tokens {
                break;
            }

            if let Some(token) = correction {
                if Some(token) == self.tokenizer.eos() {
                    break;
                }
                let next_logits = self
                    .execute_with_recovery(
                        &request.model,
                        sessions,
                        sequence + 1,
                        &[token],
                        &history,
                    )
                    .await?;
                output.push_str(&self.tokenizer.decode_token(token));
                history.push(token);
                completion_tokens += 1;
                logits = next_logits;
                sequence += 2;
                continue;
            }

            let bonus = sample(last_row(&batch_logits, self.vocab_size), 0.0, 1.0);
            if Some(bonus) == self.tokenizer.eos() {
                break;
            }
            let next_logits = self
                .execute_with_recovery(&request.model, sessions, sequence + 1, &[bonus], &history)
                .await?;
            output.push_str(&self.tokenizer.decode_token(bonus));
            history.push(bonus);
            completion_tokens += 1;
            logits = next_logits;
            sequence += 2;
        }

        for _ in 0..max_tokens {
            if completion_tokens >= max_tokens {
                break;
            }
            let token = sample(last_row(&logits, self.vocab_size), temperature, top_p);
            if Some(token) == self.tokenizer.eos() {
                break;
            }
            completion_tokens += 1;
            output.push_str(&self.tokenizer.decode_token(token));
            history.push(token);
            sequence += 1;
            logits = self
                .execute_with_recovery(&request.model, sessions, sequence, &[token], &history)
                .await?;
            sequence += 1;
        }
        Ok((output, completion_tokens))
    }

    async fn rollback_sessions(
        &self,
        sessions: &[Uuid],
        last_sequence: u64,
        kv_length: usize,
    ) -> Result<()> {
        for (index, (stage, session_id)) in self.stages.iter().zip(sessions).enumerate() {
            let mut client = ByMeshWorkerClient::new(stage.channel.clone());
            client
                .rollback_session(Request::new(RollbackSessionRequest {
                    session_id: session_id.to_string(),
                    last_sequence,
                    kv_length: kv_length as u64,
                }))
                .await
                .with_context(|| {
                    format!(
                        "failed to roll back the KV cache at stage {index} (layers {}–{})",
                        stage.range.first, stage.range.last
                    )
                })?;
        }
        Ok(())
    }

    async fn execute_with_recovery(
        &self,
        model_id: &str,
        sessions: &mut Vec<Uuid>,
        sequence: u64,
        token_ids: &[u32],
        history: &[u32],
    ) -> Result<Vec<f32>> {
        match self.execute_token(sessions, sequence, token_ids).await {
            Ok(logits) => Ok(logits),
            Err(error) => {
                tracing::warn!(%error, sequence, "native pipeline failed; rebuilding KV cache");
                let replacement = self.open_sessions(model_id).await?;
                match self.execute_token(&replacement, 1, history).await {
                    Ok(logits) => {
                        self.close_sessions(sessions).await;
                        *sessions = replacement;
                        Ok(logits)
                    }
                    Err(replay_error) => {
                        self.close_sessions(&replacement).await;
                        Err(error.context(format!(
                            "KV cache reconstruction also failed: {replay_error}"
                        )))
                    }
                }
            }
        }
    }

    async fn rebuild_sessions(
        &self,
        model_id: &str,
        sessions: &mut Vec<Uuid>,
        history: &[u32],
    ) -> Result<Vec<f32>> {
        let replacement = self.open_sessions(model_id).await?;
        match self.execute_token(&replacement, 1, history).await {
            Ok(logits) => {
                self.close_sessions(sessions).await;
                *sessions = replacement;
                Ok(logits)
            }
            Err(error) => {
                self.close_sessions(&replacement).await;
                Err(error).context("could not rebuild sessions after rollback")
            }
        }
    }

    async fn execute_token(
        &self,
        sessions: &[Uuid],
        sequence: u64,
        token_ids: &[u32],
    ) -> Result<Vec<f32>> {
        let mut payload = token_ids
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect::<Vec<_>>();
        let mut dtype = "TOKEN_IDS";
        let mut rows = token_ids.len() as u32;
        let mut cols = 1;
        for (index, stage) in self.stages.iter().enumerate() {
            let is_first = index == 0;
            let is_last = index + 1 == self.stages.len();
            let flags = FRAME_FLAG_TRANSFORMER
                | if is_first { FRAME_FLAG_TOKEN_IDS } else { 0 }
                | if is_last { FRAME_FLAG_LOGITS } else { 0 };
            let frame = ExecutionFrame::new(
                FrameSpec {
                    session_id: sessions[index],
                    sequence,
                    first_layer: stage.range.first,
                    last_layer: stage.range.last,
                    rows,
                    cols,
                    dtype: dtype.into(),
                    flags,
                },
                payload,
            );
            let mut client = ByMeshWorkerClient::new(stage.channel.clone());
            let mut responses = client
                .execute(Request::new(tokio_stream::iter([FramePacket {
                    data: frame.encode()?,
                }])))
                .await?
                .into_inner();
            let response = responses
                .message()
                .await?
                .context("Worker ended the native stage without responding")?;
            let decoded = ExecutionFrame::decode(&response.data)?;
            payload = decoded.payload;
            dtype = "FP32";
            rows = decoded.rows;
            cols = decoded.cols;
        }
        if dtype != "FP32" || cols != self.vocab_size as u32 {
            bail!("last native stage did not return valid logits");
        }
        Ok(payload
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("logit has four bytes")))
            .collect())
    }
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

fn last_row(logits: &[f32], vocabulary: usize) -> &[f32] {
    &logits[logits.len().saturating_sub(vocabulary)..]
}

fn logits_row(logits: &[f32], vocabulary: usize, row: usize) -> &[f32] {
    let start = row * vocabulary;
    &logits[start..start + vocabulary]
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
    let mut cumulative = 0.0;
    let mut nucleus = Vec::new();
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
