use crate::{
    engine::{self, EngineProcess},
    native,
    native_chat::NativeChatBackend,
    transformer::Executor as TransformerExecutor,
};
use axum::{
    Json,
    body::Body,
    http::{HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use bymesh_protocol::{
    ChatChoice, ChatCompletionRequest, ChatCompletionResponse, ChatMessage, ErrorResponse,
    ExecutionFrame, ShardStore, Tokenizer,
};
use chrono::Utc;
use serde_json::json;
use std::sync::Arc;
use thiserror::Error;
use uuid::Uuid;

const MAX_BACKEND_REQUEST_BYTES: usize = 8 * 1024 * 1024;

#[derive(Clone)]
pub(crate) enum Backend {
    OpenAi(Arc<OpenAiBackend>),
    Native(Arc<NativeChatBackend>),
    ShardOnly(Arc<ShardOnlyBackend>),
    Mock,
    Unconfigured,
}

#[derive(Debug, Error)]
pub(crate) enum FrameExecutionError {
    #[error("backend does not provide native activation execution yet")]
    Unsupported,
    #[error(transparent)]
    Native(#[from] native::NativeFrameError),
}

pub(crate) struct OpenAiBackend {
    client: reqwest::Client,
    base_url: String,
    _process: Option<Arc<EngineProcess>>,
    shards: Option<Arc<ShardStore>>,
    transformer: Option<Arc<TransformerExecutor>>,
}

pub(crate) struct ShardOnlyBackend {
    pub store: Arc<ShardStore>,
    pub transformer: Option<Arc<TransformerExecutor>>,
}

pub(crate) struct BackendConfig {
    pub model_id: Option<String>,
    pub url: Option<String>,
    pub model_path: Option<std::path::PathBuf>,
    pub engine_bin: String,
    pub draft_model_path: Option<std::path::PathBuf>,
    pub draft_tokens: u32,
    pub rpc_endpoint: Option<String>,
    pub tensor_split: Option<String>,
    pub context_length: u32,
    pub shard_dir: Option<std::path::PathBuf>,
    pub shard_range: Option<(u32, u32)>,
    pub native_final: bool,
    pub mock: bool,
}

impl Backend {
    pub(crate) async fn new(config: BackendConfig) -> anyhow::Result<Self> {
        let shards = config
            .shard_dir
            .as_deref()
            .map(|path| match config.shard_range {
                Some((first, last)) => {
                    let mut globals = Vec::new();
                    if first == 0 || config.native_final {
                        globals.push("token_embd.weight");
                    }
                    if config.native_final {
                        globals.extend(["output_norm.weight", "output.weight"]);
                    }
                    ShardStore::load_layer_range(path, first, last, &globals)
                        .map_err(anyhow::Error::from)
                }
                None => ShardStore::load(path).map_err(anyhow::Error::from),
            })
            .transpose()
            .map_err(|error| anyhow::anyhow!("failed to load .bysh: {error}"))?
            .map(Arc::new);
        let transformer = shards
            .as_ref()
            .and_then(|store| TransformerExecutor::new((**store).clone()).ok())
            .map(Arc::new);
        let native = match (&shards, config.model_id.clone()) {
            (Some(store), Some(model_id))
                if config.shard_range.is_none() && store.manifest.tokenizer.is_some() =>
            {
                let executor = transformer
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("Transformer configuration is missing"))?;
                let tokenizer = Tokenizer::new(
                    store
                        .manifest
                        .tokenizer
                        .as_ref()
                        .expect("tokenizer checked above"),
                )
                .map_err(|error| anyhow::anyhow!("invalid native tokenizer: {error}"))?;
                Some(Arc::new(NativeChatBackend {
                    executor,
                    tokenizer: Arc::new(tokenizer),
                    model_id,
                }))
            }
            _ => None,
        };
        if config.mock {
            return Ok(Self::Mock);
        }
        let (base_url, process) = if let Some(url) = config.url {
            (url, None)
        } else if let Some(model_path) = config.model_path {
            engine::spawn(
                &config.engine_bin,
                &model_path,
                config.draft_model_path.as_deref(),
                config.draft_tokens,
                config.rpc_endpoint.as_deref(),
                config.tensor_split.as_deref(),
                config.context_length,
            )
            .await?
        } else {
            return Ok(match shards {
                Some(store) => native.map(Self::Native).unwrap_or_else(|| {
                    Self::ShardOnly(Arc::new(ShardOnlyBackend { store, transformer }))
                }),
                None => Self::Unconfigured,
            });
        };
        let base_url = base_url.trim_end_matches('/').to_owned();
        reqwest::Url::parse(&base_url)
            .map_err(|error| anyhow::anyhow!("invalid backend URL: {error}"))?;
        Ok(Self::OpenAi(Arc::new(OpenAiBackend {
            client: reqwest::Client::new(),
            base_url,
            _process: process,
            shards,
            transformer,
        })))
    }

    pub(crate) fn status(&self) -> &'static str {
        match self {
            Self::Unconfigured => "backend_unconfigured",
            Self::Native(_) => "native_ready",
            Self::ShardOnly(_) => "shards_loaded",
            Self::OpenAi(_) | Self::Mock => "ready",
        }
    }

    pub(crate) fn loaded_shards(&self) -> usize {
        match self {
            Self::OpenAi(backend) => backend
                .shards
                .as_ref()
                .map(|store| store.shards.len())
                .unwrap_or_default(),
            Self::ShardOnly(backend) => backend.store.shards.len(),
            Self::Native(_) => 0,
            Self::Mock | Self::Unconfigured => 0,
        }
    }

    pub(crate) async fn models(&self, model_id: Option<&str>) -> Response {
        match self {
            Self::OpenAi(backend) => backend.forward(reqwest::Method::GET, "/v1/models", Body::empty()).await,
            Self::Native(backend) => Json(json!({
                "object": "list",
                "data": [{"id": backend.model_id, "object": "model", "owned_by": "bymesh-native"}]
            })).into_response(),
            Self::Mock => Json(json!({
                "object": "list",
                "data": [{"id": model_id.unwrap_or("bymesh-mock"), "object": "model", "owned_by": "bymesh"}]
            })).into_response(),
            Self::ShardOnly(_) => api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "loaded .bysh container has no inference engine configured",
            ),
            Self::Unconfigured => api_error(StatusCode::SERVICE_UNAVAILABLE, "inference backend is not configured"),
        }
    }

    pub(crate) async fn chat(&self, request: ChatCompletionRequest) -> Response {
        match self {
            Self::OpenAi(backend) => match serde_json::to_vec(&request) {
                Ok(body) => {
                    backend
                        .forward(
                            reqwest::Method::POST,
                            "/v1/chat/completions",
                            Body::from(body),
                        )
                        .await
                }
                Err(error) => api_error(StatusCode::INTERNAL_SERVER_ERROR, &error.to_string()),
            },
            Self::Mock => mock_chat(request),
            Self::Native(backend) => backend.chat(request).await,
            Self::ShardOnly(_) => api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "loaded .bysh container has no inference engine configured",
            ),
            Self::Unconfigured => api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "inference backend is not configured",
            ),
        }
    }

    pub(crate) fn execute_frame(
        &self,
        frame: ExecutionFrame,
    ) -> Result<ExecutionFrame, FrameExecutionError> {
        match self {
            Self::Mock => Ok(frame),
            Self::Native(backend) => {
                native::execute_transformer(&backend.executor, frame).map_err(Into::into)
            }
            Self::ShardOnly(backend) => {
                execute_with_transformer(&backend.store, backend.transformer.as_deref(), frame)
            }
            Self::OpenAi(backend) => backend
                .shards
                .as_ref()
                .map(|store| execute_with_transformer(store, backend.transformer.as_deref(), frame))
                .unwrap_or(Err(FrameExecutionError::Unsupported)),
            Self::Unconfigured => Err(FrameExecutionError::Unsupported),
        }
    }

    pub(crate) fn clear_session(&self, session_id: Uuid) {
        let transformer = match self {
            Self::ShardOnly(backend) => backend.transformer.as_deref(),
            Self::OpenAi(backend) => backend.transformer.as_deref(),
            Self::Native(backend) => Some(backend.executor.as_ref()),
            Self::Mock | Self::Unconfigured => None,
        };
        if let Some(transformer) = transformer
            && let Err(error) = transformer.clear_session(session_id)
        {
            tracing::warn!(%error, %session_id, "could not clear native KV cache");
        }
    }

    pub(crate) fn rollback_session(
        &self,
        session_id: Uuid,
        kv_length: usize,
    ) -> Result<(), String> {
        let transformer = match self {
            Self::ShardOnly(backend) => backend.transformer.as_deref(),
            Self::OpenAi(backend) => backend.transformer.as_deref(),
            Self::Native(backend) => Some(backend.executor.as_ref()),
            Self::Mock | Self::Unconfigured => None,
        };
        transformer
            .ok_or_else(|| "backend has no native KV cache".to_owned())?
            .rollback_session(session_id, kv_length)
            .map_err(|error| error.to_string())
    }
}

fn execute_with_transformer(
    store: &ShardStore,
    transformer: Option<&TransformerExecutor>,
    frame: ExecutionFrame,
) -> Result<ExecutionFrame, FrameExecutionError> {
    if frame.flags & bymesh_protocol::FRAME_FLAG_TRANSFORMER != 0 {
        return transformer
            .ok_or(FrameExecutionError::Unsupported)
            .and_then(|executor| native::execute_transformer(executor, frame).map_err(Into::into));
    }
    native::execute(store, frame).map_err(Into::into)
}

impl OpenAiBackend {
    async fn forward(&self, method: reqwest::Method, path: &str, body: Body) -> Response {
        let body = match axum::body::to_bytes(body, MAX_BACKEND_REQUEST_BYTES).await {
            Ok(body) => body,
            Err(error) => return api_error(StatusCode::BAD_REQUEST, &error.to_string()),
        };
        match self
            .client
            .request(method, format!("{}{path}", self.base_url))
            .body(body)
            .send()
            .await
        {
            Ok(response) => {
                let status = response.status();
                let content_type = response
                    .headers()
                    .get(header::CONTENT_TYPE)
                    .cloned()
                    .unwrap_or_else(|| HeaderValue::from_static("application/json"));
                Response::builder()
                    .status(status)
                    .header(header::CONTENT_TYPE, content_type)
                    .body(Body::from_stream(response.bytes_stream()))
                    .expect("valid HTTP headers")
            }
            Err(error) => api_error(
                StatusCode::BAD_GATEWAY,
                &format!("backend unavailable: {error}"),
            ),
        }
    }
}

fn mock_chat(request: ChatCompletionRequest) -> Response {
    let prompt = request
        .messages
        .last()
        .map(|message| message.content.as_str())
        .unwrap_or_default();
    let content = format!("ByMesh mock worker received: {prompt}");
    let response = ChatCompletionResponse {
        id: format!("chatcmpl-{}", Uuid::new_v4()),
        object: "chat.completion".into(),
        model: request.model,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessage {
                role: "assistant".into(),
                content: content.clone(),
            },
            finish_reason: "stop".into(),
        }],
        usage: None,
    };
    if request.stream {
        let chunk = json!({"id": response.id, "object": "chat.completion.chunk", "created": Utc::now().timestamp(), "model": response.model, "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": "stop"}]});
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream")
            .body(Body::from(format!("data: {chunk}\n\ndata: [DONE]\n\n")))
            .expect("valid HTTP headers");
    }
    Json(response).into_response()
}

fn api_error(status: StatusCode, message: &str) -> Response {
    (
        status,
        Json(ErrorResponse {
            error: message.into(),
        }),
    )
        .into_response()
}
