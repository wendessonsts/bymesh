use crate::backend::{Backend, FrameExecutionError};
use crate::grpc;
use crate::session::{SessionError, SessionManager};
use axum::{
    Json, Router,
    body::Bytes,
    extract::{Path, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::{delete, get, post},
};
use bymesh_protocol::{
    ChatCompletionRequest, ErrorResponse, ExecutionFrame, HealthResponse, OpenSessionRequest,
    PROTOCOL_VERSION,
};
use std::{net::SocketAddr, sync::Arc, time::Instant};

#[derive(Clone)]
struct AppState {
    worker_id: String,
    model_id: Option<String>,
    backend: Backend,
    sessions: SessionManager,
    started: Instant,
}

pub async fn run(
    bind: SocketAddr,
    grpc_bind: SocketAddr,
    worker_id: String,
    model_id: Option<String>,
    backend: Backend,
    grpc_tls: Option<grpc::TlsFiles>,
) -> anyhow::Result<()> {
    let sessions = SessionManager::default();
    let started = Instant::now();
    let grpc_worker_id = worker_id.clone();
    let grpc_model_id = model_id.clone();
    let grpc_backend = backend.clone();
    let grpc_sessions = sessions.clone();
    let state = Arc::new(AppState {
        worker_id,
        model_id,
        backend,
        sessions,
        started,
    });
    let app = Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/internal/sessions", post(open_session))
        .route("/internal/sessions/{session_id}", delete(close_session))
        .route("/internal/execute", post(execute_frame))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(bind).await?;
    tracing::info!(address = %bind, "worker ready");
    let grpc = grpc::serve(
        grpc_bind,
        grpc_worker_id,
        grpc_model_id,
        grpc_backend,
        grpc_sessions,
        started,
        grpc_tls,
    );
    let http = async {
        axum::serve(listener, app)
            .await
            .map_err(anyhow::Error::from)
    };
    tokio::try_join!(http, grpc)?;
    Ok(())
}

async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    Json(HealthResponse {
        protocol_version: PROTOCOL_VERSION,
        worker_id: state.worker_id.clone(),
        status: state.backend.status().into(),
        model_id: state.model_id.clone(),
        uptime_seconds: state.started.elapsed().as_secs(),
    })
}

async fn models(State(state): State<Arc<AppState>>) -> Response {
    state.backend.models(state.model_id.as_deref()).await
}

async fn metrics(State(state): State<Arc<AppState>>) -> Response {
    let ready = i32::from(state.backend.status() == "ready");
    let loaded_shards = state.backend.loaded_shards();
    let body = format!(
        "# TYPE bymesh_worker_up gauge\nbymesh_worker_up 1\n# TYPE bymesh_backend_ready gauge\nbymesh_backend_ready {ready}\n# TYPE bymesh_worker_uptime_seconds gauge\nbymesh_worker_uptime_seconds {}\n# TYPE bymesh_worker_loaded_shards gauge\nbymesh_worker_loaded_shards {loaded_shards}\n",
        state.started.elapsed().as_secs()
    );
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/plain; version=0.0.4")
        .body(axum::body::Body::from(body))
        .expect("valid HTTP headers")
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(request): Json<ChatCompletionRequest>,
) -> Response {
    if request.messages.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse {
                error: "messages cannot be empty".into(),
            }),
        )
            .into_response();
    }
    state.backend.chat(request).await
}

async fn open_session(
    State(state): State<Arc<AppState>>,
    Json(request): Json<OpenSessionRequest>,
) -> Response {
    match state.sessions.open(request) {
        Ok(response) => Json(response).into_response(),
        Err(error) => frame_error(session_status(&error), error.to_string()),
    }
}

async fn close_session(
    State(state): State<Arc<AppState>>,
    Path(session_id): Path<uuid::Uuid>,
) -> StatusCode {
    if state.sessions.close(session_id) {
        state.backend.clear_session(session_id);
        StatusCode::NO_CONTENT
    } else {
        StatusCode::NOT_FOUND
    }
}

async fn execute_frame(State(state): State<Arc<AppState>>, body: Bytes) -> Response {
    let frame = match ExecutionFrame::decode(&body) {
        Ok(frame) => frame,
        Err(error) => return frame_error(StatusCode::BAD_REQUEST, error.to_string()),
    };
    let accepted = match state.sessions.accept(frame) {
        Ok(response) => response,
        Err(error) => return frame_error(session_status(&error), error.to_string()),
    };
    let response = match state.backend.execute_frame(accepted) {
        Ok(response) => response,
        Err(error) => {
            let status = match &error {
                FrameExecutionError::Unsupported => StatusCode::NOT_IMPLEMENTED,
                FrameExecutionError::Native(_) => StatusCode::BAD_REQUEST,
            };
            return frame_error(status, error.to_string());
        }
    };
    match response.encode() {
        Ok(body) => Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/octet-stream")
            .body(axum::body::Body::from(body))
            .expect("valid HTTP headers"),
        Err(error) => frame_error(StatusCode::INTERNAL_SERVER_ERROR, error.to_string()),
    }
}

fn session_status(error: &SessionError) -> StatusCode {
    match error {
        SessionError::NotFound => StatusCode::NOT_FOUND,
        SessionError::Sequence { .. } => StatusCode::CONFLICT,
        SessionError::Lock => StatusCode::INTERNAL_SERVER_ERROR,
        SessionError::Limit => StatusCode::TOO_MANY_REQUESTS,
    }
}

fn frame_error(status: StatusCode, message: String) -> Response {
    (status, Json(ErrorResponse { error: message })).into_response()
}
