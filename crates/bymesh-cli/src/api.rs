use crate::native_pipeline::NativePipeline;
use axum::{
    Router,
    body::Bytes,
    extract::State,
    http::{HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
    routing::{any, get},
};
use bymesh_protocol::ErrorResponse;
use std::sync::Arc;

#[derive(Clone)]
pub struct ProxyState {
    client: reqwest::Client,
    upstream: String,
}

pub async fn serve(bind: std::net::SocketAddr, upstream: String) -> anyhow::Result<()> {
    let state = Arc::new(ProxyState {
        client: reqwest::Client::new(),
        upstream: upstream.trim_end_matches('/').to_owned(),
    });
    let app = Router::new()
        .route("/health", get(health))
        .route("/metrics", get(proxy_metrics))
        .route("/v1/models", get(proxy_models))
        .route("/v1/chat/completions", any(proxy_chat))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(bind).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

pub async fn serve_native(
    bind: std::net::SocketAddr,
    pipeline: NativePipeline,
) -> anyhow::Result<()> {
    let state = Arc::new(pipeline);
    let app = Router::new()
        .route("/health", get(native_health))
        .route("/v1/models", get(native_models))
        .route("/v1/chat/completions", any(native_chat))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(bind).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

async fn native_health() -> impl IntoResponse {
    (StatusCode::OK, "native-pipeline-ready")
}

async fn native_models() -> impl IntoResponse {
    axum::Json(serde_json::json!({
        "object": "list",
        "data": [{"id": "bymesh-native-pipeline", "object": "model", "owned_by": "bymesh-native"}]
    }))
}

async fn native_chat(State(pipeline): State<Arc<NativePipeline>>, body: Bytes) -> Response {
    match serde_json::from_slice(&body) {
        Ok(request) => pipeline.chat(request).await,
        Err(error) => error_response(StatusCode::BAD_REQUEST, &error.to_string()),
    }
}

async fn health() -> impl IntoResponse {
    (StatusCode::OK, "ok")
}

async fn proxy_models(State(state): State<Arc<ProxyState>>) -> Response {
    forward(&state, reqwest::Method::GET, "/v1/models", Bytes::new()).await
}

async fn proxy_metrics(State(state): State<Arc<ProxyState>>) -> Response {
    forward(&state, reqwest::Method::GET, "/metrics", Bytes::new()).await
}

async fn proxy_chat(State(state): State<Arc<ProxyState>>, body: Bytes) -> Response {
    forward(&state, reqwest::Method::POST, "/v1/chat/completions", body).await
}

async fn forward(state: &ProxyState, method: reqwest::Method, path: &str, body: Bytes) -> Response {
    let result = state
        .client
        .request(method, format!("{}{path}", state.upstream))
        .header(header::CONTENT_TYPE, "application/json")
        .body(body)
        .send()
        .await;
    match result {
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
                .body(axum::body::Body::from_stream(response.bytes_stream()))
                .expect("valid HTTP headers")
        }
        Err(error) => error_response(
            StatusCode::BAD_GATEWAY,
            &format!("worker unavailable: {error}"),
        ),
    }
}

fn error_response(status: StatusCode, message: &str) -> Response {
    (
        status,
        axum::Json(ErrorResponse {
            error: message.into(),
        }),
    )
        .into_response()
}
