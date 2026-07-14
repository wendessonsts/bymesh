mod backend;
mod engine;
mod grpc;
mod native;
mod native_chat;
mod server;
mod session;
mod transformer;

use anyhow::Result;
use backend::{Backend, BackendConfig};
use clap::{Parser, Subcommand};
use std::{net::SocketAddr, path::PathBuf};

#[derive(Debug, Parser)]
#[command(name = "bymesh-worker", about = "ByMesh worker running on a node")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    Serve {
        #[arg(long, default_value = "127.0.0.1:7443")]
        bind: SocketAddr,
        #[arg(long, default_value = "127.0.0.1:7444")]
        grpc_bind: SocketAddr,
        #[arg(long, env = "BYMESH_GRPC_CERT")]
        grpc_cert: Option<PathBuf>,
        #[arg(long, env = "BYMESH_GRPC_KEY")]
        grpc_key: Option<PathBuf>,
        #[arg(long, env = "BYMESH_GRPC_CLIENT_CA")]
        grpc_client_ca: Option<PathBuf>,
        #[arg(long, default_value = "worker-local")]
        worker_id: String,
        #[arg(long)]
        model_id: Option<String>,
        #[arg(long, env = "BYMESH_BACKEND_URL")]
        backend_url: Option<String>,
        #[arg(long, env = "BYMESH_MODEL_PATH")]
        model_path: Option<PathBuf>,
        #[arg(long, env = "BYMESH_DRAFT_MODEL_PATH")]
        draft_model_path: Option<PathBuf>,
        #[arg(long, env = "BYMESH_DRAFT_TOKENS", default_value_t = 8)]
        draft_tokens: u32,
        #[arg(long, env = "BYMESH_ENGINE_BIN", default_value = "llama-server")]
        engine_bin: String,
        #[arg(
            long,
            env = "BYMESH_RPC_ENDPOINT",
            help = "comma-separated ggml-rpc-server endpoints"
        )]
        rpc_endpoint: Option<String>,
        #[arg(long, env = "BYMESH_TENSOR_SPLIT")]
        tensor_split: Option<String>,
        #[arg(long, env = "BYMESH_CONTEXT_LENGTH", default_value_t = 4096)]
        context_length: u32,
        #[arg(
            long,
            env = "BYMESH_SHARD_DIR",
            help = ".bysh shard directory validated at startup"
        )]
        shard_dir: Option<PathBuf>,
        #[arg(long, env = "BYMESH_FIRST_LAYER", requires = "last_layer")]
        first_layer: Option<u32>,
        #[arg(long, env = "BYMESH_LAST_LAYER", requires = "first_layer")]
        last_layer: Option<u32>,
        #[arg(long, env = "BYMESH_NATIVE_FINAL", default_value_t = false)]
        native_final: bool,
        #[arg(long, help = "enable only for local tests; do not use in production")]
        mock: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .json()
        .with_env_filter("info")
        .init();
    let Command::Serve {
        bind,
        grpc_bind,
        grpc_cert,
        grpc_key,
        grpc_client_ca,
        worker_id,
        model_id,
        backend_url,
        model_path,
        draft_model_path,
        draft_tokens,
        engine_bin,
        rpc_endpoint,
        tensor_split,
        context_length,
        shard_dir,
        first_layer,
        last_layer,
        native_final,
        mock,
    } = Cli::parse().command;
    let grpc_tls = match (grpc_cert, grpc_key) {
        (None, None) if grpc_client_ca.is_none() => None,
        (None, None) => {
            return Err(anyhow::anyhow!(
                "gRPC TLS requires a server identity when using --grpc-client-ca"
            ));
        }
        (Some(cert), Some(key)) => Some(grpc::TlsFiles {
            cert,
            key,
            client_ca: grpc_client_ca,
        }),
        _ => {
            return Err(anyhow::anyhow!(
                "gRPC TLS requires --grpc-cert and --grpc-key"
            ));
        }
    };
    let backend = Backend::new(BackendConfig {
        model_id: model_id.clone(),
        url: backend_url,
        model_path,
        engine_bin,
        draft_model_path,
        draft_tokens,
        rpc_endpoint,
        tensor_split,
        context_length,
        shard_dir,
        shard_range: first_layer.zip(last_layer),
        native_final,
        mock,
    })
    .await?;
    server::run(bind, grpc_bind, worker_id, model_id, backend, grpc_tls).await
}
