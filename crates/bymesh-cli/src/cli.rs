use clap::{Args, Parser, Subcommand, ValueEnum};
use std::{net::SocketAddr, path::PathBuf};

#[derive(Debug, Parser)]
#[command(
    name = "bymesh",
    version,
    about = "ByMesh distributed inference runtime"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    Init,
    Node {
        #[command(subcommand)]
        command: NodeCommand,
    },
    Model {
        #[command(subcommand)]
        command: ModelCommand,
    },
    Plan {
        model_id: String,
    },
    Run(RunArgs),
    Benchmark(BenchmarkArgs),
    Engine {
        #[command(subcommand)]
        command: EngineCommand,
    },
    Doctor,
}

#[derive(Debug, Subcommand)]
pub enum EngineCommand {
    Install(InstallEngineArgs),
}

#[derive(Debug, Args)]
pub struct InstallEngineArgs {
    #[arg(long, help = "also provision the RPC server on the registered node")]
    pub node: Option<String>,
    #[arg(long, default_value_t = 50052)]
    pub rpc_port: u16,
}

#[derive(Debug, Subcommand)]
pub enum NodeCommand {
    Add(Box<AddNodeArgs>),
    List,
    Benchmark {
        node_id: String,
    },
    #[command(about = "measure RTT from one registered node to another through SSH")]
    BenchmarkPair {
        from: String,
        to: String,
    },
    EngineBenchmark(EngineBenchmarkArgs),
    PipelineProbe(PipelineProbeArgs),
    SessionProbe(SessionProbeArgs),
    GrpcProbe(SessionProbeArgs),
}

#[derive(Debug, Args)]
pub struct EngineBenchmarkArgs {
    pub node_id: String,
    #[arg(long)]
    pub model_id: String,
    #[arg(long, default_value = "llama.cpp")]
    pub engine: String,
    #[arg(
        long,
        default_value = "Reply with one short sentence: what is the purpose of this benchmark?"
    )]
    pub prompt: String,
    #[arg(long, default_value_t = 64)]
    pub max_tokens: u32,
}

#[derive(Debug, Args)]
pub struct PipelineProbeArgs {
    #[arg(long)]
    pub model_id: String,
    #[arg(long, default_value = "http://127.0.0.1:7444")]
    pub local_grpc_endpoint: String,
    #[arg(long, help = "run the FP32 DENSE_LINEAR kernel on every stage")]
    pub dense_linear: bool,
    #[arg(required = true, value_name = "NODE_ID")]
    pub node_ids: Vec<String>,
}

#[derive(Debug, Args)]
pub struct AddNodeArgs {
    pub target: String,
    #[arg(long, default_value_t = 22)]
    pub port: u16,
    #[arg(long)]
    pub ssh_key: Option<String>,
    #[arg(long)]
    pub endpoint: Option<String>,
    #[arg(long, help = "gRPC endpoint; defaults to port 7444 through SSH")]
    pub grpc_endpoint: Option<String>,
    #[arg(long, help = "DNS name of the gRPC TLS certificate")]
    pub grpc_tls_domain: Option<String>,
    #[arg(long, help = "PEM CA used to validate the gRPC server")]
    pub grpc_ca: Option<String>,
    #[arg(long, help = "client gRPC PEM certificate")]
    pub grpc_client_cert: Option<String>,
    #[arg(long, help = "client gRPC PEM key")]
    pub grpc_client_key: Option<String>,
    #[arg(long)]
    pub no_bootstrap: bool,
    #[arg(long, env = "BYMESH_WORKER_BIN")]
    pub worker_binary: Option<String>,
    #[arg(long, env = "BYMESH_BACKEND_URL")]
    pub backend_url: Option<String>,
    #[arg(long, env = "BYMESH_MODEL_PATH")]
    pub model_path: Option<String>,
    #[arg(long, env = "BYMESH_RPC_ENDPOINT")]
    pub rpc_endpoint: Option<String>,
    #[arg(long, help = "local ggml-rpc-server binary to provision on the node")]
    pub rpc_binary: Option<String>,
    #[arg(long, default_value_t = 50052)]
    pub rpc_port: u16,
}

#[derive(Debug, Args)]
pub struct SessionProbeArgs {
    pub node_id: String,
    #[arg(long)]
    pub model_id: String,
}

#[derive(Debug, Subcommand)]
pub enum ModelCommand {
    Pull(PullModelArgs),
    List,
    Distribute(DistributeModelArgs),
    Inspect(InspectModelArgs),
    Pack(PackModelArgs),
    VerifyShards { directory: PathBuf },
}

#[derive(Debug, Args)]
pub struct InspectModelArgs {
    #[arg(long)]
    pub file: PathBuf,
}

#[derive(Debug, Args)]
pub struct PackModelArgs {
    pub model_id: String,
    #[arg(long)]
    pub output: Option<PathBuf>,
    #[arg(long, default_value_t = 4 * 1024 * 1024 * 1024u64)]
    pub max_bytes: u64,
}

#[derive(Debug, Args)]
pub struct PullModelArgs {
    pub model_id: String,
    #[arg(long)]
    pub file: Option<PathBuf>,
    #[arg(long)]
    pub layers: Option<u32>,
    #[arg(long)]
    pub parameters: Option<u64>,
    #[arg(long, default_value_t = 4)]
    pub quantization_bits: u8,
    #[arg(long)]
    pub context: Option<u32>,
}

#[derive(Debug, Args)]
pub struct DistributeModelArgs {
    pub model_id: String,
    #[arg(long)]
    pub node: String,
}

#[derive(Debug, Args)]
pub struct RunArgs {
    pub model_id: String,
    #[arg(
        long,
        help = "use the BYMF Transformer executor; without this flag, use llama.cpp"
    )]
    pub native: bool,
    #[arg(long)]
    pub node: Option<String>,
    #[arg(
        long,
        help = "run the model locally and optionally use a remote ggml-rpc-server"
    )]
    pub local_model: Option<PathBuf>,
    #[arg(
        long,
        help = "draft model: GGUF path for llama.cpp or Ollama name in native mode"
    )]
    pub draft_model: Option<PathBuf>,
    #[arg(
        long,
        default_value = "http://127.0.0.1:11434",
        help = "Ollama endpoint used by the native draft model"
    )]
    pub draft_endpoint: String,
    #[arg(
        long,
        default_value_t = 8,
        help = "tokens proposed per native draft round"
    )]
    pub draft_tokens: u32,
    #[arg(long, env = "BYMESH_RPC_ENDPOINT")]
    pub rpc_endpoint: Option<String>,
    #[arg(
        long,
        help = "use a registered node and create an SSH tunnel to ggml-rpc-server"
    )]
    pub rpc_node: Option<String>,
    #[arg(long, help = "comma-separated IDs of multiple RPC nodes")]
    pub rpc_nodes: Option<String>,
    #[arg(long, default_value_t = 50052)]
    pub rpc_port: u16,
    #[arg(long, value_enum, default_value_t = RunMode::Auto)]
    pub mode: RunMode,
    #[arg(
        long,
        value_parser = clap::value_parser!(u8).range(1..=99),
        help = "percentage of weights on the local computer; the remainder goes to the VPS (hybrid mode)"
    )]
    pub local_percent: Option<u8>,
    #[arg(long, env = "BYMESH_WORKER_BIN")]
    pub worker_binary: Option<PathBuf>,
    #[arg(long)]
    pub bind: Option<SocketAddr>,
}

#[derive(Debug, Clone, Copy, ValueEnum, PartialEq, Eq)]
pub enum RunMode {
    Auto,
    Hybrid,
    Remote,
}

#[derive(Debug, Args)]
pub struct BenchmarkArgs {
    #[arg(long, default_value = "http://127.0.0.1:11435")]
    pub endpoint: String,
    #[arg(long)]
    pub model_id: String,
    #[arg(long, default_value = "bymesh-native")]
    pub engine: String,
    #[arg(
        long,
        default_value = "Reply with one short sentence: what is the purpose of this benchmark?"
    )]
    pub prompt: String,
    #[arg(long, default_value_t = 64)]
    pub max_tokens: u32,
    #[arg(
        long,
        help = "save the measurement to the node profile to calibrate the planner"
    )]
    pub record_node: Option<String>,
}
