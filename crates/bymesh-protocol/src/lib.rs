use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

pub const PROTOCOL_VERSION: u16 = 1;

pub mod grpc {
    tonic::include_proto!("bymesh");
}

mod frame;
mod shard;
mod tokenizer;
pub use frame::{
    ExecutionFrame, FRAME_FLAG_DENSE_LINEAR, FRAME_FLAG_LOGITS, FRAME_FLAG_TOKEN_IDS,
    FRAME_FLAG_TRANSFORMER, FrameError, FrameSpec,
};
pub use shard::{
    LoadedShard, LoadedTensor, ShardLoadError, ShardManifest, ShardRecord, ShardStore,
    ShardTensorRecord,
};
pub use tokenizer::{Tokenizer, TokenizerError};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum Transport {
    #[default]
    SshTunnel,
    Direct,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct NodeAddress {
    pub user: String,
    pub host: String,
    pub port: u16,
    pub ssh_key: Option<String>,
    pub endpoint: String,
    #[serde(default)]
    pub grpc_endpoint: Option<String>,
    #[serde(default)]
    pub grpc_tls_domain: Option<String>,
    #[serde(default)]
    pub grpc_ca: Option<String>,
    #[serde(default)]
    pub grpc_client_cert: Option<String>,
    #[serde(default)]
    pub grpc_client_key: Option<String>,
    #[serde(default)]
    pub transport: Transport,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum NodeStatus {
    Registered,
    Bootstrapping,
    Ready,
    Degraded,
    Offline,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct HardwareProfile {
    pub cpu_vendor: String,
    pub cpu_model: String,
    pub vcpus: u32,
    pub ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub architecture: String,
    pub avx2: bool,
    pub avx512: bool,
    pub fma: bool,
    pub memory_bandwidth_gbps: Option<f32>,
    #[serde(default)]
    pub network_bandwidth_mbps: Option<f32>,
    pub rtt_ms: Option<f32>,
    #[serde(default)]
    pub rtt_p95_ms: Option<f32>,
    #[serde(default)]
    pub jitter_ms: Option<f32>,
    #[serde(default)]
    pub engine_benchmarks: Vec<EngineBenchmarkRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngineBenchmarkRecord {
    pub model_id: String,
    pub engine: String,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: u32,
    pub elapsed_ms: f32,
    pub tokens_per_second: f32,
    #[serde(default)]
    pub draft_tokens_proposed: Option<u64>,
    #[serde(default)]
    pub draft_tokens_accepted: Option<u64>,
    #[serde(default)]
    pub acceptance_rate: Option<f32>,
    pub measured_at: DateTime<Utc>,
}

/// RTT measured from one node to another (VPS↔VPS), collected over SSH at the source node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerLinkRecord {
    pub peer_id: String,
    pub rtt_p50_ms: f32,
    pub rtt_p95_ms: f32,
    pub measured_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeRecord {
    pub id: String,
    pub address: NodeAddress,
    pub status: NodeStatus,
    pub fingerprint: Option<String>,
    pub hardware: Option<HardwareProfile>,
    #[serde(default)]
    pub peer_links: Vec<PeerLinkRecord>,
    pub created_at: DateTime<Utc>,
    pub last_seen_at: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct NodeRegistry {
    pub nodes: Vec<NodeRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelManifest {
    pub model_id: String,
    #[serde(default = "default_model_format")]
    pub format: String,
    pub architecture: String,
    pub layers: u32,
    pub parameters: u64,
    pub active_parameters: Option<u64>,
    pub quantization_bits: u8,
    pub size_bytes: u64,
    pub context_length: u32,
    #[serde(default)]
    pub hidden_size: Option<u32>,
    /// Actual bytes per layer extracted from GGUF tensors; when absent, the
    /// planner divides `size_bytes` uniformly.
    #[serde(default)]
    pub layer_sizes: Option<Vec<u64>>,
    pub weights_path: Option<String>,
    pub checksum: Option<String>,
    #[serde(default)]
    pub gguf_version: Option<u32>,
    #[serde(default)]
    pub tensor_count: Option<u64>,
    #[serde(default)]
    pub transformer_config: Option<TransformerModelConfig>,
    #[serde(default)]
    pub tokenizer: Option<TokenizerData>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TokenizerData {
    pub model: String,
    pub tokens: Vec<String>,
    #[serde(default)]
    pub merges: Vec<String>,
    #[serde(default)]
    pub bos_token_id: Option<u32>,
    #[serde(default)]
    pub eos_token_id: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TransformerModelConfig {
    pub architecture: String,
    pub layers: u32,
    pub hidden_size: u32,
    pub attention_heads: u32,
    pub kv_heads: u32,
    pub intermediate_size: u32,
    pub rope_dimension: u32,
    pub vocab_size: u32,
    #[serde(default = "default_transformer_context")]
    pub context_length: u32,
    #[serde(default)]
    pub expert_count: Option<u32>,
    #[serde(default)]
    pub experts_used: Option<u32>,
    #[serde(default = "default_norm_epsilon")]
    pub norm_epsilon: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
}

fn default_norm_epsilon() -> f32 {
    1e-5
}

fn default_rope_theta() -> f32 {
    10_000.0
}

fn default_transformer_context() -> u32 {
    4096
}

fn default_model_format() -> String {
    "gguf".into()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LayerRange {
    pub first: u32,
    pub last: u32,
}

impl LayerRange {
    pub fn len(&self) -> u32 {
        self.last.saturating_sub(self.first) + 1
    }

    pub fn is_empty(&self) -> bool {
        self.last < self.first
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeLayerAssignment {
    pub node_id: String,
    pub layers: LayerRange,
    pub estimated_memory_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PlanKind {
    LocalOnly,
    EdgeRemote,
    LayerSplit,
    DistributedPipeline,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionPlan {
    pub plan_id: Uuid,
    pub model_id: String,
    pub kind: PlanKind,
    pub local_layers: Option<LayerRange>,
    pub assignments: Vec<NodeLayerAssignment>,
    pub estimated_tps: Option<f32>,
    #[serde(default)]
    pub estimated_tpot_ms: Option<f32>,
    #[serde(default)]
    pub steady_state_tps: Option<f32>,
    #[serde(default)]
    pub speculative_tps: Option<f32>,
    #[serde(default)]
    pub recommended_draft_tokens: Option<u32>,
    pub recommended_context: u32,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    pub protocol_version: u16,
    pub worker_id: String,
    pub status: String,
    pub model_id: Option<String>,
    pub uptime_seconds: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenSessionRequest {
    pub model_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionResponse {
    pub session_id: Uuid,
    pub model_id: String,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub stream: bool,
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<ChatUsage>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessage,
    pub finish_reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorResponse {
    pub error: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_range_is_inclusive() {
        let range = LayerRange { first: 3, last: 7 };
        assert_eq!(range.len(), 5);
        assert!(!range.is_empty());
    }

    #[test]
    fn empty_layer_range_is_safe() {
        let range = LayerRange { first: 2, last: 1 };
        assert_eq!(range.len(), 1);
        assert!(range.is_empty());
    }

    #[test]
    fn frame_round_trip_validates_checksum() {
        let frame = ExecutionFrame::new(
            FrameSpec {
                session_id: Uuid::new_v4(),
                sequence: 7,
                first_layer: 0,
                last_layer: 3,
                rows: 1,
                cols: 4,
                dtype: "FP16".into(),
                flags: 0,
            },
            vec![1, 2, 3],
        );
        let encoded = frame.encode().unwrap();
        let decoded = ExecutionFrame::decode(&encoded).unwrap();
        assert_eq!(decoded.sequence, 7);
        let mut corrupted = encoded;
        *corrupted.last_mut().unwrap() ^= 1;
        assert_eq!(
            ExecutionFrame::decode(&corrupted),
            Err(FrameError::ChecksumMismatch)
        );
    }
}
