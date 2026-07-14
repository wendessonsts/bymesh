use super::*;
use std::{fs::File, io::Write};

#[test]
fn reads_architecture_and_tensor_metadata() {
    let path = std::env::temp_dir().join(format!("bymesh-gguf-inspection-{}", std::process::id()));
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes());
    bytes.extend_from_slice(&3u64.to_le_bytes());
    metadata_string(&mut bytes, "general.architecture", "llama");
    metadata_u64(&mut bytes, "llama.block_count", 4);
    metadata_u64(&mut bytes, "llama.context_length", 2048);
    push_string(&mut bytes, "blk.0.attn_norm.weight");
    bytes.extend_from_slice(&2u32.to_le_bytes());
    bytes.extend_from_slice(&2u64.to_le_bytes());
    bytes.extend_from_slice(&3u64.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    while bytes.len() % 32 != 0 {
        bytes.push(0);
    }
    bytes.extend_from_slice(&[0; 24]);
    File::create(&path).unwrap().write_all(&bytes).unwrap();
    let inspection = inspect_gguf(&path).unwrap();
    assert_eq!(inspection.architecture.as_deref(), Some("llama"));
    assert_eq!(inspection.layers, Some(4));
    assert_eq!(inspection.context_length, Some(2048));
    assert_eq!(inspection.parameter_count, 6);
    assert_eq!(inspection.tensors[0].layer, Some(0));
    assert_eq!(inspection.tensors[0].byte_size, Some(24));
    assert_eq!(inspection.tensors[0].stored_size, 24);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn estimates_active_parameters_from_moe_experts() {
    let inspection = GgufInspection {
        header: GgufHeader {
            version: 3,
            tensor_count: 2,
            metadata_count: 0,
        },
        architecture: Some("qwen3moe".into()),
        layers: Some(1),
        context_length: Some(4096),
        hidden_size: Some(8),
        attention_heads: Some(2),
        kv_heads: Some(2),
        intermediate_size: Some(4),
        rope_dimension: Some(4),
        vocab_size: Some(16),
        expert_count: Some(4),
        experts_used: Some(1),
        norm_epsilon: None,
        rope_theta: None,
        tokenizer: None,
        alignment: 32,
        data_offset: 0,
        parameter_count: 40,
        tensors: vec![GgufTensor {
            name: "blk.0.ffn_up_exps.weight".into(),
            dimensions: vec![8, 1],
            type_code: 0,
            offset: 0,
            layer: Some(0),
            byte_size: Some(32),
            stored_size: 32,
        }],
    };
    assert_eq!(active_parameter_count(&inspection), Some(34));
}

fn metadata_string(bytes: &mut Vec<u8>, key: &str, value: &str) {
    push_string(bytes, key);
    bytes.extend_from_slice(&8u32.to_le_bytes());
    push_string(bytes, value);
}

fn metadata_u64(bytes: &mut Vec<u8>, key: &str, value: u64) {
    push_string(bytes, key);
    bytes.extend_from_slice(&10u32.to_le_bytes());
    bytes.extend_from_slice(&value.to_le_bytes());
}

fn push_string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
    bytes.extend_from_slice(value.as_bytes());
}
