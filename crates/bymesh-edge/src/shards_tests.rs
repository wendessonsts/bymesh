use super::pack_gguf;
use bymesh_protocol::ShardStore;
use std::{fs, path::PathBuf};

#[test]
fn packs_tensor_into_manifest() {
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/test-model.gguf");
    let output = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/test-shards");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes());
    bytes.extend_from_slice(&1u64.to_le_bytes());
    bytes.extend_from_slice(&2u64.to_le_bytes());
    metadata_string(&mut bytes, "general.architecture", "llama");
    metadata_u64(&mut bytes, "llama.block_count", 1);
    push_string(&mut bytes, "blk.0.weight");
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&8u64.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    while bytes.len() % 32 != 0 {
        bytes.push(0);
    }
    bytes.extend_from_slice(&[7; 32]);
    fs::write(&source, bytes).unwrap();
    let manifest = pack_gguf(&source, &output, 1).unwrap();
    assert_eq!(manifest.shards.len(), 1);
    assert_eq!(manifest.shards[0].tensors[0].size_bytes, 32);
    let store = ShardStore::load(&output).unwrap();
    assert_eq!(store.tensor_count(), 1);
    assert_eq!(store.shards[0].tensors[0].payload, vec![7; 32]);
    fs::remove_file(source).unwrap();
    fs::remove_dir_all(output).unwrap();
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
