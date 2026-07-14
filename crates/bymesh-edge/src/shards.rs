use crate::{
    checksum_file,
    gguf::{GgufInspection, GgufTensor, inspect_gguf},
};
use anyhow::{Context, Result, bail};
pub use bymesh_protocol::{ShardManifest, ShardRecord, ShardTensorRecord};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Seek, SeekFrom, Write},
    path::Path,
};

const SHARD_MAGIC: &[u8; 4] = b"BYSH";
const SHARD_VERSION: u16 = 2;

pub fn pack_gguf(source: &Path, output: &Path, max_bytes: u64) -> Result<ShardManifest> {
    if max_bytes == 0 {
        bail!("--max-bytes must be greater than zero");
    }
    let inspection = inspect_gguf(source)?;
    let groups = group_by_layer(&inspection);
    if groups.is_empty() {
        bail!("GGUF has no tensors to package");
    }
    std::fs::create_dir_all(output)
        .with_context(|| format!("could not create {}", output.display()))?;
    let mut shards = Vec::new();
    let mut current = Vec::new();
    let mut current_bytes = 0u64;
    for group in groups {
        let group_bytes = group.iter().try_fold(0u64, |total, tensor| {
            total
                .checked_add(tensor_size(tensor)?)
                .context("shard size exceeds u64")
        })?;
        if !current.is_empty() && current_bytes.saturating_add(group_bytes) > max_bytes {
            shards.push(write_shard(
                source,
                output,
                shards.len(),
                &inspection,
                &current,
            )?);
            current.clear();
            current_bytes = 0;
        }
        current.extend(group);
        current_bytes = current_bytes.saturating_add(group_bytes);
    }
    if !current.is_empty() {
        shards.push(write_shard(
            source,
            output,
            shards.len(),
            &inspection,
            &current,
        )?);
    }
    let manifest = ShardManifest {
        format: "bymesh-shards".into(),
        version: SHARD_VERSION,
        source_file: source.display().to_string(),
        source_checksum: checksum_file(source)?,
        source_bytes: std::fs::metadata(source)?.len(),
        shards,
        transformer_config: crate::gguf::transformer_config(&inspection),
        tokenizer: inspection.tokenizer.clone(),
    };
    std::fs::write(
        output.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(manifest)
}

fn group_by_layer(inspection: &GgufInspection) -> Vec<Vec<&GgufTensor>> {
    let mut groups: BTreeMap<Option<u32>, Vec<&GgufTensor>> = BTreeMap::new();
    let mut unlayered = Vec::new();
    for tensor in &inspection.tensors {
        if tensor.layer.is_some() {
            groups.entry(tensor.layer).or_default().push(tensor);
        } else {
            unlayered.push(vec![tensor]);
        }
    }
    unlayered.extend(groups.into_values());
    unlayered
}

fn write_shard(
    source: &Path,
    output: &Path,
    index: usize,
    inspection: &GgufInspection,
    tensors: &[&GgufTensor],
) -> Result<ShardRecord> {
    let file_name = format!("shard-{index:04}.bysh");
    let path = output.join(&file_name);
    let mut shard = File::create(&path)?;
    shard.write_all(SHARD_MAGIC)?;
    shard.write_all(&SHARD_VERSION.to_le_bytes())?;
    shard.write_all(&(tensors.len() as u32).to_le_bytes())?;
    for tensor in tensors {
        let size = tensor_size(tensor)?;
        let name = tensor.name.as_bytes();
        let layer = tensor.layer.unwrap_or(u32::MAX);
        shard.write_all(&(name.len() as u32).to_le_bytes())?;
        shard.write_all(name)?;
        shard.write_all(&layer.to_le_bytes())?;
        shard.write_all(&tensor.type_code.to_le_bytes())?;
        shard.write_all(&(tensor.dimensions.len() as u32).to_le_bytes())?;
        for dimension in &tensor.dimensions {
            shard.write_all(&dimension.to_le_bytes())?;
        }
        shard.write_all(&size.to_le_bytes())?;
        copy_tensor(source, &mut shard, inspection.data_offset, tensor, size)?;
    }
    shard.flush()?;
    let first_layer = tensors.iter().filter_map(|tensor| tensor.layer).min();
    let last_layer = tensors.iter().filter_map(|tensor| tensor.layer).max();
    Ok(ShardRecord {
        file: file_name,
        first_layer,
        last_layer,
        size_bytes: shard.metadata()?.len(),
        checksum: checksum_file(&path)?,
        tensors: tensors.iter().map(|tensor| tensor_record(tensor)).collect(),
    })
}

fn copy_tensor(
    source_path: &Path,
    shard: &mut File,
    data_offset: u64,
    tensor: &GgufTensor,
    size: u64,
) -> Result<()> {
    let mut source = File::open(source_path)?;
    source.seek(SeekFrom::Start(data_offset.saturating_add(tensor.offset)))?;
    let mut limited = std::io::Read::take(&mut source, size);
    let copied = std::io::copy(&mut limited, shard)?;
    if copied != size {
        bail!("tensor {} was truncated during packaging", tensor.name);
    }
    Ok(())
}

fn tensor_size(tensor: &GgufTensor) -> Result<u64> {
    tensor.byte_size.context(format!(
        "GGML type {} of tensor {} does not have a safe size calculation yet",
        tensor.type_code, tensor.name
    ))
}

fn tensor_record(tensor: &GgufTensor) -> ShardTensorRecord {
    ShardTensorRecord {
        name: tensor.name.clone(),
        layer: tensor.layer,
        type_code: tensor.type_code,
        size_bytes: tensor.byte_size.unwrap_or_default(),
        dimensions: tensor.dimensions.clone(),
    }
}

#[cfg(test)]
#[path = "shards_tests.rs"]
mod tests;
