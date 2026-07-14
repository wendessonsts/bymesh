use crate::{TokenizerData, TransformerModelConfig};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Component, Path, PathBuf},
};
use thiserror::Error;

const SHARD_MAGIC: &[u8; 4] = b"BYSH";
const SHARD_VERSION: u16 = 2;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardManifest {
    pub format: String,
    pub version: u16,
    pub source_file: String,
    pub source_checksum: String,
    pub source_bytes: u64,
    pub shards: Vec<ShardRecord>,
    #[serde(default)]
    pub transformer_config: Option<TransformerModelConfig>,
    #[serde(default)]
    pub tokenizer: Option<TokenizerData>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardRecord {
    pub file: String,
    pub first_layer: Option<u32>,
    pub last_layer: Option<u32>,
    pub size_bytes: u64,
    pub checksum: String,
    pub tensors: Vec<ShardTensorRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardTensorRecord {
    pub name: String,
    pub layer: Option<u32>,
    pub type_code: u32,
    pub size_bytes: u64,
    #[serde(default)]
    pub dimensions: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct LoadedShard {
    pub record: ShardRecord,
    pub tensors: Vec<LoadedTensor>,
}

#[derive(Debug, Clone)]
pub struct LoadedTensor {
    pub name: String,
    pub layer: Option<u32>,
    pub type_code: u32,
    pub payload: Vec<u8>,
    pub dimensions: Vec<u64>,
}

#[derive(Debug, Clone)]
pub struct ShardStore {
    pub root: PathBuf,
    pub manifest: ShardManifest,
    pub shards: Vec<LoadedShard>,
}

#[derive(Debug, Error)]
pub enum ShardLoadError {
    #[error("could not read the .bysh container: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid .bysh manifest: {0}")]
    Manifest(#[from] serde_json::Error),
    #[error("invalid .bysh container: {0}")]
    Invalid(String),
}

impl ShardStore {
    pub fn load(root: &Path) -> Result<Self, ShardLoadError> {
        Self::load_selected(root, |_| true)
    }

    pub fn load_layer_range(
        root: &Path,
        first_layer: u32,
        last_layer: u32,
        global_tensors: &[&str],
    ) -> Result<Self, ShardLoadError> {
        if first_layer > last_layer {
            return Err(ShardLoadError::Invalid("invalid layer range".into()));
        }
        Self::load_selected(root, |record| {
            record.tensors.iter().any(|tensor| {
                tensor
                    .layer
                    .map(|layer| (first_layer..=last_layer).contains(&layer))
                    .unwrap_or_else(|| global_tensors.iter().any(|name| *name == tensor.name))
            })
        })
    }

    fn load_selected<F>(root: &Path, should_load: F) -> Result<Self, ShardLoadError>
    where
        F: Fn(&ShardRecord) -> bool,
    {
        let manifest_path = root.join("manifest.json");
        let manifest: ShardManifest = serde_json::from_slice(&fs::read(&manifest_path)?)?;
        if manifest.format != "bymesh-shards" || manifest.version != SHARD_VERSION {
            return Err(ShardLoadError::Invalid(format!(
                "unsupported format/version: {}/{}",
                manifest.format, manifest.version
            )));
        }
        if manifest.shards.is_empty() {
            return Err(ShardLoadError::Invalid(
                "manifest does not contain shards".into(),
            ));
        }
        let mut shards = Vec::with_capacity(manifest.shards.len());
        for record in &manifest.shards {
            if !should_load(record) {
                continue;
            }
            validate_relative_file(&record.file)?;
            let path = root.join(&record.file);
            let bytes = fs::read(&path)?;
            let checksum = format!("blake3:{}", blake3::hash(&bytes).to_hex());
            if bytes.len() as u64 != record.size_bytes {
                return Err(ShardLoadError::Invalid(format!(
                    "{}: expected size {}, received {}",
                    record.file,
                    record.size_bytes,
                    bytes.len()
                )));
            }
            if checksum != record.checksum {
                return Err(ShardLoadError::Invalid(format!(
                    "{}: checksum differs",
                    record.file
                )));
            }
            shards.push(parse_shard(record, &bytes)?);
        }
        if shards.is_empty() {
            return Err(ShardLoadError::Invalid(
                "no shard matches the requested range".into(),
            ));
        }
        Ok(Self {
            root: root.to_path_buf(),
            manifest,
            shards,
        })
    }

    pub fn tensor_count(&self) -> usize {
        self.shards.iter().map(|shard| shard.tensors.len()).sum()
    }

    pub fn layers(&self) -> impl Iterator<Item = u32> + '_ {
        self.shards
            .iter()
            .flat_map(|shard| shard.tensors.iter().filter_map(|tensor| tensor.layer))
    }
}

fn validate_relative_file(file: &str) -> Result<(), ShardLoadError> {
    let path = Path::new(file);
    if file.is_empty()
        || path.components().any(|component| {
            matches!(
                component,
                Component::RootDir | Component::Prefix(_) | Component::ParentDir
            )
        })
    {
        return Err(ShardLoadError::Invalid(format!(
            "invalid shard path: {file:?}"
        )));
    }
    Ok(())
}

fn parse_shard(record: &ShardRecord, bytes: &[u8]) -> Result<LoadedShard, ShardLoadError> {
    if bytes.len() < 10 || &bytes[..4] != SHARD_MAGIC {
        return Err(ShardLoadError::Invalid(format!(
            "{}: invalid BYSH header",
            record.file
        )));
    }
    let version = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
    let tensor_count = u32::from_le_bytes(bytes[6..10].try_into().unwrap()) as usize;
    if version != SHARD_VERSION || tensor_count != record.tensors.len() {
        return Err(ShardLoadError::Invalid(format!(
            "{}: manifest does not match the header",
            record.file
        )));
    }
    let mut cursor = 10usize;
    let mut tensors = Vec::with_capacity(tensor_count);
    for expected in &record.tensors {
        let name_len = read_u32(bytes, &mut cursor)? as usize;
        let name = read_bytes(bytes, &mut cursor, name_len)
            .and_then(|value| String::from_utf8(value.to_vec()).map_err(|_| invalid(record)))?;
        let layer_raw = read_u32(bytes, &mut cursor)?;
        let type_code = read_u32(bytes, &mut cursor)?;
        let dimensions_count = read_u32(bytes, &mut cursor)? as usize;
        let mut dimensions = Vec::with_capacity(dimensions_count);
        for _ in 0..dimensions_count {
            dimensions.push(read_u64(bytes, &mut cursor)?);
        }
        let size = read_u64(bytes, &mut cursor)? as usize;
        let payload = read_bytes(bytes, &mut cursor, size)?.to_vec();
        if name != expected.name
            || (layer_raw != u32::MAX).then_some(layer_raw) != expected.layer
            || type_code != expected.type_code
            || size as u64 != expected.size_bytes
            || dimensions != expected.dimensions
            || (!expected.dimensions.is_empty()
                && !dimensions_match(&expected.dimensions, size, type_code))
        {
            return Err(ShardLoadError::Invalid(format!(
                "{}: tensor {} differs from the manifest",
                record.file, expected.name
            )));
        }
        tensors.push(LoadedTensor {
            name,
            layer: expected.layer,
            type_code,
            payload,
            dimensions,
        });
    }
    if cursor != bytes.len() {
        return Err(ShardLoadError::Invalid(format!(
            "{}: trailing bytes in shard",
            record.file
        )));
    }
    Ok(LoadedShard {
        record: record.clone(),
        tensors,
    })
}

fn dimensions_match(dimensions: &[u64], size: usize, type_code: u32) -> bool {
    let elements = dimensions
        .iter()
        .try_fold(1usize, |total, dimension| {
            total.checked_mul(usize::try_from(*dimension).ok()?)
        })
        .unwrap_or_default();
    let Some((bytes_per_block, block_size)) = type_layout(type_code) else {
        return true;
    };
    if block_size > 1
        && !(dimensions.first().copied().unwrap_or_default() as usize).is_multiple_of(block_size)
    {
        return false;
    }
    elements
        .checked_div(block_size)
        .and_then(|blocks| blocks.checked_mul(bytes_per_block))
        == Some(size)
}

fn type_layout(type_code: u32) -> Option<(usize, usize)> {
    Some(match type_code {
        0 => (4, 1),
        1 => (2, 1),
        2 => (18, 32),
        3 => (20, 32),
        6 => (22, 32),
        7 => (24, 32),
        8 => (34, 32),
        9 => (36, 32),
        10 => (84, 256),
        11 => (110, 256),
        12 => (144, 256),
        13 => (176, 256),
        14 => (210, 256),
        15 => (292, 256),
        16 => (66, 256),
        17 => (74, 256),
        18 => (98, 256),
        19 => (50, 256),
        20 => (18, 32),
        21 => (110, 256),
        22 => (82, 256),
        23 => (136, 256),
        24 => (1, 1),
        25 => (2, 1),
        26 => (4, 1),
        27 | 28 => (8, 1),
        30 => (2, 1),
        34 => (54, 256),
        35 => (66, 256),
        39 => (17, 32),
        _ => return None,
    })
}

fn read_u32(bytes: &[u8], cursor: &mut usize) -> Result<u32, ShardLoadError> {
    let raw = read_bytes(bytes, cursor, 4)?;
    Ok(u32::from_le_bytes(raw.try_into().unwrap()))
}

fn read_u64(bytes: &[u8], cursor: &mut usize) -> Result<u64, ShardLoadError> {
    let raw = read_bytes(bytes, cursor, 8)?;
    Ok(u64::from_le_bytes(raw.try_into().unwrap()))
}

fn read_bytes<'a>(
    bytes: &'a [u8],
    cursor: &mut usize,
    length: usize,
) -> Result<&'a [u8], ShardLoadError> {
    let end = cursor
        .checked_add(length)
        .ok_or_else(|| invalid_message("size exceeds usize"))?;
    if end > bytes.len() {
        return Err(invalid_message("shard is truncated"));
    }
    let value = &bytes[*cursor..end];
    *cursor = end;
    Ok(value)
}

fn invalid(record: &ShardRecord) -> ShardLoadError {
    invalid_message(&format!("{}: invalid UTF-8 name", record.file))
}

fn invalid_message(message: &str) -> ShardLoadError {
    ShardLoadError::Invalid(message.into())
}
