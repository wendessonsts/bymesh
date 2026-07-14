use anyhow::{Context, Result, bail};
use bymesh_protocol::{TokenizerData, TransformerModelConfig};
use std::{fs::File, io::Seek, path::Path};

#[path = "gguf_reader.rs"]
mod gguf_reader;
#[path = "gguf_size.rs"]
mod gguf_size;
use gguf_reader::{
    DEFAULT_ALIGNMENT, Scalar, read_header, read_scalar, read_string, read_string_array, read_u32,
    read_u64, skip_value,
};

const MAX_TENSORS: u64 = 1_000_000;
const MAX_METADATA: u64 = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_count: u64,
}

#[derive(Debug, Clone)]
pub struct GgufTensor {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub type_code: u32,
    pub offset: u64,
    pub layer: Option<u32>,
    pub byte_size: Option<u64>,
    pub stored_size: u64,
}

#[derive(Debug, Clone)]
pub struct GgufInspection {
    pub header: GgufHeader,
    pub architecture: Option<String>,
    pub layers: Option<u32>,
    pub context_length: Option<u32>,
    pub hidden_size: Option<u32>,
    pub attention_heads: Option<u32>,
    pub kv_heads: Option<u32>,
    pub intermediate_size: Option<u32>,
    pub rope_dimension: Option<u32>,
    pub vocab_size: Option<u32>,
    pub expert_count: Option<u32>,
    pub experts_used: Option<u32>,
    pub norm_epsilon: Option<f32>,
    pub rope_theta: Option<f32>,
    pub tokenizer: Option<TokenizerData>,
    pub alignment: u64,
    pub data_offset: u64,
    pub parameter_count: u64,
    pub tensors: Vec<GgufTensor>,
}

pub fn inspect_gguf(path: &Path) -> Result<GgufInspection> {
    let mut file =
        File::open(path).with_context(|| format!("could not open {}", path.display()))?;
    let file_size = file.metadata()?.len();
    let header = read_header(&mut file, path)?;
    if header.tensor_count > MAX_TENSORS || header.metadata_count > MAX_METADATA {
        bail!("GGUF exceeds the importer's safety limits");
    }

    let mut architecture = None;
    let mut alignment = DEFAULT_ALIGNMENT;
    let mut block_counts = Vec::new();
    let mut context_lengths = Vec::new();
    let mut hidden_sizes = Vec::new();
    let mut attention_heads = Vec::new();
    let mut kv_heads = Vec::new();
    let mut intermediate_sizes = Vec::new();
    let mut rope_dimensions = Vec::new();
    let mut vocab_sizes = Vec::new();
    let mut expert_counts = Vec::new();
    let mut experts_used = Vec::new();
    let mut norm_epsilons = Vec::new();
    let mut rope_thetas = Vec::new();
    let mut tokenizer_model = None;
    let mut tokenizer_tokens = None;
    let mut tokenizer_merges = None;
    let mut tokenizer_bos = None;
    let mut tokenizer_eos = None;
    for _ in 0..header.metadata_count {
        let key = read_string(&mut file)?;
        let value_type = read_u32(&mut file)?;
        if key == "tokenizer.ggml.tokens" {
            tokenizer_tokens = Some(read_string_array(&mut file, value_type)?);
        } else if key == "tokenizer.ggml.merges" {
            tokenizer_merges = Some(read_string_array(&mut file, value_type)?);
        } else if is_relevant_key(&key) {
            if let Some(value) = read_scalar(&mut file, value_type)? {
                match key.as_str() {
                    "general.architecture" => architecture = scalar_string(value),
                    "tokenizer.ggml.model" => tokenizer_model = scalar_string(value),
                    "tokenizer.ggml.bos_token_id" => {
                        tokenizer_bos = scalar_u64(value).and_then(|id| u32::try_from(id).ok())
                    }
                    "tokenizer.ggml.eos_token_id" => {
                        tokenizer_eos = scalar_u64(value).and_then(|id| u32::try_from(id).ok())
                    }
                    "general.alignment" => {
                        if let Some(value) = scalar_u64(value) {
                            alignment = value;
                        }
                    }
                    _ if key.ends_with(".block_count") => {
                        if let Some(value) = scalar_u64(value) {
                            block_counts.push((key, value));
                        }
                    }
                    _ if key.ends_with(".context_length") => {
                        if let Some(value) = scalar_u64(value) {
                            context_lengths.push((key, value));
                        }
                    }
                    _ if key.ends_with(".embedding_length") => {
                        if let Some(value) = scalar_u64(value) {
                            hidden_sizes.push((key, value));
                        }
                    }
                    _ if key.ends_with(".attention.head_count") => {
                        if let Some(value) = scalar_u64(value) {
                            attention_heads.push((key, value));
                        }
                    }
                    _ if key.ends_with(".attention.head_count_kv") => {
                        if let Some(value) = scalar_u64(value) {
                            kv_heads.push((key, value));
                        }
                    }
                    _ if key.ends_with(".feed_forward_length") => {
                        if let Some(value) = scalar_u64(value) {
                            intermediate_sizes.push((key, value));
                        }
                    }
                    _ if key.ends_with(".rope.dimension_count") => {
                        if let Some(value) = scalar_u64(value) {
                            rope_dimensions.push((key, value));
                        }
                    }
                    _ if key == "tokenizer.ggml.vocab_size" => {
                        if let Some(value) = scalar_u64(value) {
                            vocab_sizes.push((key, value));
                        }
                    }
                    _ if key.ends_with(".expert_count") => {
                        if let Some(value) = scalar_u64(value) {
                            expert_counts.push((key, value));
                        }
                    }
                    _ if key.ends_with(".expert_used_count") => {
                        if let Some(value) = scalar_u64(value) {
                            experts_used.push((key, value));
                        }
                    }
                    _ if key.ends_with(".attention.layer_norm_rms_epsilon")
                        || key.ends_with(".attention.layer_norm_epsilon") =>
                    {
                        if let Some(value) = scalar_f32(value) {
                            norm_epsilons.push((key, value));
                        }
                    }
                    _ if key.ends_with(".rope.freq_base") => {
                        if let Some(value) = scalar_f32(value) {
                            rope_thetas.push((key, value));
                        }
                    }
                    _ => {}
                }
            }
        } else {
            skip_value(&mut file, value_type, 0)?;
        }
    }
    validate_alignment(alignment)?;

    let mut tensors = Vec::with_capacity(header.tensor_count as usize);
    let mut parameter_count = 0u64;
    for _ in 0..header.tensor_count {
        let name = read_string(&mut file)?;
        let dimensions_count = read_u32(&mut file)?;
        if dimensions_count > 4 {
            bail!("tensor {name} has too many dimensions");
        }
        let mut dimensions = Vec::with_capacity(dimensions_count as usize);
        let mut tensor_parameters = 1u64;
        for _ in 0..dimensions_count {
            let dimension = read_u64(&mut file)?;
            tensor_parameters = tensor_parameters
                .checked_mul(dimension)
                .context("GGUF parameter count exceeds u64")?;
            dimensions.push(dimension);
        }
        parameter_count = parameter_count
            .checked_add(tensor_parameters)
            .context("GGUF parameter count exceeds u64")?;
        let type_code = read_u32(&mut file)?;
        let offset = read_u64(&mut file)?;
        if offset % alignment != 0 {
            bail!("misaligned offset in tensor {name}");
        }
        tensors.push(GgufTensor {
            layer: layer_from_name(&name),
            name,
            dimensions,
            type_code,
            offset,
            byte_size: None,
            stored_size: 0,
        });
    }

    let data_offset = align_up(file.stream_position()?, alignment)?;
    if data_offset > file_size {
        bail!("GGUF is truncated before the tensor area");
    }
    let data_size = file_size - data_offset;
    let offsets: Vec<u64> = tensors.iter().map(|tensor| tensor.offset).collect();
    let mut sorted_offsets = offsets.clone();
    sorted_offsets.sort_unstable();
    if sorted_offsets.windows(2).any(|pair| pair[0] == pair[1]) {
        bail!("GGUF contains tensors overlapping at the same offset");
    }
    for tensor in &mut tensors {
        if tensor.offset >= data_size {
            bail!("offset is outside the file for tensor {}", tensor.name);
        }
        let stored_size = offsets
            .iter()
            .filter(|offset| **offset > tensor.offset)
            .min()
            .copied()
            .unwrap_or(data_size)
            - tensor.offset;
        if stored_size == 0 {
            bail!("tensor {} has empty storage", tensor.name);
        }
        let byte_size = gguf_size::tensor_byte_size(&tensor.dimensions, tensor.type_code)?;
        if let Some(byte_size) = byte_size
            && byte_size > stored_size
        {
            bail!(
                "tensor {} exceeds GGUF space: expected {byte_size}, available {stored_size}",
                tensor.name
            );
        }
        tensor.byte_size = byte_size;
        tensor.stored_size = stored_size;
    }

    let architecture_key = architecture
        .as_deref()
        .map(|value| format!("{value}.block_count"));
    let layers = select_metadata_value(&block_counts, architecture_key.as_deref())
        .or_else(|| {
            tensors
                .iter()
                .filter_map(|tensor| tensor.layer)
                .max()
                .map(|value| u64::from(value) + 1)
        })
        .and_then(|value| u32::try_from(value).ok());
    let context_key = architecture
        .as_deref()
        .map(|value| format!("{value}.context_length"));
    let context_length = select_metadata_value(&context_lengths, context_key.as_deref())
        .and_then(|value| u32::try_from(value).ok());
    let hidden_key = architecture
        .as_deref()
        .map(|value| format!("{value}.embedding_length"));
    let hidden_size = select_metadata_value(&hidden_sizes, hidden_key.as_deref())
        .and_then(|value| u32::try_from(value).ok());
    let architecture_prefix = architecture.as_deref().unwrap_or_default();
    let attention_heads = select_metadata_value(
        &attention_heads,
        Some(&format!("{architecture_prefix}.attention.head_count")),
    )
    .and_then(|value| u32::try_from(value).ok());
    let kv_heads = select_metadata_value(
        &kv_heads,
        Some(&format!("{architecture_prefix}.attention.head_count_kv")),
    )
    .and_then(|value| u32::try_from(value).ok());
    let intermediate_size = select_metadata_value(
        &intermediate_sizes,
        Some(&format!("{architecture_prefix}.feed_forward_length")),
    )
    .and_then(|value| u32::try_from(value).ok());
    let rope_dimension = select_metadata_value(
        &rope_dimensions,
        Some(&format!("{architecture_prefix}.rope.dimension_count")),
    )
    .and_then(|value| u32::try_from(value).ok());
    let vocab_size = vocab_sizes
        .first()
        .map(|(_, value)| *value)
        .and_then(|value| u32::try_from(value).ok())
        .or_else(|| infer_vocab_size(&tensors, hidden_size));
    let expert_count = expert_counts
        .first()
        .map(|(_, value)| *value)
        .and_then(|value| u32::try_from(value).ok());
    let experts_used = experts_used
        .first()
        .map(|(_, value)| *value)
        .and_then(|value| u32::try_from(value).ok());

    Ok(GgufInspection {
        header,
        architecture,
        layers,
        context_length,
        hidden_size,
        attention_heads,
        kv_heads,
        intermediate_size,
        rope_dimension,
        vocab_size,
        expert_count,
        experts_used,
        norm_epsilon: norm_epsilons.first().map(|(_, value)| *value),
        rope_theta: rope_thetas.first().map(|(_, value)| *value),
        tokenizer: match (tokenizer_model, tokenizer_tokens) {
            (Some(model), Some(tokens)) => Some(TokenizerData {
                model,
                tokens,
                merges: tokenizer_merges.unwrap_or_default(),
                bos_token_id: tokenizer_bos,
                eos_token_id: tokenizer_eos,
            }),
            _ => None,
        },
        alignment,
        data_offset,
        parameter_count,
        tensors,
    })
}

pub fn transformer_config(inspection: &GgufInspection) -> Option<TransformerModelConfig> {
    Some(TransformerModelConfig {
        architecture: inspection.architecture.clone()?,
        layers: inspection.layers?,
        hidden_size: inspection.hidden_size?,
        attention_heads: inspection.attention_heads?,
        kv_heads: inspection.kv_heads.unwrap_or(inspection.attention_heads?),
        intermediate_size: inspection.intermediate_size?,
        rope_dimension: inspection
            .rope_dimension
            .unwrap_or(inspection.hidden_size? / inspection.attention_heads?),
        vocab_size: inspection.vocab_size?,
        context_length: inspection.context_length.unwrap_or(4096),
        expert_count: inspection.expert_count,
        experts_used: inspection.experts_used,
        norm_epsilon: inspection.norm_epsilon.unwrap_or(1e-5),
        rope_theta: inspection.rope_theta.unwrap_or(10_000.0),
    })
}

/// Estimates active parameters per token using expert tensors.
/// Shared tensors remain active; only `_exps` groups are reduced by the
/// `experts_used / expert_count` ratio.
pub fn active_parameter_count(inspection: &GgufInspection) -> Option<u64> {
    let expert_count = u64::from(inspection.expert_count?);
    let experts_used = u64::from(inspection.experts_used?.min(inspection.expert_count?));
    if expert_count == 0 || experts_used == 0 || inspection.parameter_count == 0 {
        return None;
    }
    let expert_parameters = inspection
        .tensors
        .iter()
        .filter(|tensor| tensor.name.contains("ffn_") && tensor.name.contains("_exps"))
        .try_fold(0u64, |total, tensor| {
            tensor
                .dimensions
                .iter()
                .try_fold(1u64, |product, dimension| product.checked_mul(*dimension))
                .and_then(|parameters| total.checked_add(parameters))
        })?;
    inspection
        .parameter_count
        .checked_sub(expert_parameters)?
        .checked_add(
            expert_parameters
                .checked_mul(experts_used)?
                .checked_div(expert_count)?,
        )
}

/// Actual bytes per layer from tensors. Tensors outside layers
/// (embeddings, final norm, LM head) are assigned to the first and last
/// layers, where these structures reside in the pipeline.
pub fn layer_byte_sizes(inspection: &GgufInspection, layers: u32) -> Option<Vec<u64>> {
    if layers == 0 {
        return None;
    }
    let mut sizes = vec![0u64; layers as usize];
    let mut unassigned = 0u64;
    for tensor in &inspection.tensors {
        let bytes = tensor.byte_size.unwrap_or(tensor.stored_size);
        match tensor.layer {
            Some(layer) if (layer as usize) < sizes.len() => sizes[layer as usize] += bytes,
            _ => unassigned += bytes,
        }
    }
    if sizes.iter().all(|size| *size == 0) {
        return None;
    }
    let head = unassigned / 2;
    sizes[0] += head;
    *sizes.last_mut()? += unassigned - head;
    Some(sizes)
}

fn is_relevant_key(key: &str) -> bool {
    key == "general.architecture"
        || key == "general.alignment"
        || key == "tokenizer.ggml.vocab_size"
        || key == "tokenizer.ggml.model"
        || key == "tokenizer.ggml.bos_token_id"
        || key == "tokenizer.ggml.eos_token_id"
        || key.ends_with(".block_count")
        || key.ends_with(".context_length")
        || key.ends_with(".embedding_length")
        || key.ends_with(".attention.head_count")
        || key.ends_with(".attention.head_count_kv")
        || key.ends_with(".feed_forward_length")
        || key.ends_with(".rope.dimension_count")
        || key.ends_with(".expert_count")
        || key.ends_with(".expert_used_count")
        || key.ends_with(".attention.layer_norm_rms_epsilon")
        || key.ends_with(".attention.layer_norm_epsilon")
        || key.ends_with(".rope.freq_base")
}

fn scalar_string(value: Scalar) -> Option<String> {
    match value {
        Scalar::String(value) => Some(value),
        _ => None,
    }
}

fn scalar_u64(value: Scalar) -> Option<u64> {
    match value {
        Scalar::Unsigned(value) => Some(value),
        Scalar::Signed(value) if value >= 0 => Some(value as u64),
        _ => None,
    }
}

fn scalar_f32(value: Scalar) -> Option<f32> {
    match value {
        Scalar::Float(value) => Some(value),
        Scalar::Double(value) => Some(value as f32),
        Scalar::Unsigned(value) => Some(value as f32),
        Scalar::Signed(value) => Some(value as f32),
        Scalar::String(_) => None,
    }
}

fn infer_vocab_size(tensors: &[GgufTensor], hidden_size: Option<u32>) -> Option<u32> {
    let hidden_size = u64::from(hidden_size?);
    tensors
        .iter()
        .find(|tensor| tensor.name == "token_embd.weight")
        .and_then(|tensor| {
            (tensor.dimensions.first().copied() == Some(hidden_size))
                .then_some(*tensor.dimensions.get(1)?)
        })
        .and_then(|value| u32::try_from(value).ok())
}

fn select_metadata_value(values: &[(String, u64)], preferred: Option<&str>) -> Option<u64> {
    preferred
        .and_then(|key| {
            values
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| *value)
        })
        .or_else(|| values.first().map(|(_, value)| *value))
}

fn layer_from_name(name: &str) -> Option<u32> {
    name.split('.')
        .collect::<Vec<_>>()
        .windows(2)
        .find_map(|window| {
            matches!(window[0], "blk" | "block")
                .then(|| window[1].parse().ok())
                .flatten()
        })
}

fn validate_alignment(alignment: u64) -> Result<()> {
    if alignment < 8 || !alignment.is_multiple_of(8) || alignment > 1 << 20 {
        bail!("invalid GGUF alignment: {alignment}");
    }
    Ok(())
}

fn align_up(value: u64, alignment: u64) -> Result<u64> {
    let remainder = value % alignment;
    value
        .checked_add((alignment - remainder) % alignment)
        .context("GGUF offset exceeds u64")
}

#[cfg(test)]
#[path = "gguf_tests.rs"]
mod tests;
