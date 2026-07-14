mod cache;
mod ops;
mod quant;

use bymesh_protocol::{LoadedTensor, ShardStore, TransformerModelConfig};
use cache::KvCache;
use ops::{attention, matvec_tensor, rms_norm, silu, softmax};
use quant::tensor_values;
use std::{collections::HashMap, sync::Mutex};
use thiserror::Error;
use uuid::Uuid;

#[derive(Debug, Error)]
pub(crate) enum TransformerError {
    #[error("manifest does not contain Transformer configuration")]
    MissingConfig,
    #[error("Transformer frame requires FP32 dtype and a non-empty activation")]
    InvalidFrame,
    #[error("missing Transformer tensor: {0}")]
    MissingTensor(String),
    #[error("unsupported Transformer tensor: {name} (GGML type {type_code})")]
    UnsupportedTensor { name: String, type_code: u32 },
    #[error("invalid Transformer tensor: {0}")]
    InvalidTensor(String),
    #[error("Transformer state unavailable")]
    State,
}

pub(crate) struct Executor {
    config: TransformerModelConfig,
    tensors: HashMap<String, LoadedTensor>,
    sessions: Mutex<HashMap<Uuid, KvCache>>,
}

impl Executor {
    pub(crate) fn new(store: ShardStore) -> Result<Self, TransformerError> {
        let config = store
            .manifest
            .transformer_config
            .clone()
            .ok_or(TransformerError::MissingConfig)?;
        let tensors = store
            .shards
            .iter()
            .flat_map(|shard| shard.tensors.iter().cloned())
            .map(|tensor| (tensor.name.clone(), tensor))
            .collect();
        Ok(Self {
            config,
            tensors,
            sessions: Mutex::new(HashMap::new()),
        })
    }

    pub(crate) fn execute(
        &self,
        session_id: Uuid,
        first_layer: u32,
        last_layer: u32,
        rows: usize,
        hidden: usize,
        input: &[f32],
    ) -> Result<Vec<f32>, TransformerError> {
        if rows == 0 || hidden != self.config.hidden_size as usize || input.len() != rows * hidden {
            return Err(TransformerError::InvalidFrame);
        }
        let mut sessions = self.sessions.lock().map_err(|_| TransformerError::State)?;
        let cache = sessions
            .entry(session_id)
            .or_insert_with(|| KvCache::new(self.config.layers as usize));
        if cache.layer_count() != self.config.layers as usize {
            return Err(TransformerError::State);
        }
        self.run_layers(cache, first_layer, last_layer, rows, input.to_vec())
    }

    pub(crate) fn execute_token_ids(
        &self,
        session_id: Uuid,
        first_layer: u32,
        last_layer: u32,
        token_ids: &[u32],
    ) -> Result<Vec<f32>, TransformerError> {
        if token_ids.is_empty() {
            return Err(TransformerError::InvalidFrame);
        }
        let mut sessions = self.sessions.lock().map_err(|_| TransformerError::State)?;
        let cache = sessions
            .entry(session_id)
            .or_insert_with(|| KvCache::new(self.config.layers as usize));
        let hidden = self.embed_tokens(token_ids)?;
        self.run_layers(cache, first_layer, last_layer, token_ids.len(), hidden)
    }

    pub(crate) fn generate_logits(
        &self,
        session_id: Uuid,
        token_ids: &[u32],
    ) -> Result<Vec<f32>, TransformerError> {
        let hidden = self.execute_token_ids(
            session_id,
            0,
            self.config.layers.saturating_sub(1),
            token_ids,
        )?;
        self.project_logits(&hidden, token_ids.len())
    }

    pub(crate) fn project_logits(
        &self,
        hidden: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, TransformerError> {
        let hidden_size = self.config.hidden_size as usize;
        if rows == 0 || hidden.len() != rows * hidden_size {
            return Err(TransformerError::InvalidFrame);
        }
        let norm = self.vector("output_norm.weight")?;
        let normalized = rms_norm(hidden, rows, hidden_size, &norm, self.config.norm_epsilon)?;
        let output = self
            .tensors
            .get("output.weight")
            .or_else(|| self.tensors.get("token_embd.weight"))
            .ok_or_else(|| TransformerError::MissingTensor("output.weight".into()))?;
        let vocab = self.config.vocab_size as usize;
        if output.dimensions.len() != 2
            || output.dimensions[0] != hidden_size as u64
            || output.dimensions[1] != vocab as u64
        {
            return Err(TransformerError::InvalidTensor("output.weight".into()));
        }
        matvec_tensor(output, rows, hidden_size, vocab, &normalized)
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.config.vocab_size as usize
    }

    fn run_layers(
        &self,
        cache: &mut KvCache,
        first_layer: u32,
        last_layer: u32,
        rows: usize,
        mut hidden_states: Vec<f32>,
    ) -> Result<Vec<f32>, TransformerError> {
        if cache.sequence_length() + rows > self.config.context_length as usize {
            return Err(TransformerError::InvalidFrame);
        }
        for layer in first_layer..=last_layer {
            if layer >= self.config.layers {
                return Err(TransformerError::InvalidTensor(format!(
                    "layer {layer} is outside {}",
                    self.config.layers
                )));
            }
            hidden_states = self.forward_layer(layer as usize, rows, hidden_states, cache)?;
        }
        Ok(hidden_states)
    }

    fn embed_tokens(&self, token_ids: &[u32]) -> Result<Vec<f32>, TransformerError> {
        let tensor = self.tensor("token_embd.weight")?;
        let hidden = self.config.hidden_size as usize;
        let vocab = self.config.vocab_size as usize;
        if tensor.dimensions != vec![hidden as u64, vocab as u64] {
            return Err(TransformerError::InvalidTensor("token_embd.weight".into()));
        }
        let values = tensor_values(tensor)?;
        let mut output = Vec::with_capacity(token_ids.len() * hidden);
        for token in token_ids {
            let token = usize::try_from(*token).map_err(|_| TransformerError::InvalidFrame)?;
            if token >= vocab {
                return Err(TransformerError::InvalidFrame);
            }
            output.extend_from_slice(&values[token * hidden..(token + 1) * hidden]);
        }
        Ok(output)
    }

    fn forward_layer(
        &self,
        layer: usize,
        rows: usize,
        mut hidden: Vec<f32>,
        cache: &mut KvCache,
    ) -> Result<Vec<f32>, TransformerError> {
        let prefix = format!("blk.{layer}");
        let norm = self.vector(&format!("{prefix}.attn_norm.weight"))?;
        let normalized = rms_norm(
            &hidden,
            rows,
            self.config.hidden_size as usize,
            &norm,
            self.config.norm_epsilon,
        )?;
        let q = self.project(&format!("{prefix}.attn_q.weight"), &normalized, rows)?;
        let k = self.project(&format!("{prefix}.attn_k.weight"), &normalized, rows)?;
        let v = self.project(&format!("{prefix}.attn_v.weight"), &normalized, rows)?;
        let attended = attention(
            &q,
            &k,
            &v,
            rows,
            self.config.hidden_size as usize,
            self.config.kv_heads as usize * self.head_dimension(),
            self.config.attention_heads as usize,
            self.config.kv_heads as usize,
            self.head_dimension(),
            self.config.rope_dimension as usize,
            self.config.rope_theta,
            cache.layer_mut(layer)?,
        )?;
        let output = self.project(&format!("{prefix}.attn_output.weight"), &attended, rows)?;
        add_in_place(&mut hidden, &output);

        let norm = self.vector(&format!("{prefix}.ffn_norm.weight"))?;
        let normalized = rms_norm(
            &hidden,
            rows,
            self.config.hidden_size as usize,
            &norm,
            self.config.norm_epsilon,
        )?;
        let feed_forward = self.feed_forward(layer, rows, &normalized)?;
        add_in_place(&mut hidden, &feed_forward);
        Ok(hidden)
    }

    fn feed_forward(
        &self,
        layer: usize,
        rows: usize,
        input: &[f32],
    ) -> Result<Vec<f32>, TransformerError> {
        let prefix = format!("blk.{layer}");
        if self
            .tensors
            .contains_key(&format!("{prefix}.ffn_gate.weight"))
        {
            let gate = self.project(&format!("{prefix}.ffn_gate.weight"), input, rows)?;
            let up = self.project(&format!("{prefix}.ffn_up.weight"), input, rows)?;
            let activated = gate
                .into_iter()
                .zip(up)
                .map(|(gate, up)| silu(gate) * up)
                .collect::<Vec<_>>();
            return self.project(&format!("{prefix}.ffn_down.weight"), &activated, rows);
        }
        self.moe_feed_forward(&prefix, rows, input)
    }

    fn project(
        &self,
        name: &str,
        input: &[f32],
        rows: usize,
    ) -> Result<Vec<f32>, TransformerError> {
        let tensor = self.tensor(name)?;
        let input_dim = tensor.dimensions.first().copied().unwrap_or_default() as usize;
        let output_dim = tensor.dimensions.get(1).copied().unwrap_or_default() as usize;
        if input_dim == 0 || output_dim == 0 || input.len() != rows * input_dim {
            return Err(TransformerError::InvalidTensor(name.into()));
        }
        matvec_tensor(tensor, rows, input_dim, output_dim, input)
    }

    fn vector(&self, name: &str) -> Result<Vec<f32>, TransformerError> {
        let tensor = self.tensor(name)?;
        if tensor.dimensions.len() != 1 {
            return Err(TransformerError::InvalidTensor(name.into()));
        }
        tensor_values(tensor)
    }

    fn tensor(&self, name: &str) -> Result<&LoadedTensor, TransformerError> {
        self.tensors
            .get(name)
            .ok_or_else(|| TransformerError::MissingTensor(name.into()))
    }

    fn head_dimension(&self) -> usize {
        self.config.hidden_size as usize / self.config.attention_heads as usize
    }

    fn moe_feed_forward(
        &self,
        prefix: &str,
        rows: usize,
        input: &[f32],
    ) -> Result<Vec<f32>, TransformerError> {
        let experts = self.config.expert_count.ok_or_else(|| {
            TransformerError::MissingTensor(format!("{prefix}.ffn_gate_inp.weight"))
        })? as usize;
        let active = self
            .config
            .experts_used
            .unwrap_or(1)
            .max(1)
            .min(experts as u32) as usize;
        let router = self.project(&format!("{prefix}.ffn_gate_inp.weight"), input, rows)?;
        let up = self.tensor(&format!("{prefix}.ffn_up_exps.weight"))?;
        let gate = self.tensor(&format!("{prefix}.ffn_gate_exps.weight"))?;
        let down = self.tensor(&format!("{prefix}.ffn_down_exps.weight"))?;
        let hidden = self.config.hidden_size as usize;
        let intermediate = self.config.intermediate_size as usize;
        let expected_up = hidden * intermediate * experts;
        let expected_down = intermediate * hidden * experts;
        if tensor_elements(up) != Some(expected_up)
            || tensor_elements(gate) != Some(expected_up)
            || tensor_elements(down) != Some(expected_down)
        {
            return Err(TransformerError::InvalidTensor(format!(
                "incompatible MoE dimensions in {prefix}"
            )));
        }
        let up_values = tensor_values(up)?;
        let gate_values = tensor_values(gate)?;
        let down_values = tensor_values(down)?;
        let mut output = vec![0.0; rows * hidden];
        for row in 0..rows {
            let selected = top_k(&router[row * experts..(row + 1) * experts], active);
            let mut route_weights = selected.iter().map(|(_, value)| *value).collect::<Vec<_>>();
            softmax(&mut route_weights);
            for ((expert, _), route_weight) in selected.into_iter().zip(route_weights) {
                let mut activated = vec![0.0; intermediate];
                for (out, slot) in activated.iter_mut().enumerate() {
                    let mut gate_sum = 0.0;
                    let mut up_sum = 0.0;
                    for input_index in 0..hidden {
                        let offset =
                            moe_offset(up, expert, out, input_index, experts, intermediate, hidden);
                        let value = input[row * hidden + input_index];
                        gate_sum += value * gate_values[offset];
                        up_sum += value * up_values[offset];
                    }
                    *slot = silu(gate_sum) * up_sum;
                }
                for output_index in 0..hidden {
                    let mut sum = 0.0;
                    for (input_index, value) in activated.iter().enumerate() {
                        let offset = moe_offset(
                            down,
                            expert,
                            output_index,
                            input_index,
                            experts,
                            hidden,
                            intermediate,
                        );
                        sum += value * down_values[offset];
                    }
                    output[row * hidden + output_index] += route_weight * sum;
                }
            }
        }
        Ok(output)
    }

    #[allow(dead_code)]
    pub(crate) fn clear_session(&self, session_id: Uuid) -> Result<(), TransformerError> {
        self.sessions
            .lock()
            .map_err(|_| TransformerError::State)?
            .remove(&session_id);
        Ok(())
    }

    pub(crate) fn rollback_session(
        &self,
        session_id: Uuid,
        kv_length: usize,
    ) -> Result<(), TransformerError> {
        let mut sessions = self.sessions.lock().map_err(|_| TransformerError::State)?;
        let cache = sessions
            .get_mut(&session_id)
            .ok_or(TransformerError::State)?;
        cache.truncate(kv_length)
    }
}

fn tensor_elements(tensor: &LoadedTensor) -> Option<usize> {
    tensor
        .dimensions
        .iter()
        .try_fold(1usize, |total, dimension| {
            total.checked_mul(usize::try_from(*dimension).ok()?)
        })
}

fn moe_offset(
    tensor: &LoadedTensor,
    expert: usize,
    output: usize,
    input: usize,
    experts: usize,
    outputs: usize,
    inputs: usize,
) -> usize {
    if tensor.dimensions.len() >= 3 {
        expert * outputs * inputs + output * inputs + input
    } else {
        output * experts * inputs + expert * inputs + input
    }
}

fn add_in_place(left: &mut [f32], right: &[f32]) {
    for (left, right) in left.iter_mut().zip(right) {
        *left += right;
    }
}

fn top_k(values: &[f32], count: usize) -> Vec<(usize, f32)> {
    let mut indices = (0..values.len()).collect::<Vec<_>>();
    indices.sort_unstable_by(|left, right| {
        values[*right]
            .partial_cmp(&values[*left])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    indices
        .into_iter()
        .take(count)
        .map(|index| (index, values[index]))
        .collect()
}
