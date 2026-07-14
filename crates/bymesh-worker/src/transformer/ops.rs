use super::TransformerError;
use super::cache::LayerCache;
use bymesh_protocol::LoadedTensor;
use rayon::prelude::*;

pub(super) fn matvec(
    weights: &[f32],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
    input: &[f32],
) -> Result<Vec<f32>, ()> {
    if weights.len() != input_dim * output_dim || input.len() != rows * input_dim {
        return Err(());
    }
    let mut output = vec![0.0; rows * output_dim];
    // GGUF stores each projection as [output_dim, input_dim]. Keep the
    // transpose explicit here: it is bounds-checked and easy to validate
    // against reference implementations before introducing SIMD kernels.
    for row in 0..rows {
        let input_row = &input[row * input_dim..(row + 1) * input_dim];
        let output_row = &mut output[row * output_dim..(row + 1) * output_dim];
        output_row
            .par_iter_mut()
            .enumerate()
            .for_each(|(column, output)| {
                let weights_row = &weights[column * input_dim..(column + 1) * input_dim];
                *output = input_row
                    .iter()
                    .zip(weights_row)
                    .map(|(value, weight)| value * weight)
                    .sum();
            });
    }
    Ok(output)
}

pub(super) fn matvec_tensor(
    tensor: &LoadedTensor,
    rows: usize,
    input_dim: usize,
    output_dim: usize,
    input: &[f32],
) -> Result<Vec<f32>, TransformerError> {
    if tensor.type_code == 2 {
        return matvec_q4_0(&tensor.payload, rows, input_dim, output_dim, input);
    }
    let weights = super::quant::tensor_values(tensor)?;
    matvec(&weights, rows, input_dim, output_dim, input)
        .map_err(|_| TransformerError::InvalidTensor(tensor.name.clone()))
}

fn matvec_q4_0(
    payload: &[u8],
    rows: usize,
    input_dim: usize,
    output_dim: usize,
    input: &[f32],
) -> Result<Vec<f32>, TransformerError> {
    const BLOCK_VALUES: usize = 32;
    const BLOCK_BYTES: usize = 18;
    let values = input_dim.checked_mul(output_dim).ok_or_else(|| {
        TransformerError::InvalidTensor("Q4_0 dimensions exceed the limit".into())
    })?;
    let blocks = values.div_ceil(BLOCK_VALUES);
    if input.len() != rows * input_dim || payload.len() != blocks * BLOCK_BYTES {
        return Err(TransformerError::InvalidTensor(
            "Q4_0 payload is incompatible with the dimensions".into(),
        ));
    }
    let mut output = vec![0.0; rows * output_dim];
    for row in 0..rows {
        let input_row = &input[row * input_dim..(row + 1) * input_dim];
        let output_row = &mut output[row * output_dim..(row + 1) * output_dim];
        output_row
            .par_iter_mut()
            .enumerate()
            .for_each(|(column, output)| {
                let start = column * input_dim;
                let mut sum = 0.0;
                for (index, value) in input_row.iter().enumerate() {
                    let value_index = start + index;
                    let block = value_index / BLOCK_VALUES;
                    let offset = value_index % BLOCK_VALUES;
                    let byte = payload[block * BLOCK_BYTES + 2 + offset % 16];
                    let quant = if offset < 16 { byte & 0x0f } else { byte >> 4 };
                    let scale = f16(payload, block * BLOCK_BYTES);
                    sum += *value * scale * (quant as f32 - 8.0);
                }
                *output = sum;
            });
    }
    Ok(output)
}

fn f16(bytes: &[u8], offset: usize) -> f32 {
    let bits = u16::from_le_bytes([bytes[offset], bytes[offset + 1]]);
    let sign = u32::from(bits >> 15) << 31;
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = u32::from(bits & 0x03ff);
    let value = match exponent {
        0 if mantissa == 0 => sign,
        0 => {
            let mut mantissa = mantissa;
            let mut exponent = -14i32;
            while mantissa & 0x400 == 0 {
                mantissa <<= 1;
                exponent -= 1;
            }
            sign | (((exponent + 127) as u32) << 23) | ((mantissa & 0x3ff) << 13)
        }
        31 => sign | 0x7f80_0000 | (mantissa << 13),
        _ => sign | (u32::from(exponent + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(value)
}

pub(super) fn rms_norm(
    input: &[f32],
    rows: usize,
    hidden: usize,
    weight: &[f32],
    epsilon: f32,
) -> Result<Vec<f32>, TransformerError> {
    if input.len() != rows * hidden || weight.len() != hidden {
        return Err(TransformerError::InvalidFrame);
    }
    let mut output = vec![0.0; input.len()];
    for row in 0..rows {
        let start = row * hidden;
        let mean_square = input[start..start + hidden]
            .iter()
            .map(|value| value * value)
            .sum::<f32>()
            / hidden as f32;
        let inverse = (mean_square + epsilon).sqrt().recip();
        for column in 0..hidden {
            output[start + column] = input[start + column] * inverse * weight[column];
        }
    }
    Ok(output)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rows: usize,
    q_width: usize,
    kv_width: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    rope_theta: f32,
    cache: &mut LayerCache,
) -> Result<Vec<f32>, TransformerError> {
    if q.len() != rows * q_width || k.len() != rows * kv_width || v.len() != rows * kv_width {
        return Err(TransformerError::InvalidFrame);
    }
    if q_heads == 0
        || kv_heads == 0
        || !q_heads.is_multiple_of(kv_heads)
        || head_dim * q_heads != q_width
    {
        return Err(TransformerError::InvalidFrame);
    }
    let previous = cache.keys.len();
    for row in 0..rows {
        let mut key = k[row * kv_width..(row + 1) * kv_width].to_vec();
        rope(
            &mut key,
            row + previous,
            head_dim,
            rope_dim,
            rope_theta,
            kv_heads,
        );
        cache.keys.push(key);
        cache
            .values
            .push(v[row * kv_width..(row + 1) * kv_width].to_vec());
    }
    let mut output = vec![0.0; rows * q_width];
    let scale = (head_dim as f32).sqrt().recip();
    for row in 0..rows {
        let position = previous + row;
        let mut query = q[row * q_width..(row + 1) * q_width].to_vec();
        rope(
            &mut query, position, head_dim, rope_dim, rope_theta, q_heads,
        );
        for head in 0..q_heads {
            let kv_head = head / (q_heads / kv_heads);
            let q_start = head * head_dim;
            let mut scores = Vec::with_capacity(position + 1);
            for key in cache.keys.iter().take(position + 1) {
                let k_start = kv_head * head_dim;
                let dot = query[q_start..q_start + head_dim]
                    .iter()
                    .zip(&key[k_start..k_start + head_dim])
                    .map(|(left, right)| left * right)
                    .sum::<f32>();
                scores.push(dot * scale);
            }
            softmax(&mut scores);
            for (key_position, score) in scores.into_iter().enumerate() {
                let value = &cache.values[key_position];
                let v_start = kv_head * head_dim;
                for dimension in 0..head_dim {
                    output[row * q_width + q_start + dimension] +=
                        score * value[v_start + dimension];
                }
            }
        }
    }
    Ok(output)
}

fn rope(
    values: &mut [f32],
    position: usize,
    head_dim: usize,
    rope_dim: usize,
    theta: f32,
    heads: usize,
) {
    let pairs = rope_dim.min(head_dim) / 2;
    for head in 0..heads {
        let start = head * head_dim;
        for pair in 0..pairs {
            let index = pair * 2;
            let frequency = theta.powf(-(index as f32 / head_dim as f32));
            let angle = position as f32 * frequency;
            let (sin, cos) = angle.sin_cos();
            let left = values[start + index];
            let right = values[start + index + 1];
            values[start + index] = left * cos - right * sin;
            values[start + index + 1] = left * sin + right * cos;
        }
    }
}

pub(super) fn softmax(values: &mut [f32]) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0;
    for value in values.iter_mut() {
        *value = (*value - max).exp();
        total += *value;
    }
    let inverse = total.recip();
    for value in values {
        *value *= inverse;
    }
}

pub(super) fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

#[cfg(test)]
mod tests {
    use super::{attention, matvec, matvec_tensor, rms_norm};
    use crate::transformer::cache::KvCache;
    use crate::transformer::quant;
    use bymesh_protocol::LoadedTensor;

    #[test]
    fn rms_norm_normalizes_each_row() {
        let output = rms_norm(&[3.0, 4.0], 1, 2, &[1.0, 1.0], 0.0).unwrap();
        assert!((output[0] - 0.848_528).abs() < 1e-5);
        assert!((output[1] - 1.131_37).abs() < 1e-5);
    }

    #[test]
    fn matvec_keeps_gguf_output_input_layout() {
        let output = matvec(&[1.0, 2.0, 3.0, 4.0], 1, 2, 2, &[5.0, 6.0]).unwrap();
        assert_eq!(output, vec![17.0, 39.0]);
    }

    #[test]
    fn q4_0_matvec_matches_dequantized_reference() {
        let mut payload = vec![0u8; 36];
        payload[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        for (index, byte) in payload[2..18].iter_mut().enumerate() {
            *byte = ((index as u8) & 0x0f) | (((15 - index as u8) & 0x0f) << 4);
        }
        payload[18..20].copy_from_slice(&0x3c00u16.to_le_bytes());
        for (index, byte) in payload[20..36].iter_mut().enumerate() {
            let high = 14usize.saturating_sub(index) as u8;
            *byte = (((index as u8) + 1) & 0x0f) | ((high & 0x0f) << 4);
        }
        let tensor = LoadedTensor {
            name: "q4".into(),
            layer: None,
            type_code: 2,
            payload,
            dimensions: vec![32, 2],
        };
        let input = (0..32).map(|value| value as f32 / 10.0).collect::<Vec<_>>();
        let decoded = quant::tensor_values(&tensor).unwrap();
        let expected = matvec(&decoded, 1, 32, 2, &input).unwrap();
        let actual = matvec_tensor(&tensor, 1, 32, 2, &input).unwrap();
        assert_eq!(actual, expected);
    }

    #[test]
    fn attention_keeps_kv_between_tokens() {
        let mut cache = KvCache::new(1);
        let first = attention(
            &[1.0, 0.0],
            &[1.0, 0.0],
            &[2.0, 3.0],
            1,
            2,
            2,
            1,
            1,
            2,
            0,
            10_000.0,
            cache.layer_mut(0).unwrap(),
        )
        .unwrap();
        let second = attention(
            &[1.0, 0.0],
            &[1.0, 0.0],
            &[4.0, 5.0],
            1,
            2,
            2,
            1,
            1,
            2,
            0,
            10_000.0,
            cache.layer_mut(0).unwrap(),
        )
        .unwrap();
        assert_eq!(first.len(), 2);
        assert_eq!(second.len(), 2);
        assert_eq!(cache.layer_mut(0).unwrap().keys.len(), 2);
    }
}
