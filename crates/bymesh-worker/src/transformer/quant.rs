use super::TransformerError;
use bymesh_protocol::LoadedTensor;

pub(super) fn tensor_values(tensor: &LoadedTensor) -> Result<Vec<f32>, TransformerError> {
    match tensor.type_code {
        0 => f32_values(tensor),
        1 => decode_blocks(&tensor.payload, 2, 1, |block, output| {
            output.push(f16(block, 0));
        }),
        2 => decode_blocks(&tensor.payload, 18, 32, |block, output| {
            let scale = f16(block, 0);
            for index in 0..16 {
                output.push(scale * ((block[2 + index] & 0x0f) as f32 - 8.0));
            }
            for index in 0..16 {
                output.push(scale * ((block[2 + index] >> 4) as f32 - 8.0));
            }
        }),
        3 => decode_blocks(&tensor.payload, 20, 32, |block, output| {
            let scale = f16(block, 0);
            let minimum = f16(block, 2);
            for index in 0..16 {
                output.push(scale * (block[4 + index] & 0x0f) as f32 + minimum);
            }
            for index in 0..16 {
                output.push(scale * (block[4 + index] >> 4) as f32 + minimum);
            }
        }),
        6 => decode_blocks(&tensor.payload, 22, 32, |block, output| {
            let scale = f16(block, 0);
            for index in 0..16 {
                let high = ((block[18 + index / 8] >> (index % 8)) & 1) << 4;
                output.push(scale * ((block[2 + index] & 0x0f) | high) as f32 - 16.0 * scale);
            }
            for index in 0..16 {
                let high = ((block[18 + index / 8] >> ((index % 8) + 4)) & 1) << 4;
                output.push(scale * ((block[2 + index] >> 4) | high) as f32 - 16.0 * scale);
            }
        }),
        7 => decode_blocks(&tensor.payload, 24, 32, |block, output| {
            let scale = f16(block, 0);
            let minimum = f16(block, 2);
            for index in 0..16 {
                let high = ((block[20 + index / 8] >> (index % 8)) & 1) << 4;
                output.push(scale * ((block[4 + index] & 0x0f) | high) as f32 + minimum);
            }
            for index in 0..16 {
                let high = ((block[20 + index / 8] >> ((index % 8) + 4)) & 1) << 4;
                output.push(scale * ((block[4 + index] >> 4) | high) as f32 + minimum);
            }
        }),
        8 => decode_blocks(&tensor.payload, 34, 32, |block, output| {
            let scale = f16(block, 0);
            output.extend(block[2..].iter().map(|value| scale * *value as i8 as f32));
        }),
        9 => decode_blocks(&tensor.payload, 36, 32, |block, output| {
            let scale = f16(block, 0);
            output.extend(block[4..].iter().map(|value| scale * *value as i8 as f32));
        }),
        10 => decode_q2_k(&tensor.payload),
        11 => decode_q3_k(&tensor.payload),
        12 => decode_q4_k(&tensor.payload),
        13 => decode_q5_k(&tensor.payload),
        14 => decode_q6_k(&tensor.payload),
        15 => decode_q8_k(&tensor.payload),
        20 => decode_iq4_nl(&tensor.payload),
        23 => decode_iq4_xs(&tensor.payload),
        34 => decode_tq1_0(&tensor.payload),
        35 => decode_tq2_0(&tensor.payload),
        39 => decode_mxfp4(&tensor.payload),
        type_code => Err(TransformerError::UnsupportedTensor {
            name: tensor.name.clone(),
            type_code,
        }),
    }
}

fn f32_values(tensor: &LoadedTensor) -> Result<Vec<f32>, TransformerError> {
    if !tensor.payload.len().is_multiple_of(4) {
        return Err(TransformerError::InvalidTensor(tensor.name.clone()));
    }
    Ok(tensor
        .payload
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("chunk has four bytes")))
        .collect())
}

fn decode_blocks<F>(
    payload: &[u8],
    block_bytes: usize,
    values_per_block: usize,
    mut decode: F,
) -> Result<Vec<f32>, TransformerError>
where
    F: FnMut(&[u8], &mut Vec<f32>),
{
    if !payload.len().is_multiple_of(block_bytes) {
        return Err(TransformerError::InvalidTensor(
            "quantized payload is truncated".into(),
        ));
    }
    let mut output = Vec::with_capacity(payload.len() / block_bytes * values_per_block);
    for block in payload.chunks_exact(block_bytes) {
        decode(block, &mut output);
    }
    Ok(output)
}

fn decode_q4_k(payload: &[u8]) -> Result<Vec<f32>, TransformerError> {
    decode_blocks(payload, 144, 256, |block, output| {
        let scale = f16(block, 0);
        let minimum = f16(block, 2);
        let scales = &block[4..16];
        let quants = &block[16..];
        for group in 0..4 {
            let (scale_a, min_a) = scale_min(group * 2, scales);
            let (scale_b, min_b) = scale_min(group * 2 + 1, scales);
            let d_a = scale * scale_a as f32;
            let d_b = scale * scale_b as f32;
            let m_a = minimum * min_a as f32;
            let m_b = minimum * min_b as f32;
            let start = group * 32;
            for index in 0..32 {
                output.push(d_a * (quants[start + index] & 0x0f) as f32 - m_a);
            }
            for index in 0..32 {
                output.push(d_b * (quants[start + index] >> 4) as f32 - m_b);
            }
        }
    })
}

fn decode_q2_k(payload: &[u8]) -> Result<Vec<f32>, TransformerError> {
    decode_blocks(payload, 84, 256, |block, output| {
        let d = f16(block, 80);
        let minimum = f16(block, 82);
        let scales = &block[..16];
        let quants = &block[16..80];
        let mut scale_index = 0;
        for quant_offset in [0usize, 32] {
            for shift in (0..8).step_by(2) {
                let scale_a = scales[scale_index];
                let scale_b = scales[scale_index + 1];
                let d_a = d * (scale_a & 0x0f) as f32;
                let d_b = d * (scale_b & 0x0f) as f32;
                let m_a = minimum * (scale_a >> 4) as f32;
                let m_b = minimum * (scale_b >> 4) as f32;
                for index in 0..16 {
                    output.push(d_a * ((quants[quant_offset + index] >> shift) & 3) as f32 - m_a);
                }
                for index in 0..16 {
                    output.push(
                        d_b * ((quants[quant_offset + 16 + index] >> shift) & 3) as f32 - m_b,
                    );
                }
                scale_index += 2;
            }
        }
    })
}

fn decode_q3_k(payload: &[u8]) -> Result<Vec<f32>, TransformerError> {
    decode_blocks(payload, 110, 256, |block, output| {
        let d = f16(block, 108);
        let mut packed = [0u32; 3];
        for (index, value) in packed.iter_mut().enumerate() {
            let start = index * 4;
            *value = u32::from_le_bytes(block[start..start + 4].try_into().expect("four bytes"));
        }
        let tmp = packed[2];
        let scales = [
            (packed[0] & 0x0f0f0f0f) | ((tmp & 0x03030303) << 4),
            (packed[1] & 0x0f0f0f0f) | (((tmp >> 2) & 0x03030303) << 4),
            ((packed[0] >> 4) & 0x0f0f0f0f) | (((tmp >> 4) & 0x03030303) << 4),
            ((packed[1] >> 4) & 0x0f0f0f0f) | (((tmp >> 6) & 0x03030303) << 4),
        ];
        let scales = scales
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .map(|value| value as i8 - 32)
            .collect::<Vec<_>>();
        let quants = &block[12..76];
        let high = &block[76..108];
        let mut high_mask = 1u8;
        let mut scale_index = 0;
        for quant_offset in [0usize, 32] {
            for shift in (0..8).step_by(2) {
                let scale_a = d * scales[scale_index] as f32;
                let scale_b = d * scales[scale_index + 1] as f32;
                for index in 0..16 {
                    let low = ((quants[quant_offset + index] >> shift) & 3) as i8;
                    let high_bit = if high[index] & high_mask != 0 { 0 } else { 4 };
                    output.push(scale_a * (low - high_bit) as f32);
                }
                for index in 0..16 {
                    let low = ((quants[quant_offset + 16 + index] >> shift) & 3) as i8;
                    let high_bit = if high[16 + index] & high_mask != 0 {
                        0
                    } else {
                        4
                    };
                    output.push(scale_b * (low - high_bit) as f32);
                }
                high_mask <<= 1;
                scale_index += 2;
            }
        }
    })
}

fn decode_q8_k(payload: &[u8]) -> Result<Vec<f32>, TransformerError> {
    decode_blocks(payload, 292, 256, |block, output| {
        let scale = f32::from_le_bytes(block[..4].try_into().expect("four bytes"));
        output.extend(
            block[4..260]
                .iter()
                .map(|value| scale * *value as i8 as f32),
        );
    })
}

fn decode_iq4_nl(payload: &[u8]) -> Result<Vec<f32>, TransformerError> {
    const VALUES: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    decode_blocks(payload, 18, 32, |block, output| {
        let scale = f16(block, 0);
        for index in 0..16 {
            output.push(scale * VALUES[(block[2 + index] & 0x0f) as usize] as f32);
        }
        for index in 0..16 {
            output.push(scale * VALUES[(block[2 + index] >> 4) as usize] as f32);
        }
    })
}

fn decode_iq4_xs(payload: &[u8]) -> Result<Vec<f32>, TransformerError> {
    const VALUES: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    decode_blocks(payload, 136, 256, |block, output| {
        let scale = f16(block, 0);
        let high_scales = u16::from_le_bytes([block[2], block[3]]);
        let low_scales = &block[4..8];
        let quants = &block[8..];
        for block_index in 0..8 {
            let packed = low_scales[block_index / 2] >> (4 * (block_index % 2));
            let scale_index =
                (packed & 0x0f) | ((((high_scales >> (2 * block_index)) & 3) as u8) << 4);
            let delta = scale * (scale_index as i8 - 32) as f32;
            let offset = block_index * 16;
            for index in 0..16 {
                output.push(delta * VALUES[(quants[offset + index] & 0x0f) as usize] as f32);
            }
            for index in 0..16 {
                output.push(delta * VALUES[(quants[offset + index] >> 4) as usize] as f32);
            }
        }
    })
}

fn decode_tq1_0(payload: &[u8]) -> Result<Vec<f32>, TransformerError> {
    const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];
    decode_blocks(payload, 54, 256, |block, output| {
        let scale = f16(block, 52);
        for offset in [0usize, 32] {
            let count = if offset == 0 { 32 } else { 16 };
            for power in POW3.iter().take(5) {
                for index in 0..count {
                    let value = u16::from(block[offset + index]) * u16::from(*power);
                    output.push(((((value * 3) >> 8) as i16) - 1) as f32 * scale);
                }
            }
        }
        for power in POW3.iter().take(4) {
            for byte in &block[48..52] {
                let value = u16::from(*byte) * u16::from(*power);
                output.push(((((value * 3) >> 8) as i16) - 1) as f32 * scale);
            }
        }
    })
}

fn decode_tq2_0(payload: &[u8]) -> Result<Vec<f32>, TransformerError> {
    decode_blocks(payload, 66, 256, |block, output| {
        let scale = f16(block, 64);
        for offset in [0usize, 32] {
            for shift in (0..8).step_by(2) {
                for index in 0..32 {
                    let value = ((block[offset + index] >> shift) & 3) as i8 - 1;
                    output.push(value as f32 * scale);
                }
            }
        }
    })
}

fn decode_mxfp4(payload: &[u8]) -> Result<Vec<f32>, TransformerError> {
    const VALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    decode_blocks(payload, 17, 32, |block, output| {
        let scale = e8m0_to_f32_half(block[0]);
        for index in 0..16 {
            output.push(scale * VALUES[(block[1 + index] & 0x0f) as usize] as f32);
        }
        for index in 0..16 {
            output.push(scale * VALUES[(block[1 + index] >> 4) as usize] as f32);
        }
    })
}

fn decode_q5_k(payload: &[u8]) -> Result<Vec<f32>, TransformerError> {
    decode_blocks(payload, 176, 256, |block, output| {
        let d = f16(block, 0);
        let minimum = f16(block, 2);
        let scales = &block[4..16];
        let high = &block[16..48];
        let low = &block[48..];
        let mut scale_index = 0;
        let mut high_mask_low = 1u8;
        let mut high_mask_high = 2u8;
        for low_offset in (0..128).step_by(32) {
            let (scale_a, min_a) = scale_min(scale_index, scales);
            let (scale_b, min_b) = scale_min(scale_index + 1, scales);
            let d_a = d * scale_a as f32;
            let d_b = d * scale_b as f32;
            let m_a = minimum * min_a as f32;
            let m_b = minimum * min_b as f32;
            for index in 0..32 {
                output.push(
                    d_a * ((low[low_offset + index] & 0x0f) as f32
                        + if high[index] & high_mask_low != 0 {
                            16.0
                        } else {
                            0.0
                        })
                        - m_a,
                );
            }
            for index in 0..32 {
                output.push(
                    d_b * ((low[low_offset + index] >> 4) as f32
                        + if high[index] & high_mask_high != 0 {
                            16.0
                        } else {
                            0.0
                        })
                        - m_b,
                );
            }
            scale_index += 2;
            high_mask_low <<= 2;
            high_mask_high <<= 2;
        }
    })
}

fn decode_q6_k(payload: &[u8]) -> Result<Vec<f32>, TransformerError> {
    decode_blocks(payload, 210, 256, |block, output| {
        let d = f16(block, 208);
        let low = &block[..128];
        let high = &block[128..192];
        let scales = &block[192..208];
        for base in [0usize, 128] {
            let low_offset = base / 2;
            let high_offset = base / 4;
            let scale_offset = base / 16;
            let mut values = vec![0.0; 128];
            for index in 0..32 {
                let scale_index = index / 16;
                let q1 = ((low[low_offset + index] & 0x0f) | ((high[high_offset + index] & 3) << 4))
                    as i32
                    - 32;
                let q2 = ((low[low_offset + 32 + index] & 0x0f)
                    | (((high[high_offset + index] >> 2) & 3) << 4))
                    as i32
                    - 32;
                let q3 = ((low[low_offset + index] >> 4)
                    | (((high[high_offset + index] >> 4) & 3) << 4))
                    as i32
                    - 32;
                let q4 = ((low[low_offset + 32 + index] >> 4)
                    | (((high[high_offset + index] >> 6) & 3) << 4))
                    as i32
                    - 32;
                values[index] = d * scales[scale_offset + scale_index] as i8 as f32 * q1 as f32;
                values[index + 32] =
                    d * scales[scale_offset + scale_index + 2] as i8 as f32 * q2 as f32;
                values[index + 64] =
                    d * scales[scale_offset + scale_index + 4] as i8 as f32 * q3 as f32;
                values[index + 96] =
                    d * scales[scale_offset + scale_index + 6] as i8 as f32 * q4 as f32;
            }
            output.extend(values);
        }
    })
}

fn scale_min(index: usize, packed: &[u8]) -> (u8, u8) {
    if index < 4 {
        (packed[index] & 63, packed[index + 4] & 63)
    } else {
        (
            (packed[index + 4] & 0x0f) | ((packed[index - 4] >> 6) << 4),
            (packed[index + 4] >> 4) | ((packed[index] >> 6) << 4),
        )
    }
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

fn e8m0_to_f32_half(value: u8) -> f32 {
    let bits = if value < 2 {
        0x0020_0000u32 << value
    } else {
        u32::from(value - 1) << 23
    };
    f32::from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::tensor_values;
    use bymesh_protocol::LoadedTensor;

    #[test]
    fn decodes_q4_0_block() {
        let mut payload = vec![0u8; 18];
        payload[0] = 0x00;
        payload[1] = 0x3c;
        let tensor = LoadedTensor {
            name: "q4".into(),
            layer: None,
            type_code: 2,
            payload,
            dimensions: vec![32],
        };
        let values = tensor_values(&tensor).unwrap();
        assert_eq!(values.len(), 32);
        assert!((values[0] + 8.0).abs() < 1e-6);
    }

    #[test]
    fn decodes_k_quant_blocks_without_truncation() {
        for (type_code, size, elements) in [
            (9, 36usize, 32usize),
            (10, 84, 256),
            (11, 110, 256),
            (13, 176, 256),
            (14, 210, 256),
            (15, 292, 256),
            (20, 18, 32),
            (23, 136, 256),
            (34, 54, 256),
            (35, 66, 256),
            (39, 17, 32),
        ] {
            let tensor = LoadedTensor {
                name: format!("q{type_code}"),
                layer: None,
                type_code,
                payload: vec![0; size],
                dimensions: vec![elements as u64],
            };
            assert_eq!(tensor_values(&tensor).unwrap().len(), elements);
        }
    }
}
