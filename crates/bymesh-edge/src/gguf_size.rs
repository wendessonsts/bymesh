use anyhow::{Context, Result, bail};

pub(super) fn tensor_byte_size(dimensions: &[u64], type_code: u32) -> Result<Option<u64>> {
    let elements = dimensions.iter().try_fold(1u64, |total, dimension| {
        total
            .checked_mul(*dimension)
            .context("element count exceeds u64")
    })?;
    let (type_size, block_size) = match type_code {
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
        16 => (66, 256),  // IQ2_XXS
        17 => (74, 256),  // IQ2_XS
        18 => (98, 256),  // IQ3_XXS
        19 => (50, 256),  // IQ1_S
        20 => (18, 32),   // IQ4_NL
        21 => (110, 256), // IQ3_S
        22 => (82, 256),  // IQ2_S
        23 => (136, 256), // IQ4_XS
        24 => (1, 1),
        25 => (2, 1),
        26 => (4, 1),
        27 | 28 => (8, 1),
        30 => (2, 1),
        34 => (54, 256), // TQ1_0
        35 => (66, 256), // TQ2_0
        39 => (17, 32),  // MXFP4
        _ => return Ok(None),
    };
    if block_size > 1 && dimensions.first().copied().unwrap_or(0) % block_size != 0 {
        bail!("primary dimension is not a multiple of the GGML block: type {type_code}");
    }
    let blocks = if block_size == 1 {
        elements
    } else {
        elements / block_size
    };
    Ok(Some(
        blocks
            .checked_mul(type_size)
            .context("tensor size exceeds u64")?,
    ))
}

#[cfg(test)]
mod tests {
    use super::tensor_byte_size;

    #[test]
    fn supports_iq_and_tq_block_sizes() {
        assert_eq!(tensor_byte_size(&[256], 16).unwrap(), Some(66));
        assert_eq!(tensor_byte_size(&[256], 21).unwrap(), Some(110));
        assert_eq!(tensor_byte_size(&[256], 34).unwrap(), Some(54));
        assert_eq!(tensor_byte_size(&[256], 35).unwrap(), Some(66));
    }
}
