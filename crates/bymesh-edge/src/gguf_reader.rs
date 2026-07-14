use anyhow::{Context, Result, bail};
use std::{fs::File, io::Read, path::Path};

pub(super) const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_STRING_BYTES: u64 = 1 << 20;
const MAX_ARRAY_ITEMS: u64 = 10_000_000;

#[derive(Debug)]
pub(super) enum Scalar {
    Unsigned(u64),
    Signed(i64),
    Float(f32),
    Double(f64),
    String(String),
}

pub(super) fn read_header(file: &mut File, path: &Path) -> Result<super::GgufHeader> {
    let mut magic = [0; 4];
    file.read_exact(&mut magic)
        .context("GGUF has no magic header")?;
    if &magic != b"GGUF" {
        bail!("{} is not a valid GGUF file", path.display());
    }
    let version = read_u32(file)?;
    if !(2..=3).contains(&version) {
        bail!("unsupported GGUF version: {version}");
    }
    Ok(super::GgufHeader {
        version,
        tensor_count: read_u64(file)?,
        metadata_count: read_u64(file)?,
    })
}

pub(super) fn read_scalar(file: &mut File, value_type: u32) -> Result<Option<Scalar>> {
    Ok(match value_type {
        0 => Some(Scalar::Unsigned(read_u8(file)? as u64)),
        1 => Some(Scalar::Signed(read_u8(file)? as i8 as i64)),
        2 => Some(Scalar::Unsigned(read_u16(file)? as u64)),
        3 => Some(Scalar::Signed(read_u16(file)? as i16 as i64)),
        4 => Some(Scalar::Unsigned(read_u32(file)? as u64)),
        5 => Some(Scalar::Signed(read_u32(file)? as i32 as i64)),
        6 => Some(Scalar::Float(f32::from_le_bytes(read_fixed(file)?))),
        7 => {
            read_exact(file, 1)?;
            None
        }
        8 => Some(Scalar::String(read_string(file)?)),
        9 => {
            skip_array(file, 1)?;
            None
        }
        10 => Some(Scalar::Unsigned(read_u64(file)?)),
        11 => Some(Scalar::Signed(read_u64(file)? as i64)),
        12 => Some(Scalar::Double(f64::from_le_bytes(read_fixed(file)?))),
        _ => bail!("unknown GGUF metadata type: {value_type}"),
    })
}

pub(super) fn read_string_array(file: &mut File, value_type: u32) -> Result<Vec<String>> {
    if value_type != 9 {
        bail!("tokenizer metadata must be a GGUF array");
    }
    let element_type = read_u32(file)?;
    if element_type != 8 {
        bail!("GGUF tokenizer array contains a non-string type");
    }
    let count = read_u64(file)?;
    if count > MAX_ARRAY_ITEMS {
        bail!("tokenizer array exceeds the safety limit");
    }
    (0..count).map(|_| read_string(file)).collect()
}

pub(super) fn skip_value(file: &mut File, value_type: u32, depth: u8) -> Result<()> {
    if depth > 16 {
        bail!("array GGUF aninhado demais");
    }
    match value_type {
        0 | 1 | 7 => read_exact(file, 1),
        2 | 3 => read_exact(file, 2),
        4..=6 => read_exact(file, 4),
        8 => {
            read_string(file)?;
            Ok(())
        }
        9 => skip_array(file, depth + 1),
        10..=12 => read_exact(file, 8),
        _ => bail!("unknown GGUF metadata type: {value_type}"),
    }
}

pub(super) fn read_string(file: &mut File) -> Result<String> {
    let length = read_u64(file)?;
    if length > MAX_STRING_BYTES {
        bail!("GGUF string exceeds the safety limit");
    }
    let mut bytes = vec![0; usize::try_from(length)?];
    file.read_exact(&mut bytes).context("GGUF is truncated")?;
    String::from_utf8(bytes).context("invalid UTF-8 string in GGUF")
}

fn skip_array(file: &mut File, depth: u8) -> Result<()> {
    let value_type = read_u32(file)?;
    let count = read_u64(file)?;
    if count > MAX_ARRAY_ITEMS {
        bail!("GGUF array exceeds the safety limit");
    }
    for _ in 0..count {
        skip_value(file, value_type, depth)?;
    }
    Ok(())
}

fn read_exact(file: &mut File, size: usize) -> Result<()> {
    let mut bytes = vec![0; size];
    file.read_exact(&mut bytes).context("GGUF is truncated")?;
    Ok(())
}

fn read_u8(file: &mut File) -> Result<u8> {
    let mut bytes = [0; 1];
    file.read_exact(&mut bytes).context("GGUF is truncated")?;
    Ok(bytes[0])
}

fn read_u16(file: &mut File) -> Result<u16> {
    Ok(u16::from_le_bytes(read_fixed(file)?))
}

pub(super) fn read_u32(file: &mut File) -> Result<u32> {
    Ok(u32::from_le_bytes(read_fixed(file)?))
}

pub(super) fn read_u64(file: &mut File) -> Result<u64> {
    Ok(u64::from_le_bytes(read_fixed(file)?))
}

fn read_fixed<const N: usize>(file: &mut File) -> Result<[u8; N]> {
    let mut bytes = [0; N];
    file.read_exact(&mut bytes).context("GGUF is truncated")?;
    Ok(bytes)
}
