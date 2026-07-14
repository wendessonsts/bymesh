use super::PROTOCOL_VERSION;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use uuid::Uuid;

pub const FRAME_FLAG_DENSE_LINEAR: u16 = 1;
pub const FRAME_FLAG_TRANSFORMER: u16 = 1 << 1;
pub const FRAME_FLAG_TOKEN_IDS: u16 = 1 << 2;
pub const FRAME_FLAG_LOGITS: u16 = 1 << 3;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExecutionFrame {
    pub flags: u16,
    pub protocol_version: u16,
    pub session_id: Uuid,
    pub sequence: u64,
    pub first_layer: u32,
    pub last_layer: u32,
    pub rows: u32,
    pub cols: u32,
    pub dtype: String,
    pub payload: Vec<u8>,
    pub checksum: [u8; 32],
}

impl ExecutionFrame {
    pub fn new(spec: FrameSpec, payload: Vec<u8>) -> Self {
        let checksum = *blake3::hash(&payload).as_bytes();
        Self {
            flags: spec.flags,
            protocol_version: PROTOCOL_VERSION,
            session_id: spec.session_id,
            sequence: spec.sequence,
            first_layer: spec.first_layer,
            last_layer: spec.last_layer,
            rows: spec.rows,
            cols: spec.cols,
            dtype: spec.dtype,
            payload,
            checksum,
        }
    }

    pub fn encode(&self) -> Result<Vec<u8>, FrameError> {
        let dtype =
            dtype_code(&self.dtype).ok_or_else(|| FrameError::InvalidDtype(self.dtype.clone()))?;
        let payload_size =
            u64::try_from(self.payload.len()).map_err(|_| FrameError::PayloadTooLarge)?;
        if payload_size > 64 * 1024 * 1024 {
            return Err(FrameError::PayloadTooLarge);
        }
        let mut output = Vec::with_capacity(92 + self.payload.len());
        output.extend_from_slice(b"BYMF");
        output.extend_from_slice(&self.protocol_version.to_le_bytes());
        output.extend_from_slice(&self.flags.to_le_bytes());
        output.extend_from_slice(self.session_id.as_bytes());
        output.extend_from_slice(&self.sequence.to_le_bytes());
        output.extend_from_slice(&self.first_layer.to_le_bytes());
        output.extend_from_slice(&self.last_layer.to_le_bytes());
        output.extend_from_slice(&self.rows.to_le_bytes());
        output.extend_from_slice(&self.cols.to_le_bytes());
        output.push(dtype);
        output.extend_from_slice(&[0, 0, 0]);
        output.extend_from_slice(&payload_size.to_le_bytes());
        output.extend_from_slice(blake3::hash(&self.payload).as_bytes());
        output.extend_from_slice(&self.payload);
        Ok(output)
    }

    pub fn decode(input: &[u8]) -> Result<Self, FrameError> {
        const HEADER_SIZE: usize = 92;
        if input.len() < HEADER_SIZE || &input[..4] != b"BYMF" {
            return Err(FrameError::InvalidHeader);
        }
        let protocol_version = u16::from_le_bytes(input[4..6].try_into().unwrap());
        if protocol_version != PROTOCOL_VERSION {
            return Err(FrameError::UnsupportedVersion(protocol_version));
        }
        let flags = u16::from_le_bytes(input[6..8].try_into().unwrap());
        let session_id = Uuid::from_bytes(input[8..24].try_into().unwrap());
        let sequence = u64::from_le_bytes(input[24..32].try_into().unwrap());
        let first_layer = u32::from_le_bytes(input[32..36].try_into().unwrap());
        let last_layer = u32::from_le_bytes(input[36..40].try_into().unwrap());
        let rows = u32::from_le_bytes(input[40..44].try_into().unwrap());
        let cols = u32::from_le_bytes(input[44..48].try_into().unwrap());
        let dtype = dtype_name(input[48])
            .ok_or(FrameError::InvalidDtypeCode(input[48]))?
            .into();
        let payload_size = u64::from_le_bytes(input[52..60].try_into().unwrap());
        if payload_size > 64 * 1024 * 1024 {
            return Err(FrameError::PayloadTooLarge);
        }
        let end = HEADER_SIZE
            .checked_add(usize::try_from(payload_size).map_err(|_| FrameError::PayloadTooLarge)?)
            .ok_or(FrameError::PayloadTooLarge)?;
        if input.len() != end {
            return Err(FrameError::LengthMismatch);
        }
        let checksum: [u8; 32] = input[60..92].try_into().unwrap();
        let payload = input[HEADER_SIZE..].to_vec();
        if *blake3::hash(&payload).as_bytes() != checksum {
            return Err(FrameError::ChecksumMismatch);
        }
        Ok(Self {
            flags,
            protocol_version,
            session_id,
            sequence,
            first_layer,
            last_layer,
            rows,
            cols,
            dtype,
            payload,
            checksum,
        })
    }
}

#[derive(Debug, Clone)]
pub struct FrameSpec {
    pub session_id: Uuid,
    pub sequence: u64,
    pub first_layer: u32,
    pub last_layer: u32,
    pub rows: u32,
    pub cols: u32,
    pub dtype: String,
    pub flags: u16,
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum FrameError {
    #[error("invalid frame header")]
    InvalidHeader,
    #[error("unsupported protocol version: {0}")]
    UnsupportedVersion(u16),
    #[error("invalid dtype: {0}")]
    InvalidDtype(String),
    #[error("invalid dtype code: {0}")]
    InvalidDtypeCode(u8),
    #[error("payload exceeds the limit")]
    PayloadTooLarge,
    #[error("frame size does not match the payload")]
    LengthMismatch,
    #[error("invalid payload checksum")]
    ChecksumMismatch,
}

fn dtype_code(dtype: &str) -> Option<u8> {
    match dtype {
        "FP32" => Some(0),
        "FP16" => Some(1),
        "BF16" => Some(2),
        "INT8" => Some(3),
        "TOKEN_IDS" => Some(4),
        _ => None,
    }
}

fn dtype_name(code: u8) -> Option<&'static str> {
    match code {
        0 => Some("FP32"),
        1 => Some("FP16"),
        2 => Some("BF16"),
        3 => Some("INT8"),
        4 => Some("TOKEN_IDS"),
        _ => None,
    }
}
