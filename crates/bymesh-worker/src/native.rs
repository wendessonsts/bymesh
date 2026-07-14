use crate::transformer::{Executor, TransformerError};
use bymesh_protocol::{
    ExecutionFrame, FRAME_FLAG_DENSE_LINEAR, FRAME_FLAG_LOGITS, FRAME_FLAG_TRANSFORMER, ShardStore,
};
use thiserror::Error;

#[derive(Debug, Error)]
pub(crate) enum NativeFrameError {
    #[error("frame does not use the native DENSE_LINEAR operation")]
    UnsupportedOperation,
    #[error("DENSE_LINEAR requires FP32 dtype")]
    UnsupportedDtype,
    #[error("payload does not match the frame dimensions")]
    InvalidPayload,
    #[error("FP32 linear tensor not found for layer {0}")]
    MissingLayer(u32),
    #[error("invalid linear tensor at layer {0}")]
    InvalidLayer(u32),
    #[error(transparent)]
    Transformer(#[from] TransformerError),
}

pub(crate) fn execute_transformer(
    executor: &Executor,
    frame: ExecutionFrame,
) -> Result<ExecutionFrame, NativeFrameError> {
    if frame.flags & FRAME_FLAG_TRANSFORMER == 0 {
        return Err(NativeFrameError::UnsupportedOperation);
    }
    if frame.flags & FRAME_FLAG_LOGITS != 0 {
        let (rows, logits) = if frame.dtype == "TOKEN_IDS" {
            if !frame.payload.len().is_multiple_of(4) {
                return Err(NativeFrameError::InvalidPayload);
            }
            let token_ids = frame
                .payload
                .chunks_exact(4)
                .map(|chunk| u32::from_le_bytes(chunk.try_into().expect("chunk has four bytes")))
                .collect::<Vec<_>>();
            let rows = token_ids.len();
            (
                rows,
                executor.generate_logits(frame.session_id, &token_ids)?,
            )
        } else if frame.dtype == "FP32" {
            let input = bytes_to_f32(&frame.payload)?;
            if input.len() != frame.rows as usize * frame.cols as usize {
                return Err(NativeFrameError::InvalidPayload);
            }
            let hidden = executor.execute(
                frame.session_id,
                frame.first_layer,
                frame.last_layer,
                frame.rows as usize,
                frame.cols as usize,
                &input,
            )?;
            (
                frame.rows as usize,
                executor.project_logits(&hidden, frame.rows as usize)?,
            )
        } else {
            return Err(NativeFrameError::InvalidPayload);
        };
        let payload = logits
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        return Ok(ExecutionFrame::new(
            bymesh_protocol::FrameSpec {
                session_id: frame.session_id,
                sequence: frame.sequence,
                first_layer: 0,
                last_layer: frame.last_layer,
                rows: rows as u32,
                cols: (payload.len() / 4 / rows) as u32,
                dtype: "FP32".into(),
                flags: FRAME_FLAG_TRANSFORMER | FRAME_FLAG_LOGITS,
            },
            payload,
        ));
    }
    if frame.dtype == "TOKEN_IDS" {
        if !frame.payload.len().is_multiple_of(4) {
            return Err(NativeFrameError::InvalidPayload);
        }
        let token_ids = frame
            .payload
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().expect("chunk has four bytes")))
            .collect::<Vec<_>>();
        let output = executor.execute_token_ids(
            frame.session_id,
            frame.first_layer,
            frame.last_layer,
            &token_ids,
        )?;
        let payload = output
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        return Ok(ExecutionFrame::new(
            bymesh_protocol::FrameSpec {
                session_id: frame.session_id,
                sequence: frame.sequence,
                first_layer: frame.first_layer,
                last_layer: frame.last_layer,
                rows: token_ids.len() as u32,
                cols: (payload.len() / 4 / token_ids.len()) as u32,
                dtype: "FP32".into(),
                flags: FRAME_FLAG_TRANSFORMER,
            },
            payload,
        ));
    }
    if frame.dtype != "FP32" {
        return Err(NativeFrameError::UnsupportedDtype);
    }
    let input = bytes_to_f32(&frame.payload)?;
    let output = executor.execute(
        frame.session_id,
        frame.first_layer,
        frame.last_layer,
        frame.rows as usize,
        frame.cols as usize,
        &input,
    )?;
    let payload = output
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    Ok(ExecutionFrame::new(
        bymesh_protocol::FrameSpec {
            session_id: frame.session_id,
            sequence: frame.sequence,
            first_layer: frame.first_layer,
            last_layer: frame.last_layer,
            rows: frame.rows,
            cols: frame.cols,
            dtype: "FP32".into(),
            flags: frame.flags,
        },
        payload,
    ))
}

pub(crate) fn execute(
    store: &ShardStore,
    frame: ExecutionFrame,
) -> Result<ExecutionFrame, NativeFrameError> {
    if frame.flags & FRAME_FLAG_DENSE_LINEAR == 0 {
        return Err(NativeFrameError::UnsupportedOperation);
    }
    if frame.dtype != "FP32" || frame.payload.len() != frame.rows as usize * frame.cols as usize * 4
    {
        return Err(NativeFrameError::UnsupportedDtype);
    }
    let mut values = bytes_to_f32(&frame.payload)?;
    let mut input_cols = frame.cols as usize;
    for layer in frame.first_layer..=frame.last_layer {
        let tensor = store
            .shards
            .iter()
            .flat_map(|shard| shard.tensors.iter())
            .filter(|tensor| tensor.layer == Some(layer))
            .filter(|tensor| tensor.type_code == 0 && tensor.dimensions.len() == 2)
            .find(|tensor| tensor.name.ends_with(".weight"))
            .or_else(|| {
                store
                    .shards
                    .iter()
                    .flat_map(|shard| shard.tensors.iter())
                    .find(|tensor| {
                        tensor.layer == Some(layer)
                            && tensor.type_code == 0
                            && tensor.dimensions.len() == 2
                    })
            })
            .ok_or(NativeFrameError::MissingLayer(layer))?;
        let input_dim = usize::try_from(tensor.dimensions[0])
            .map_err(|_| NativeFrameError::InvalidLayer(layer))?;
        let output_dim = usize::try_from(tensor.dimensions[1])
            .map_err(|_| NativeFrameError::InvalidLayer(layer))?;
        if input_dim != input_cols || tensor.payload.len() != input_dim * output_dim * 4 {
            return Err(NativeFrameError::InvalidLayer(layer));
        }
        let weights = bytes_to_f32(&tensor.payload)?;
        let mut output = vec![0.0; frame.rows as usize * output_dim];
        for row in 0..frame.rows as usize {
            for out in 0..output_dim {
                let mut sum = 0.0;
                for input in 0..input_dim {
                    sum += values[row * input_dim + input] * weights[out * input_dim + input];
                }
                output[row * output_dim + out] = sum;
            }
        }
        values = output;
        input_cols = output_dim;
    }
    let mut payload = Vec::with_capacity(values.len() * 4);
    for value in values {
        payload.extend_from_slice(&value.to_le_bytes());
    }
    Ok(ExecutionFrame::new(
        bymesh_protocol::FrameSpec {
            session_id: frame.session_id,
            sequence: frame.sequence,
            first_layer: frame.first_layer,
            last_layer: frame.last_layer,
            rows: frame.rows,
            cols: input_cols as u32,
            dtype: "FP32".into(),
            flags: frame.flags,
        },
        payload,
    ))
}

fn bytes_to_f32(bytes: &[u8]) -> Result<Vec<f32>, NativeFrameError> {
    if !bytes.len().is_multiple_of(4) {
        return Err(NativeFrameError::InvalidPayload);
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::execute;
    use bymesh_protocol::{
        ExecutionFrame, FRAME_FLAG_DENSE_LINEAR, FrameSpec, LoadedShard, LoadedTensor,
        ShardManifest, ShardRecord, ShardStore, ShardTensorRecord,
    };
    use uuid::Uuid;

    #[test]
    fn executes_dense_linear_frame_using_loaded_weights() {
        let weights = [1.0f32, 2.0, 3.0, 4.0];
        let payload = weights
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<_>>();
        let tensor = LoadedTensor {
            name: "blk.0.weight".into(),
            layer: Some(0),
            type_code: 0,
            payload,
            dimensions: vec![2, 2],
        };
        let store = ShardStore {
            root: "/tmp".into(),
            manifest: ShardManifest {
                format: "bymesh-shards".into(),
                version: 1,
                source_file: "test".into(),
                source_checksum: "test".into(),
                source_bytes: 0,
                shards: vec![ShardRecord {
                    file: "test.bysh".into(),
                    first_layer: Some(0),
                    last_layer: Some(0),
                    size_bytes: 0,
                    checksum: "test".into(),
                    tensors: vec![ShardTensorRecord {
                        name: "blk.0.weight".into(),
                        layer: Some(0),
                        type_code: 0,
                        size_bytes: 16,
                        dimensions: vec![2, 2],
                    }],
                }],
                transformer_config: None,
                tokenizer: None,
            },
            shards: vec![LoadedShard {
                record: ShardRecord {
                    file: "test.bysh".into(),
                    first_layer: Some(0),
                    last_layer: Some(0),
                    size_bytes: 0,
                    checksum: "test".into(),
                    tensors: vec![],
                },
                tensors: vec![tensor],
            }],
        };
        let input = [1.0f32, 1.0];
        let input_bytes = input.iter().flat_map(|value| value.to_le_bytes()).collect();
        let frame = ExecutionFrame::new(
            FrameSpec {
                session_id: Uuid::new_v4(),
                sequence: 1,
                first_layer: 0,
                last_layer: 0,
                rows: 1,
                cols: 2,
                dtype: "FP32".into(),
                flags: FRAME_FLAG_DENSE_LINEAR,
            },
            input_bytes,
        );
        let output = execute(&store, frame).unwrap();
        let values = output
            .payload
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(values, vec![3.0, 7.0]);
    }
}
