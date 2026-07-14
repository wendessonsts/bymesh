use super::TransformerError;

pub(super) struct LayerCache {
    pub(super) keys: Vec<Vec<f32>>,
    pub(super) values: Vec<Vec<f32>>,
}

pub(super) struct KvCache {
    layers: Vec<LayerCache>,
}

impl KvCache {
    pub(super) fn new(layers: usize) -> Self {
        Self {
            layers: (0..layers)
                .map(|_| LayerCache {
                    keys: Vec::new(),
                    values: Vec::new(),
                })
                .collect(),
        }
    }

    pub(super) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    pub(super) fn sequence_length(&self) -> usize {
        self.layers
            .first()
            .map(|layer| layer.keys.len())
            .unwrap_or(0)
    }

    pub(super) fn truncate(&mut self, length: usize) -> Result<(), TransformerError> {
        if length > self.sequence_length() {
            return Err(TransformerError::State);
        }
        for layer in &mut self.layers {
            layer.keys.truncate(length);
            layer.values.truncate(length);
        }
        Ok(())
    }

    pub(super) fn layer_mut(&mut self, layer: usize) -> Result<&mut LayerCache, TransformerError> {
        self.layers.get_mut(layer).ok_or(TransformerError::State)
    }
}
