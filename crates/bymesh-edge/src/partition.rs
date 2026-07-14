use bymesh_protocol::LayerRange;

/// Cost of a layer: what it occupies in RAM and reads per token.
///
/// In dense models the two values are equal. In MoE, `read_bytes` covers only
/// active experts, while `store_bytes` includes all weights and the layer KV
/// cache; their ratio is what makes 100B+ models viable on CPU.
#[derive(Debug, Clone, Copy)]
pub struct LayerCost {
    pub store_bytes: u64,
    pub read_bytes: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct DeviceProfile {
    pub capacity_bytes: u64,
    pub memory_bandwidth_gbps: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct LinkProfile {
    pub rtt_p95_ms: f32,
    pub bandwidth_mbps: f32,
    pub activation_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct PipelineDecision {
    pub ranges: Vec<LayerRange>,
    pub stage_tpot_ms: Vec<f32>,
    pub interactive_tpot_ms: f32,
    pub steady_state_tpot_ms: f32,
    pub compute_tpot_ms: f32,
    pub link_latency_ms: f32,
    pub link_payload_ms: f32,
}

pub fn optimize_pipeline(
    layers: &[LayerCost],
    devices: &[DeviceProfile],
    links: &[LinkProfile],
) -> Option<PipelineDecision> {
    if layers.is_empty()
        || devices.is_empty()
        || links.len() != devices.len().saturating_sub(1)
        || layers.len() < devices.len()
    {
        return None;
    }
    let store_prefix = prefix_sum(layers.iter().map(|layer| layer.store_bytes))?;
    let read_prefix = prefix_sum(layers.iter().map(|layer| layer.read_bytes))?;
    let stage_count = devices.len();
    let layer_count = layers.len();
    let infinity = f32::INFINITY;
    let mut best = vec![vec![infinity; layer_count + 1]; stage_count + 1];
    let mut parent = vec![vec![usize::MAX; layer_count + 1]; stage_count + 1];
    best[0][0] = 0.0;
    for stage in 1..=stage_count {
        for end in stage..=layer_count {
            for start in (stage - 1)..end {
                if !best[stage - 1][start].is_finite() {
                    continue;
                }
                if store_prefix[end] - store_prefix[start] > devices[stage - 1].capacity_bytes {
                    continue;
                }
                let stage_ms = stage_time(
                    read_prefix[end] - read_prefix[start],
                    devices[stage - 1],
                    links.get(stage - 1).copied(),
                );
                let candidate = best[stage - 1][start].max(stage_ms);
                if candidate < best[stage][end] {
                    best[stage][end] = candidate;
                    parent[stage][end] = start;
                }
            }
        }
    }
    if !best[stage_count][layer_count].is_finite() {
        return None;
    }
    let mut ranges = Vec::with_capacity(stage_count);
    let mut end = layer_count;
    for stage in (1..=stage_count).rev() {
        let start = parent[stage][end];
        ranges.push(LayerRange {
            first: start as u32,
            last: end as u32 - 1,
        });
        end = start;
    }
    ranges.reverse();
    let stage_tpot_ms: Vec<f32> = ranges
        .iter()
        .enumerate()
        .map(|(stage, range)| {
            let bytes = read_prefix[range.last as usize + 1] - read_prefix[range.first as usize];
            stage_time(bytes, devices[stage], links.get(stage).copied())
        })
        .collect();
    let compute_tpot_ms = ranges
        .iter()
        .enumerate()
        .map(|(stage, range)| {
            let bytes = read_prefix[range.last as usize + 1] - read_prefix[range.first as usize];
            compute_time_ms(bytes, devices[stage])
        })
        .sum();
    let link_latency_ms = links
        .iter()
        .map(|link| link.rtt_p95_ms.max(0.0) / 2.0)
        .sum();
    let link_payload_ms = links.iter().map(|link| payload_time_ms(*link)).sum();
    Some(PipelineDecision {
        ranges,
        interactive_tpot_ms: stage_tpot_ms.iter().sum(),
        steady_state_tpot_ms: best[stage_count][layer_count],
        compute_tpot_ms,
        link_latency_ms,
        link_payload_ms,
        stage_tpot_ms,
    })
}

fn prefix_sum(values: impl Iterator<Item = u64>) -> Option<Vec<u64>> {
    let mut prefix: Vec<u64> = vec![0];
    for value in values {
        prefix.push((*prefix.last()?).checked_add(value)?);
    }
    Some(prefix)
}

fn compute_time_ms(read_bytes: u64, device: DeviceProfile) -> f32 {
    read_bytes as f32 / (device.memory_bandwidth_gbps.max(0.1) * 1_000_000_000.0) * 1_000.0
}

fn stage_time(read_bytes: u64, device: DeviceProfile, link: Option<LinkProfile>) -> f32 {
    compute_time_ms(read_bytes, device)
        + link
            .map(|link| link.rtt_p95_ms.max(0.0) / 2.0 + payload_time_ms(link))
            .unwrap_or_default()
}

fn payload_time_ms(link: LinkProfile) -> f32 {
    link.activation_bytes as f32 * 8.0 / link.bandwidth_mbps.max(0.1) / 1_000.0
}

#[cfg(test)]
mod tests {
    use super::{DeviceProfile, LayerCost, LinkProfile, optimize_pipeline};

    fn dense(bytes: u64) -> LayerCost {
        LayerCost {
            store_bytes: bytes,
            read_bytes: bytes,
        }
    }

    #[test]
    fn balances_stages_while_respecting_memory() {
        let decision = optimize_pipeline(
            &[dense(100), dense(100), dense(100), dense(100)],
            &[
                DeviceProfile {
                    capacity_bytes: 200,
                    memory_bandwidth_gbps: 10.0,
                },
                DeviceProfile {
                    capacity_bytes: 200,
                    memory_bandwidth_gbps: 20.0,
                },
            ],
            &[LinkProfile {
                rtt_p95_ms: 2.0,
                bandwidth_mbps: 1_000.0,
                activation_bytes: 16 * 1024,
            }],
        )
        .unwrap();
        assert_eq!(decision.ranges[0].first, 0);
        assert_eq!(decision.ranges[0].last, 1);
        assert!(decision.interactive_tpot_ms > decision.steady_state_tpot_ms);
        assert!(decision.compute_tpot_ms < decision.interactive_tpot_ms);
    }

    #[test]
    fn moe_layers_split_by_capacity_but_cost_by_active_reads() {
        // 4 MoE layers: 100 stored bytes, only 10 read per token.
        let layers = [LayerCost {
            store_bytes: 100,
            read_bytes: 10,
        }; 4];
        let decision = optimize_pipeline(
            &layers,
            &[
                DeviceProfile {
                    capacity_bytes: 200,
                    memory_bandwidth_gbps: 10.0,
                },
                DeviceProfile {
                    capacity_bytes: 200,
                    memory_bandwidth_gbps: 10.0,
                },
            ],
            &[LinkProfile {
                rtt_p95_ms: 0.0,
                bandwidth_mbps: 1_000.0,
                activation_bytes: 0,
            }],
        )
        .unwrap();
        // capacity forces 2+2, but stage time reflects the 20 bytes read
        assert_eq!(decision.ranges.len(), 2);
        let dense_decision = optimize_pipeline(
            &[dense(100); 4],
            &[
                DeviceProfile {
                    capacity_bytes: 200,
                    memory_bandwidth_gbps: 10.0,
                },
                DeviceProfile {
                    capacity_bytes: 200,
                    memory_bandwidth_gbps: 10.0,
                },
            ],
            &[LinkProfile {
                rtt_p95_ms: 0.0,
                bandwidth_mbps: 1_000.0,
                activation_bytes: 0,
            }],
        )
        .unwrap();
        assert!(decision.interactive_tpot_ms < dense_decision.interactive_tpot_ms);
    }
}
