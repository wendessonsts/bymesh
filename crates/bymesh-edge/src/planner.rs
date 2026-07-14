use crate::partition::{self, DeviceProfile, LayerCost, LinkProfile, PipelineDecision};
use crate::spec_plan::{
    self, DEFAULT_ACCEPTANCE_RATE, DEFAULT_DRAFT_READ_RATIO, RoundCost, SpeculativeAssumptions,
    SpeculativeEstimate,
};
use anyhow::{Result, bail};
use bymesh_protocol::{
    ExecutionPlan, HardwareProfile, LayerRange, ModelManifest, NodeLayerAssignment, NodeRecord,
    NodeStatus, PlanKind,
};
use uuid::Uuid;

const FALLBACK_LOCAL_BANDWIDTH_GBPS: f32 = 20.0;
const DEFAULT_REMOTE_BANDWIDTH_GBPS: f32 = 10.0;
const DEFAULT_RTT_P95_MS: f32 = 25.0;
const DEFAULT_NETWORK_MBPS: f32 = 100.0;
const MAX_DRAFT_TOKENS: u32 = 16;

pub fn plan(
    model: &ModelManifest,
    local: &HardwareProfile,
    nodes: &[NodeRecord],
) -> Result<Vec<ExecutionPlan>> {
    if model.layers == 0 {
        bail!("the model must have at least one layer");
    }
    let usable_local = usable_memory(local.ram_bytes, 20);
    let local_bandwidth = local
        .memory_bandwidth_gbps
        .filter(|value| *value > 0.0)
        .unwrap_or(FALLBACK_LOCAL_BANDWIDTH_GBPS);
    let acceptance = measured_acceptance(model, local, nodes);
    let ready: Vec<&NodeRecord> = nodes
        .iter()
        .filter(|n| matches!(n.status, NodeStatus::Ready | NodeStatus::Registered))
        .collect();
    let mut plans = Vec::new();
    let layer_costs = layer_costs(model);
    let per_layer_store = layer_costs
        .iter()
        .map(|layer| layer.store_bytes)
        .max()
        .unwrap_or_default();
    let total_store: u64 = layer_costs.iter().map(|layer| layer.store_bytes).sum();
    let total_read: u64 = layer_costs.iter().map(|layer| layer.read_bytes).sum();
    if total_store <= usable_local {
        let estimated_tps = estimate_tps(total_read, local_bandwidth);
        plans.push(single_device_plan(
            model,
            PlanKind::LocalOnly,
            None,
            estimated_tps,
            "The model fits in usable local memory".into(),
        ));
    }
    let mut pipeline_nodes: Vec<&NodeRecord> = ready
        .iter()
        .copied()
        .filter(|node| {
            node.hardware
                .as_ref()
                .map(|hardware| usable_memory(hardware.ram_bytes, 20) >= per_layer_store)
                .unwrap_or(false)
        })
        .collect();
    pipeline_nodes.sort_by(|left, right| {
        node_rtt(left)
            .partial_cmp(&node_rtt(right))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left.id.cmp(&right.id))
    });
    pipeline_nodes.truncate(model.layers.saturating_sub(1) as usize);

    if pipeline_nodes.len() > 1
        && let Some(plan) = multi_stage_plan(
            model,
            usable_local,
            local_bandwidth,
            acceptance,
            &layer_costs,
            &pipeline_nodes,
        )
    {
        plans.push(plan);
    }

    for node in ready {
        let remote_ram = node
            .hardware
            .as_ref()
            .map(|h| usable_memory(h.ram_bytes, 20))
            .unwrap_or(0);
        if remote_ram < per_layer_store {
            continue;
        }
        if remote_ram >= total_store {
            let measured_tps = node
                .hardware
                .as_ref()
                .and_then(|hardware| measured_engine_tps(hardware, &model.model_id));
            let remote_bandwidth = node
                .hardware
                .as_ref()
                .and_then(|hardware| hardware.memory_bandwidth_gbps)
                .unwrap_or(DEFAULT_REMOTE_BANDWIDTH_GBPS);
            let estimated_tps =
                measured_tps.unwrap_or_else(|| estimate_tps(total_read, remote_bandwidth));
            let note = measured_tps
                .map(|tps| format!("real llama.cpp benchmark: {tps:.2} tok/s; no activation crosses the network per token"))
                .unwrap_or_else(|| "The model fits entirely on the remote node; no activation crosses the network per token".into());
            let mut plan = single_device_plan(
                model,
                PlanKind::EdgeRemote,
                Some(node.id.clone()),
                estimated_tps,
                note,
            );
            plan.assignments = vec![NodeLayerAssignment {
                node_id: node.id.clone(),
                layers: LayerRange {
                    first: 0,
                    last: model.layers - 1,
                },
                estimated_memory_bytes: total_store,
            }];
            plans.push(plan);
        }
        if let Some(plan) = two_stage_plan(
            model,
            usable_local,
            local_bandwidth,
            acceptance,
            &layer_costs,
            node,
        ) {
            plans.push(plan);
        }
    }
    if plans.is_empty() {
        bail!("no plan fits in the available memory");
    }
    plans.sort_by(|a, b| {
        b.estimated_tps
            .partial_cmp(&a.estimated_tps)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    Ok(plans)
}

fn single_device_plan(
    model: &ModelManifest,
    kind: PlanKind,
    remote_node: Option<String>,
    estimated_tps: f32,
    note: String,
) -> ExecutionPlan {
    let local_layers = if remote_node.is_none() {
        Some(LayerRange {
            first: 0,
            last: model.layers - 1,
        })
    } else {
        None
    };
    ExecutionPlan {
        plan_id: Uuid::new_v4(),
        model_id: model.model_id.clone(),
        kind,
        local_layers,
        assignments: vec![],
        estimated_tps: Some(estimated_tps),
        estimated_tpot_ms: Some(1_000.0 / estimated_tps),
        steady_state_tps: Some(estimated_tps),
        speculative_tps: None,
        recommended_draft_tokens: None,
        recommended_context: model.context_length.min(4096),
        notes: vec![note],
    }
}

fn two_stage_plan(
    model: &ModelManifest,
    usable_local: u64,
    local_bandwidth: f32,
    acceptance: Option<f32>,
    layer_costs: &[LayerCost],
    node: &NodeRecord,
) -> Option<ExecutionPlan> {
    let profile = node.hardware.as_ref();
    let remote_ram = profile.map(|h| usable_memory(h.ram_bytes, 20)).unwrap_or(0);
    let measured_rtt = profile.and_then(|h| h.rtt_p95_ms.or(h.rtt_ms));
    let measured_bandwidth = profile.and_then(|h| h.network_bandwidth_mbps);
    let rtt = measured_rtt.unwrap_or(DEFAULT_RTT_P95_MS);
    let bandwidth = measured_bandwidth.unwrap_or(DEFAULT_NETWORK_MBPS);
    let decision = partition::optimize_pipeline(
        layer_costs,
        &[
            DeviceProfile {
                capacity_bytes: usable_local,
                memory_bandwidth_gbps: local_bandwidth,
            },
            DeviceProfile {
                capacity_bytes: remote_ram,
                memory_bandwidth_gbps: profile
                    .and_then(|hardware| hardware.memory_bandwidth_gbps)
                    .unwrap_or(DEFAULT_REMOTE_BANDWIDTH_GBPS),
            },
        ],
        &[LinkProfile {
            rtt_p95_ms: rtt,
            bandwidth_mbps: bandwidth,
            activation_bytes: activation_bytes(model),
        }],
    )?;
    let speculative = speculative_estimate(layer_costs, &decision, local_bandwidth, acceptance);
    let remote_range = decision.ranges[1].clone();
    let remote_memory = range_store_bytes(layer_costs, &remote_range);
    let steady_state_tps = 1_000.0 / decision.steady_state_tpot_ms.max(0.1);
    Some(ExecutionPlan {
        plan_id: Uuid::new_v4(),
        model_id: model.model_id.clone(),
        kind: PlanKind::LayerSplit,
        local_layers: Some(decision.ranges[0].clone()),
        assignments: vec![NodeLayerAssignment {
            node_id: node.id.clone(),
            layers: remote_range,
            estimated_memory_bytes: remote_memory,
        }],
        estimated_tps: Some(1_000.0 / decision.interactive_tpot_ms.max(0.1)),
        estimated_tpot_ms: Some(decision.interactive_tpot_ms),
        steady_state_tps: Some(steady_state_tps),
        speculative_tps: Some(1_000.0 / speculative.effective_tpot_ms.max(0.1)),
        recommended_draft_tokens: Some(speculative.draft_tokens),
        recommended_context: model.context_length.min(4096),
        notes: vec![
            format!(
                "TPOT interativo {:.1} ms, pipeline {:.1} tok/s, RTT p95: {rtt:.1} ms{}; banda: {bandwidth:.1} Mbps{}",
                decision.interactive_tpot_ms,
                steady_state_tps,
                if measured_rtt.is_some() {
                    " (measured)"
                } else {
                    " (default)"
                },
                if measured_bandwidth.is_some() {
                    " (measured)"
                } else {
                    " (default)"
                }
            ),
            acceptance_note(acceptance),
        ],
    })
}

fn multi_stage_plan(
    model: &ModelManifest,
    usable_local: u64,
    local_bandwidth: f32,
    acceptance: Option<f32>,
    layer_costs: &[LayerCost],
    nodes: &[&NodeRecord],
) -> Option<ExecutionPlan> {
    let devices = std::iter::once(DeviceProfile {
        capacity_bytes: usable_local,
        memory_bandwidth_gbps: local_bandwidth,
    })
    .chain(nodes.iter().map(|node| {
        let hardware = node.hardware.as_ref();
        DeviceProfile {
            capacity_bytes: hardware
                .map(|profile| usable_memory(profile.ram_bytes, 20))
                .unwrap_or_default(),
            memory_bandwidth_gbps: hardware
                .and_then(|profile| profile.memory_bandwidth_gbps)
                .unwrap_or(DEFAULT_REMOTE_BANDWIDTH_GBPS),
        }
    }))
    .collect::<Vec<_>>();
    let mut measured_pairs = 0usize;
    let links = nodes
        .iter()
        .enumerate()
        .map(|(index, node)| {
            let peer_rtt = index
                .checked_sub(1)
                .and_then(|previous| peer_rtt(nodes[previous], node));
            if peer_rtt.is_some() {
                measured_pairs += 1;
            }
            let hardware = node.hardware.as_ref();
            LinkProfile {
                rtt_p95_ms: peer_rtt
                    .or_else(|| hardware.and_then(|profile| profile.rtt_p95_ms.or(profile.rtt_ms)))
                    .unwrap_or(DEFAULT_RTT_P95_MS),
                bandwidth_mbps: hardware
                    .and_then(|profile| profile.network_bandwidth_mbps)
                    .unwrap_or(DEFAULT_NETWORK_MBPS),
                activation_bytes: activation_bytes(model),
            }
        })
        .collect::<Vec<_>>();
    let decision = partition::optimize_pipeline(layer_costs, &devices, &links)?;
    let speculative = speculative_estimate(layer_costs, &decision, local_bandwidth, acceptance);
    let local_layers = decision.ranges.first().cloned();
    let assignments = decision
        .ranges
        .iter()
        .skip(1)
        .zip(nodes.iter())
        .map(|(layers, node)| NodeLayerAssignment {
            node_id: node.id.clone(),
            layers: layers.clone(),
            estimated_memory_bytes: range_store_bytes(layer_costs, layers),
        })
        .collect::<Vec<_>>();
    Some(ExecutionPlan {
        plan_id: Uuid::new_v4(),
        model_id: model.model_id.clone(),
        kind: PlanKind::DistributedPipeline,
        local_layers,
        assignments,
        estimated_tps: Some(1_000.0 / decision.interactive_tpot_ms.max(0.1)),
        estimated_tpot_ms: Some(decision.interactive_tpot_ms),
        steady_state_tps: Some(1_000.0 / decision.steady_state_tpot_ms.max(0.1)),
        speculative_tps: Some(1_000.0 / speculative.effective_tpot_ms.max(0.1)),
        recommended_draft_tokens: Some(speculative.draft_tokens),
        recommended_context: model.context_length.min(4096),
        notes: vec![
            format!(
                "pipeline with {} VPSs; {} of {} VPS↔VPS links have measured paired RTT",
                nodes.len(),
                measured_pairs,
                nodes.len().saturating_sub(1)
            ),
            acceptance_note(acceptance),
        ],
    })
}

/// Measured p95 RTT from node `from` to node `to` via `bymesh node benchmark-pair`.
fn peer_rtt(from: &NodeRecord, to: &NodeRecord) -> Option<f32> {
    from.peer_links
        .iter()
        .filter(|link| link.peer_id == to.id)
        .max_by_key(|link| link.measured_at)
        .map(|link| link.rtt_p95_ms)
}

/// Best measured acceptance rate for this model from the latest record
/// between the local profile and the nodes.
fn measured_acceptance(
    model: &ModelManifest,
    local: &HardwareProfile,
    nodes: &[NodeRecord],
) -> Option<f32> {
    std::iter::once(local)
        .chain(nodes.iter().filter_map(|node| node.hardware.as_ref()))
        .flat_map(|hardware| hardware.engine_benchmarks.iter())
        .filter(|record| record.model_id == model.model_id)
        .filter_map(|record| {
            record
                .acceptance_rate
                .map(|rate| (record.measured_at, rate))
        })
        .max_by_key(|(measured_at, _)| *measured_at)
        .map(|(_, rate)| rate)
}

fn measured_engine_tps(hardware: &HardwareProfile, model_id: &str) -> Option<f32> {
    hardware
        .engine_benchmarks
        .iter()
        .filter(|record| {
            record.model_id == model_id
                && record.engine.to_ascii_lowercase().contains("llama.cpp")
                && record.tokens_per_second > 0.0
        })
        .max_by_key(|record| record.measured_at)
        .map(|record| record.tokens_per_second)
}

fn acceptance_note(acceptance: Option<f32>) -> String {
    match acceptance {
        Some(rate) => format!("draft α: {rate:.2} (measured by engine benchmark)"),
        None => format!(
            "draft α: {DEFAULT_ACCEPTANCE_RATE:.2} (conservative default; measure with `bymesh node engine-benchmark` and --draft-model)"
        ),
    }
}

/// Estimates the effect of speculative decoding on the plan: the draft runs on the PC
/// and each verification round amortizes link latency across E(α, K)
/// tokens. Batched verification preserves the target model's exact output.
fn speculative_estimate(
    layer_costs: &[LayerCost],
    decision: &PipelineDecision,
    local_bandwidth: f32,
    acceptance: Option<f32>,
) -> SpeculativeEstimate {
    let total_read: u64 = layer_costs.iter().map(|layer| layer.read_bytes).sum();
    let draft_tpot_ms = memory_time_ms(
        (total_read as f32 * DEFAULT_DRAFT_READ_RATIO) as u64,
        local_bandwidth,
    );
    spec_plan::optimal_draft_length(
        SpeculativeAssumptions {
            acceptance_rate: acceptance.unwrap_or(DEFAULT_ACCEPTANCE_RATE),
            draft_tpot_ms,
        },
        RoundCost {
            verify_compute_ms: decision.compute_tpot_ms,
            link_latency_ms: decision.link_latency_ms,
            payload_ms_per_token: decision.link_payload_ms,
        },
        MAX_DRAFT_TOKENS,
    )
}

pub fn usable_memory(total: u64, reserve_percent: u8) -> u64 {
    total.saturating_sub(total.saturating_mul(reserve_percent as u64) / 100)
}

fn node_rtt(node: &NodeRecord) -> f32 {
    node.hardware
        .as_ref()
        .and_then(|hardware| hardware.rtt_p95_ms.or(hardware.rtt_ms))
        .unwrap_or(DEFAULT_RTT_P95_MS)
}

fn estimate_tps(read_bytes: u64, effective_bandwidth_gbps: f32) -> f32 {
    if read_bytes == 0 {
        return 0.01;
    }
    (1_000.0 / memory_time_ms(read_bytes, effective_bandwidth_gbps)).max(0.01)
}

fn memory_time_ms(bytes: u64, bandwidth_gbps: f32) -> f32 {
    bytes as f32 / (bandwidth_gbps.max(0.1) * 1_000_000_000.0) * 1_000.0
}

fn activation_bytes(model: &ModelManifest) -> u64 {
    model
        .hidden_size
        .map(|hidden| u64::from(hidden) * 2)
        .unwrap_or(64 * 1024)
}

/// Per-layer costs: capacity (weights + KV) and per-token reads (active data).
///
/// Uses actual per-layer GGUF bytes when the manifest provides them; otherwise
/// it divides `size_bytes` uniformly. For MoE, `read_bytes` is
/// reduced by the active-parameter ratio. KV assumes FP16 (K and V) over
/// `hidden_size`; GQA models use less, so this estimate is conservative.
fn layer_costs(model: &ModelManifest) -> Vec<LayerCost> {
    let layers = u64::from(model.layers);
    let weights: Vec<u64> = match &model.layer_sizes {
        Some(sizes) if sizes.len() == model.layers as usize && sizes.iter().sum::<u64>() > 0 => {
            sizes.clone()
        }
        _ => {
            let base = model.size_bytes / layers;
            let remainder = model.size_bytes % layers;
            (0..layers)
                .map(|layer| base + if layer + 1 == layers { remainder } else { 0 })
                .collect()
        }
    };
    let active_ratio = match model.active_parameters {
        Some(active) if active > 0 && model.parameters > 0 => {
            (active as f64 / model.parameters as f64).min(1.0)
        }
        _ => 1.0,
    };
    let context = u64::from(model.context_length.min(4096));
    let kv_bytes = model
        .hidden_size
        .map(|hidden| 4 * context * u64::from(hidden))
        .unwrap_or(0);
    weights
        .into_iter()
        .map(|weight| LayerCost {
            store_bytes: weight + kv_bytes,
            read_bytes: (weight as f64 * active_ratio) as u64,
        })
        .collect()
}

fn range_store_bytes(layer_costs: &[LayerCost], range: &LayerRange) -> u64 {
    layer_costs[range.first as usize..=range.last as usize]
        .iter()
        .map(|layer| layer.store_bytes)
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use bymesh_protocol::{
        EngineBenchmarkRecord, HardwareProfile, NodeAddress, PeerLinkRecord, Transport,
    };
    use chrono::Utc;

    fn manifest(layers: u32, size_bytes: u64, active: Option<u64>) -> ModelManifest {
        ModelManifest {
            model_id: "test".into(),
            format: "gguf".into(),
            architecture: "mock".into(),
            layers,
            parameters: 1_000_000,
            active_parameters: active,
            quantization_bits: 4,
            size_bytes,
            context_length: 2048,
            hidden_size: None,
            layer_sizes: None,
            weights_path: None,
            checksum: None,
            gguf_version: None,
            tensor_count: None,
            transformer_config: None,
            tokenizer: None,
        }
    }

    fn local(ram: u64) -> HardwareProfile {
        HardwareProfile {
            ram_bytes: ram,
            memory_bandwidth_gbps: Some(20.0),
            ..Default::default()
        }
    }

    fn node(id: &str, ram: u64, rtt: Option<f32>) -> NodeRecord {
        NodeRecord {
            id: id.into(),
            address: NodeAddress {
                user: "root".into(),
                host: id.into(),
                port: 22,
                ssh_key: None,
                endpoint: format!("http://{id}:7443"),
                grpc_endpoint: None,
                grpc_tls_domain: None,
                grpc_ca: None,
                grpc_client_cert: None,
                grpc_client_key: None,
                transport: Transport::Direct,
            },
            status: NodeStatus::Ready,
            fingerprint: None,
            hardware: Some(HardwareProfile {
                ram_bytes: ram,
                memory_bandwidth_gbps: Some(10.0),
                network_bandwidth_mbps: Some(500.0),
                rtt_p95_ms: rtt,
                ..Default::default()
            }),
            peer_links: vec![],
            created_at: Utc::now(),
            last_seen_at: None,
        }
    }

    #[test]
    fn chooses_remote_split_when_local_does_not_fit() {
        let plans = plan(
            &manifest(4, 1_000, None),
            &local(1_000),
            &[node("node-01", 1_000, None)],
        )
        .unwrap();
        assert!(plans.iter().any(|p| matches!(p.kind, PlanKind::LayerSplit)));
    }

    #[test]
    fn builds_one_pipeline_for_multiple_nodes() {
        let nodes = vec![
            node("node-0", 3_000, Some(4.0)),
            node("node-1", 3_000, Some(4.0)),
        ];
        let plans = plan(&manifest(6, 6_000, None), &local(3_000), &nodes).unwrap();
        let pipeline = plans
            .iter()
            .find(|plan| matches!(plan.kind, PlanKind::DistributedPipeline))
            .unwrap();
        assert_eq!(pipeline.assignments.len(), 2);
        assert!(pipeline.speculative_tps.unwrap() > pipeline.estimated_tps.unwrap());
        assert!(pipeline.recommended_draft_tokens.unwrap() >= 1);
    }

    #[test]
    fn moe_active_ratio_raises_estimated_tps() {
        let dense = plan(
            &manifest(4, 1_000, None),
            &local(1_000),
            &[node("n", 1_000, None)],
        )
        .unwrap();
        let moe = plan(
            &manifest(4, 1_000, Some(100_000)),
            &local(1_000),
            &[node("n", 1_000, None)],
        )
        .unwrap();
        let dense_split = dense
            .iter()
            .find(|p| matches!(p.kind, PlanKind::LayerSplit))
            .unwrap();
        let moe_split = moe
            .iter()
            .find(|p| matches!(p.kind, PlanKind::LayerSplit))
            .unwrap();
        assert!(moe_split.estimated_tps.unwrap() > dense_split.estimated_tps.unwrap());
    }

    #[test]
    fn manifest_layer_sizes_shift_the_split() {
        let mut skewed = manifest(4, 1_000, None);
        // first layer is 4x larger: the split must assign fewer layers to the PC
        skewed.layer_sizes = Some(vec![700, 100, 100, 100]);
        let plans = plan(&skewed, &local(1_000), &[node("n", 1_000, None)]).unwrap();
        let split = plans
            .iter()
            .find(|p| matches!(p.kind, PlanKind::LayerSplit))
            .unwrap();
        assert_eq!(split.assignments[0].estimated_memory_bytes, 300);
    }

    #[test]
    fn measured_acceptance_beats_default_speculative_tps() {
        let base = manifest(4, 1_000, None);
        let mut fast_node = node("n", 1_000, Some(30.0));
        let baseline = plan(&base, &local(1_000), &[fast_node.clone()]).unwrap();
        fast_node
            .hardware
            .as_mut()
            .unwrap()
            .engine_benchmarks
            .push(EngineBenchmarkRecord {
                model_id: "test".into(),
                engine: "llama.cpp".into(),
                prompt_tokens: None,
                completion_tokens: 64,
                elapsed_ms: 1_000.0,
                tokens_per_second: 64.0,
                draft_tokens_proposed: Some(100),
                draft_tokens_accepted: Some(90),
                acceptance_rate: Some(0.9),
                measured_at: Utc::now(),
            });
        let measured = plan(&base, &local(1_000), &[fast_node]).unwrap();
        let tps = |plans: &[ExecutionPlan]| {
            plans
                .iter()
                .find(|p| matches!(p.kind, PlanKind::LayerSplit))
                .unwrap()
                .speculative_tps
                .unwrap()
        };
        assert!(tps(&measured) > tps(&baseline));
    }

    #[test]
    fn peer_links_replace_conservative_vps_to_vps_rtt() {
        let far = 40.0;
        let mut first = node("node-0", 3_000, Some(5.0));
        let second = node("node-1", 3_000, Some(far));
        first.peer_links.push(PeerLinkRecord {
            peer_id: "node-1".into(),
            rtt_p50_ms: 1.0,
            rtt_p95_ms: 2.0,
            measured_at: Utc::now(),
        });
        let model = manifest(6, 6_000, None);
        let with_peer = plan(&model, &local(3_000), &[first, second.clone()]).unwrap();
        let without_peer = plan(
            &model,
            &local(3_000),
            &[node("node-0", 3_000, Some(5.0)), second],
        )
        .unwrap();
        let tpot = |plans: &[ExecutionPlan]| {
            plans
                .iter()
                .find(|p| matches!(p.kind, PlanKind::DistributedPipeline))
                .unwrap()
                .estimated_tpot_ms
                .unwrap()
        };
        assert!(tpot(&with_peer) < tpot(&without_peer));
    }
}
