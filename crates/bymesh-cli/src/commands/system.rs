use crate::{
    api,
    cli::{RunArgs, RunMode},
    commands::local_worker,
    native_pipeline::{DraftOptions, NativePipeline},
    tunnel::{SshRpcTunnel, SshTunnel},
};
use anyhow::{Context, Result, bail};
use bymesh_edge::{
    config::{self, DataPaths},
    discover_local_hardware, model_dir, node_summary, planner, registry,
};
use bymesh_protocol::{ModelManifest, Transport};

pub fn init(paths: &DataPaths) -> Result<()> {
    config::init(paths)?;
    let hardware = discover_local_hardware();
    println!("ByMesh initialized at {}", paths.root.display());
    println!(
        "Local computer: {} vCPU, {} bytes of RAM, {}",
        hardware.vcpus, hardware.ram_bytes, hardware.architecture
    );
    Ok(())
}

pub fn plan(paths: &DataPaths, model_id: &str) -> Result<()> {
    config::init(paths)?;
    let manifest = load_manifest(paths, model_id)?;
    let nodes = registry::load(&paths.nodes)?.nodes;
    let plans = planner::plan(&manifest, &local_profile(), &nodes)?;
    println!("Model: {}", manifest.model_id);
    for (index, plan) in plans.iter().enumerate() {
        println!("\nPlan {}: {:?}", index + 1, plan.kind);
        if let Some(range) = &plan.local_layers {
            println!("- Local: layers {}–{}", range.first, range.last);
        }
        for assignment in &plan.assignments {
            println!(
                "- {}: layers {}–{}",
                assignment.node_id, assignment.layers.first, assignment.layers.last
            );
        }
        println!(
            "- Interactive TPOT: {:.2} ms | TPS: {:.2} | pipeline: {:.2} TPS",
            plan.estimated_tpot_ms.unwrap_or_default(),
            plan.estimated_tps.unwrap_or_default(),
            plan.steady_state_tps.unwrap_or_default()
        );
        if let (Some(speculative_tps), Some(draft_tokens)) =
            (plan.speculative_tps, plan.recommended_draft_tokens)
        {
            println!("- speculative: {speculative_tps:.2} TPS with a {draft_tokens}-token draft");
        }
        let best_tps = plan
            .speculative_tps
            .into_iter()
            .chain(plan.estimated_tps)
            .chain(plan.steady_state_tps)
            .fold(0.0f32, f32::max);
        println!(
            "- 40 tok/s target: {}",
            if best_tps >= 40.0 {
                "plausible — validate with a real benchmark"
            } else {
                "out of reach with this plan; see sizing notes"
            }
        );
        for note in &plan.notes {
            println!("- {note}");
        }
    }
    Ok(())
}

pub async fn run(paths: &DataPaths, args: RunArgs) -> Result<()> {
    config::init(paths)?;
    let manifest = load_manifest(paths, &args.model_id)?;
    let bind = args.bind.unwrap_or(config::load(paths)?.api_bind.parse()?);
    if args.native {
        if args.local_model.is_some()
            || args.rpc_endpoint.is_some()
            || args.local_percent.is_some()
            || args.mode != RunMode::Auto
        {
            bail!(
                "the native executor uses --model-id/shards and --rpc-node(s); do not use --local-model, --rpc-endpoint, or --mode"
            );
        }
        let shard_dir = model_dir(paths, &args.model_id).join("shards");
        if args.rpc_nodes.is_some() && args.rpc_node.is_some() {
            bail!("use either --rpc-node or --rpc-nodes, not both");
        }
        let rpc_ids = args
            .rpc_nodes
            .as_deref()
            .map(|value| {
                value
                    .split(',')
                    .map(str::trim)
                    .filter(|id| !id.is_empty())
                    .map(str::to_owned)
                    .collect::<Vec<_>>()
            })
            .or_else(|| args.rpc_node.clone().map(|id| vec![id]))
            .unwrap_or_default();
        let registry_nodes = registry::load(&paths.nodes)?.nodes;
        let mut rpc_ids = rpc_ids;
        rpc_ids.sort_by(|left, right| {
            node_rtt(&registry_nodes, left)
                .partial_cmp(&node_rtt(&registry_nodes, right))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left.cmp(right))
        });
        let local_range = if rpc_ids.is_empty() {
            None
        } else {
            let selected = registry_nodes
                .iter()
                .filter(|node| rpc_ids.iter().any(|id| id == &node.id))
                .cloned()
                .collect::<Vec<_>>();
            let plan = planner::plan(&manifest, &local_profile(), &selected)?
                .into_iter()
                .find(|plan| {
                    matches!(
                        plan.kind,
                        bymesh_protocol::PlanKind::DistributedPipeline
                            | bymesh_protocol::PlanKind::LayerSplit
                    )
                })
                .context("no viable distributed native plan for the selected nodes")?;
            let range = plan
                .local_layers
                .context("native plan has no local stage")?;
            Some((range.first, range.last))
        };
        let (upstream, local_grpc, _worker) = local_worker::start_native(
            &args.model_id,
            &shard_dir,
            local_range,
            rpc_ids.is_empty(),
            args.worker_binary.as_deref(),
        )
        .await?;
        if rpc_ids.is_empty() && args.draft_model.is_none() {
            println!("Native local ByMesh Edge listening on http://{bind}");
            return api::serve(bind, upstream).await;
        }
        let native_draft_model = args
            .draft_model
            .as_ref()
            .map(|model| model.to_string_lossy().into_owned());
        let draft_options = native_draft_model.map(|model| DraftOptions {
            model,
            endpoint: args.draft_endpoint.clone(),
            tokens: args.draft_tokens as usize,
        });
        let pipeline = NativePipeline::build(
            &manifest,
            &args.model_id,
            &local_grpc,
            &rpc_ids,
            &registry_nodes,
            draft_options,
        )
        .await?;
        println!("Distributed native ByMesh Edge listening on http://{bind}");
        println!(
            "Stages: local + {} VPS(s); each token crosses the BYMF pipeline",
            rpc_ids.len()
        );
        return api::serve_native(bind, pipeline).await;
    }
    if args.local_model.is_some()
        || args.rpc_endpoint.is_some()
        || args.rpc_node.is_some()
        || args.rpc_nodes.is_some()
        || args.mode != RunMode::Auto
    {
        if args.rpc_endpoint.is_some() && (args.rpc_node.is_some() || args.rpc_nodes.is_some()) {
            bail!("use either --rpc-endpoint or --rpc-node/--rpc-nodes, not both");
        }
        if args.rpc_node.is_some() && args.rpc_nodes.is_some() {
            bail!("use either --rpc-node or --rpc-nodes, not both");
        }
        if args.mode != RunMode::Auto
            && args.rpc_endpoint.is_none()
            && args.rpc_node.is_none()
            && args.rpc_nodes.is_none()
        {
            bail!("--mode requires --rpc-node, --rpc-nodes, or --rpc-endpoint");
        }
        if args.local_percent.is_some() && args.mode == RunMode::Remote {
            bail!("--local-percent can only be used in hybrid or automatic mode");
        }
        let registry_nodes = registry::load(&paths.nodes)?.nodes;
        let mut rpc_ids = args
            .rpc_nodes
            .as_deref()
            .map(|value| {
                value
                    .split(',')
                    .map(str::trim)
                    .filter(|id| !id.is_empty())
                    .map(str::to_owned)
                    .collect::<Vec<_>>()
            })
            .or_else(|| args.rpc_node.clone().map(|id| vec![id]))
            .unwrap_or_default();
        rpc_ids.sort_by(|left, right| {
            node_rtt(&registry_nodes, left)
                .partial_cmp(&node_rtt(&registry_nodes, right))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left.cmp(right))
        });
        let mut rpc_tunnels = Vec::new();
        let mut rpc_endpoints = Vec::new();
        for node_id in &rpc_ids {
            let node = registry_nodes
                .iter()
                .find(|node| node.id == *node_id)
                .with_context(|| format!("RPC node not found: {node_id}"))?;
            let tunnel = SshRpcTunnel::connect(node, args.rpc_port).await?;
            rpc_endpoints.push(tunnel.endpoint());
            rpc_tunnels.push(tunnel);
        }
        let mut rpc_endpoint = if rpc_endpoints.is_empty() {
            args.rpc_endpoint.clone()
        } else {
            Some(rpc_endpoints.join(","))
        };
        let model_path = args
            .local_model
            .or_else(|| manifest.weights_path.clone().map(Into::into))
            .context("local mode requires --local-model or local weights in the manifest")?;
        let tensor_split = match args.mode {
            RunMode::Remote if !rpc_tunnels.is_empty() => {
                Some(remote_tensor_split(rpc_tunnels.len()))
            }
            RunMode::Hybrid | RunMode::Remote => planner_tensor_split(
                &manifest,
                &registry_nodes,
                &rpc_ids,
                false,
                args.local_percent,
            )?,
            RunMode::Auto if !rpc_tunnels.is_empty() => planner_tensor_split(
                &manifest,
                &registry_nodes,
                &rpc_ids,
                true,
                args.local_percent,
            )?,
            RunMode::Auto => None,
        };
        if args.mode == RunMode::Auto && !rpc_tunnels.is_empty() && tensor_split.is_none() {
            rpc_endpoint = None;
        }
        let engine_bin = super::engine::resolve_local_engine(paths, rpc_endpoint.is_some())?;
        let (upstream, _worker) = local_worker::start(local_worker::LocalWorkerOptions {
            model_id: &args.model_id,
            model_path: &model_path,
            draft_model_path: args.draft_model.as_deref(),
            draft_tokens: args.draft_tokens,
            rpc_endpoint: rpc_endpoint.as_deref(),
            tensor_split: tensor_split.as_deref(),
            context_length: manifest.context_length.clamp(512, 4096),
            engine_bin: Some(&engine_bin),
            worker_binary: args.worker_binary.as_deref(),
        })
        .await?;
        println!("Local ByMesh Edge listening on http://{bind}");
        println!(
            "Model: {} | mode {}{}",
            args.model_id,
            execution_mode(tensor_split.as_deref()),
            rpc_endpoint
                .as_deref()
                .map(|endpoint| format!(" + remote RPC {endpoint}"))
                .unwrap_or_default()
        );
        if let Some(split) = tensor_split.as_deref() {
            println!("Weight split: {}", split_summary(split));
        }
        return api::serve(bind, upstream).await;
    }
    let node_id = args.node.as_deref().context(
        "remote mode requires --node; to combine local computer + VPS use --local-model --rpc-endpoint",
    )?;
    let node = registry::get(&paths.nodes, node_id)?;
    let tunnel = if node.address.transport == Transport::SshTunnel {
        Some(SshTunnel::connect(&node).await?)
    } else {
        None
    };
    let upstream = tunnel
        .as_ref()
        .map(SshTunnel::endpoint)
        .unwrap_or_else(|| node.address.endpoint.clone());
    println!("ByMesh Edge listening on http://{bind}");
    println!("Model: {} | Worker: {}", args.model_id, node_summary(&node));
    api::serve(bind, upstream).await
}

fn remote_tensor_split(rpc_count: usize) -> String {
    std::iter::once("0".to_owned())
        .chain(std::iter::repeat_n("1".to_owned(), rpc_count))
        .collect::<Vec<_>>()
        .join(",")
}

fn execution_mode(tensor_split: Option<&str>) -> &'static str {
    if tensor_split.is_some_and(|split| split.starts_with("0,")) {
        "VPS"
    } else if tensor_split.is_some() {
        "hybrid"
    } else {
        "local"
    }
}

/// Local profile with memory bandwidth measured at runtime, replacing the
/// planner's conservative constant with a real machine value.
fn local_profile() -> bymesh_protocol::HardwareProfile {
    let mut hardware = discover_local_hardware();
    hardware.memory_bandwidth_gbps = bymesh_edge::benchmark::local_memory_bandwidth_gbps();
    hardware
}

fn node_rtt(nodes: &[bymesh_protocol::NodeRecord], node_id: &str) -> f32 {
    nodes
        .iter()
        .find(|node| node.id == node_id)
        .and_then(|node| node.hardware.as_ref())
        .and_then(|hardware| hardware.rtt_p95_ms.or(hardware.rtt_ms))
        .unwrap_or(25.0)
}

fn planner_tensor_split(
    manifest: &ModelManifest,
    nodes: &[bymesh_protocol::NodeRecord],
    rpc_ids: &[String],
    auto_remote: bool,
    local_percent: Option<u8>,
) -> Result<Option<String>> {
    if rpc_ids.is_empty() {
        return Ok(None);
    }
    let selected = nodes
        .iter()
        .filter(|node| rpc_ids.iter().any(|id| id == &node.id))
        .cloned()
        .collect::<Vec<_>>();
    if let Some(local_percent) = local_percent {
        let total = manifest.size_bytes;
        let local = total.saturating_mul(u64::from(local_percent)) / 100;
        let remote = total.saturating_sub(local);
        let capacities = selected
            .iter()
            .filter_map(|node| node.hardware.as_ref().map(|hardware| hardware.ram_bytes))
            .collect::<Vec<_>>();
        let remote_values = if capacities.len() == rpc_ids.len() && !capacities.contains(&0) {
            distribute_budget(remote, &capacities)
        } else {
            distribute_evenly(remote, rpc_ids.len())
        };
        return Ok(Some(
            std::iter::once(local as f32)
                .chain(remote_values.into_iter().map(|value| value as f32))
                .map(|value| format!("{value:.6}"))
                .collect::<Vec<_>>()
                .join(","),
        ));
    }
    let plans = planner::plan(manifest, &local_profile(), &selected)?;
    let hybrid = plans.iter().find(|plan| {
        matches!(
            plan.kind,
            bymesh_protocol::PlanKind::LayerSplit | bymesh_protocol::PlanKind::DistributedPipeline
        )
    });
    if auto_remote && rpc_ids.len() == 1 {
        let local_tps = plans
            .iter()
            .find(|plan| matches!(plan.kind, bymesh_protocol::PlanKind::LocalOnly))
            .and_then(|plan| plan.estimated_tps);
        let remote = plans
            .iter()
            .find(|plan| matches!(plan.kind, bymesh_protocol::PlanKind::EdgeRemote));
        let remote_tps = remote.and_then(|plan| plan.estimated_tps);
        let hybrid_tps = hybrid.and_then(|plan| plan.estimated_tps);
        let best_distributed_tps = [remote_tps, hybrid_tps]
            .into_iter()
            .flatten()
            .reduce(f32::max);
        if let Some(local_tps) = local_tps
            && best_distributed_tps.is_some_and(|distributed_tps| local_tps >= distributed_tps)
        {
            return Ok(None);
        }
        if let Some(remote_tps) = remote_tps
            && hybrid_tps.is_none_or(|hybrid_tps| remote_tps >= hybrid_tps)
        {
            return Ok(Some(remote_tensor_split(1)));
        }
    }
    let Some(plan) = hybrid else { return Ok(None) };
    let mut values = Vec::with_capacity(plan.assignments.len() + 1);
    if let Some(range) = &plan.local_layers {
        values.push(range_weight_bytes(manifest, range) as f32);
    }
    values.extend(
        plan.assignments
            .iter()
            .map(|assignment| range_weight_bytes(manifest, &assignment.layers) as f32),
    );
    let values = safe_tensor_split(manifest, &selected, values);
    Ok(Some(
        values
            .into_iter()
            .map(|value| format!("{value:.6}"))
            .collect::<Vec<_>>()
            .join(","),
    ))
}

/// Leaves headroom for KV cache and runtime buffers on both devices. The
/// planner's layer split is useful for native execution, but llama.cpp RPC
/// splits tensors by device capacity, so a conservative capacity split is
/// safer for the upstream engine.
fn safe_tensor_split(
    manifest: &ModelManifest,
    nodes: &[bymesh_protocol::NodeRecord],
    fallback: Vec<f32>,
) -> Vec<f32> {
    let local = local_profile().ram_bytes;
    let remote_memory = nodes
        .iter()
        .filter_map(|node| node.hardware.as_ref().map(|hardware| hardware.ram_bytes))
        .collect::<Vec<_>>();
    if fallback.len() != remote_memory.len() + 1 || local == 0 || remote_memory.contains(&0) {
        return fallback;
    }

    // ggml-rpc-server has a higher resident-memory multiplier than the raw
    // tensor split. Keep the remote side at roughly half of its RAM and use
    // the local device for the remainder when it still fits.
    let remote_budget = manifest
        .size_bytes
        .saturating_mul(35)
        .saturating_div(100)
        .min(remote_memory.iter().map(|ram| ram / 2).sum());
    let local_budget = manifest.size_bytes.saturating_sub(remote_budget);
    if local_budget <= local.saturating_mul(95) / 100 {
        let remote_weights = distribute_budget(remote_budget, &remote_memory);
        return std::iter::once(local_budget as f32)
            .chain(remote_weights.into_iter().map(|value| value as f32))
            .collect();
    }

    let mut capacities = vec![local.saturating_mul(76) / 100];
    capacities.extend(
        remote_memory
            .into_iter()
            .map(|ram| ram.saturating_mul(76) / 100),
    );
    if capacities.iter().sum::<u64>() < manifest.size_bytes {
        return fallback;
    }
    let total_capacity = capacities.iter().sum::<u64>() as f64;
    capacities
        .into_iter()
        .map(|capacity| (manifest.size_bytes as f64 * capacity as f64 / total_capacity) as f32)
        .collect()
}

fn distribute_budget(total: u64, capacities: &[u64]) -> Vec<u64> {
    let capacity_sum = capacities.iter().sum::<u64>().max(1);
    capacities
        .iter()
        .map(|capacity| {
            (u128::from(total) * u128::from(*capacity) / u128::from(capacity_sum)) as u64
        })
        .collect()
}

fn distribute_evenly(total: u64, count: usize) -> Vec<u64> {
    if count == 0 {
        return Vec::new();
    }
    let count = count as u64;
    (0..count)
        .map(|index| total / count + u64::from(index < total % count))
        .collect()
}

fn split_summary(split: &str) -> String {
    let values = split
        .split(',')
        .filter_map(|value| value.parse::<f64>().ok())
        .collect::<Vec<_>>();
    let total = values.iter().sum::<f64>();
    if total <= 0.0 || values.is_empty() {
        return "unavailable".to_owned();
    }
    let local = values[0] * 100.0 / total;
    let remote = 100.0 - local;
    format!("Local computer {:.1}% | VPS(s) {:.1}%", local, remote)
}

fn range_weight_bytes(manifest: &ModelManifest, range: &bymesh_protocol::LayerRange) -> u64 {
    if let Some(sizes) = &manifest.layer_sizes
        && sizes.len() == manifest.layers as usize
    {
        return sizes[range.first as usize..=range.last as usize]
            .iter()
            .sum();
    }
    let layers = u64::from(manifest.layers).max(1);
    let base = manifest.size_bytes / layers;
    let remainder = manifest.size_bytes % layers;
    (range.first..=range.last)
        .map(|index| base + u64::from(index + 1 == manifest.layers) * remainder)
        .sum()
}

pub fn doctor(paths: &DataPaths) -> Result<()> {
    println!("ByMesh doctor");
    println!(
        "- directory: {} [{}]",
        paths.root.display(),
        state(paths.root.is_dir())
    );
    println!("- configuration: [{}]", state(paths.config.is_file()));
    println!("- node registry: [{}]", state(paths.nodes.is_file()));
    if !paths.config.is_file() || !paths.nodes.is_file() {
        println!("Run `bymesh init` to create local state.");
        return Ok(());
    }
    let nodes = registry::load(&paths.nodes)?;
    println!("- registered nodes: {}", nodes.nodes.len());
    for node in nodes.nodes {
        println!("  - {}: {}", node.id, node.address.endpoint);
    }
    let models = std::fs::read_dir(&paths.models)?
        .flatten()
        .filter(|entry| entry.path().join("manifest.json").is_file())
        .count();
    println!("- registered models: {models}");
    Ok(())
}

fn load_manifest(paths: &DataPaths, model_id: &str) -> Result<ModelManifest> {
    let path = model_dir(paths, model_id).join("manifest.json");
    serde_json::from_slice(&std::fs::read(&path)?)
        .with_context(|| format!("model not registered: {model_id}"))
}

fn state(ok: bool) -> &'static str {
    if ok { "ok" } else { "missing" }
}
