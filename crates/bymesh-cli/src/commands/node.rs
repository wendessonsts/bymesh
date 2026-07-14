use super::{node_probe, pipeline_probe};
use crate::cli::NodeCommand;
use anyhow::{Context, Result, bail};
use bymesh_edge::{
    benchmark, bootstrap,
    config::{self, DataPaths},
    engine_benchmark, node_summary, registry,
};
use bymesh_protocol::NodeStatus;

pub async fn run(paths: &DataPaths, command: NodeCommand) -> Result<()> {
    config::init(paths)?;
    match command {
        NodeCommand::List => list(paths),
        NodeCommand::Add(args) => add(paths, *args),
        NodeCommand::Benchmark { node_id } => measure(paths, &node_id),
        NodeCommand::BenchmarkPair { from, to } => measure_pair(paths, &from, &to),
        NodeCommand::EngineBenchmark(args) => engine_measure(paths, args).await,
        NodeCommand::PipelineProbe(args) => pipeline_probe::run(paths, args).await,
        NodeCommand::SessionProbe(args) => node_probe::session_probe(paths, args).await,
        NodeCommand::GrpcProbe(args) => node_probe::grpc_probe(paths, args).await,
    }
}

async fn engine_measure(paths: &DataPaths, args: crate::cli::EngineBenchmarkArgs) -> Result<()> {
    let node = registry::get(&paths.nodes, &args.node_id)?;
    let tunnel = if node.address.transport == bymesh_protocol::Transport::SshTunnel {
        Some(crate::tunnel::SshTunnel::connect(&node).await?)
    } else {
        None
    };
    let endpoint = tunnel
        .as_ref()
        .map(crate::tunnel::SshTunnel::endpoint)
        .unwrap_or_else(|| node.address.endpoint.clone());
    let result = engine_benchmark::run(
        &endpoint,
        &args.model_id,
        &args.engine,
        &args.prompt,
        args.max_tokens,
    )
    .await?;
    let mut updated = node;
    let hardware = updated.hardware.get_or_insert_with(Default::default);
    hardware
        .engine_benchmarks
        .retain(|entry| entry.model_id != result.model_id || entry.engine != result.engine);
    hardware.engine_benchmarks.push(result.clone());
    registry::update(&paths.nodes, updated)?;
    println!(
        "{} / {}: {:.2} tok/s, {:.2} ms total, {} tokens",
        result.model_id,
        result.engine,
        result.tokens_per_second,
        result.elapsed_ms,
        result.completion_tokens
    );
    match result.acceptance_rate {
        Some(rate) => println!(
            "draft acceptance: {rate:.2} ({} of {} tokens)",
            result.draft_tokens_accepted.unwrap_or_default(),
            result.draft_tokens_proposed.unwrap_or_default()
        ),
        None => println!(
            "draft acceptance: not measured (start the engine with --draft-model to measure α)"
        ),
    }
    Ok(())
}

fn measure_pair(paths: &DataPaths, from_id: &str, to_id: &str) -> Result<()> {
    if from_id == to_id {
        bail!("the two nodes in a pair must be different");
    }
    let from = registry::get(&paths.nodes, from_id)?;
    let to = registry::get(&paths.nodes, to_id)?;
    let link = benchmark::measure_peer_rtt(&from, &to, 9)?;
    let mut updated = from;
    updated
        .peer_links
        .retain(|entry| entry.peer_id != link.peer_id);
    updated.peer_links.push(link.clone());
    registry::update(&paths.nodes, updated)?;
    println!(
        "{from_id} → {to_id}: RTT p50 {:.2} ms, p95 {:.2} ms",
        link.rtt_p50_ms, link.rtt_p95_ms
    );
    Ok(())
}

fn measure(paths: &DataPaths, node_id: &str) -> Result<()> {
    let node = registry::get(&paths.nodes, node_id)?;
    let hardware = benchmark::run(&node, benchmark::require_profile(&node)?)?;
    let mut updated = node;
    updated.hardware = Some(hardware.clone());
    registry::update(&paths.nodes, updated)?;
    println!(
        "{}: RAM {:.2} GB/s, network {:.1} Mbps, RTT p50 {:.1} ms, p95 {:.1} ms, jitter {:.1} ms",
        node_id,
        hardware.memory_bandwidth_gbps.unwrap_or_default(),
        hardware.network_bandwidth_mbps.unwrap_or_default(),
        hardware.rtt_ms.unwrap_or_default(),
        hardware.rtt_p95_ms.unwrap_or_default(),
        hardware.jitter_ms.unwrap_or_default()
    );
    Ok(())
}

fn list(paths: &DataPaths) -> Result<()> {
    let registry = registry::load(&paths.nodes)?;
    if registry.nodes.is_empty() {
        println!("No nodes registered.");
    } else {
        println!(
            "ID       ADDRESS                   CPU/RAM                  STATUS       ENDPOINT"
        );
        for node in registry.nodes {
            println!("{}", node_summary(&node));
        }
    }
    Ok(())
}

fn add(paths: &DataPaths, args: crate::cli::AddNodeArgs) -> Result<()> {
    let address = registry::parse_target(
        &args.target,
        registry::TargetOptions {
            port: args.port,
            ssh_key: args.ssh_key,
            endpoint: args.endpoint,
            grpc_endpoint: args.grpc_endpoint,
            grpc_tls_domain: args.grpc_tls_domain,
            grpc_ca: args.grpc_ca,
            grpc_client_cert: args.grpc_client_cert,
            grpc_client_key: args.grpc_client_key,
        },
    )?;
    let mut node = registry::add(&paths.nodes, address)?;
    if args.no_bootstrap {
        println!("{} registered without bootstrap", node.id);
        return Ok(());
    }
    let worker_binary = resolve_worker_binary(args.worker_binary)?;
    match bootstrap::bootstrap(
        &mut node,
        worker_binary.as_deref(),
        args.backend_url.as_deref(),
        args.model_path.as_deref(),
        args.rpc_endpoint.as_deref(),
        args.rpc_binary.as_deref(),
        args.rpc_port,
    ) {
        Ok(()) => {
            registry::update(&paths.nodes, node.clone())?;
            println!("{} ready: {}", node.id, node_summary(&node));
            Ok(())
        }
        Err(error) => {
            node.status = NodeStatus::Offline;
            registry::update(&paths.nodes, node)?;
            Err(error)
        }
    }
}

fn resolve_worker_binary(explicit: Option<String>) -> Result<Option<String>> {
    if let Some(path) = explicit {
        if std::path::Path::new(&path).is_file() {
            return Ok(Some(path));
        }
        bail!("worker not found: {path}");
    }
    let sibling = std::env::current_exe()?
        .parent()
        .context("executable has no directory")?
        .join("bymesh-worker");
    if sibling.is_file() {
        return Ok(Some(sibling.display().to_string()));
    }
    Ok(None)
}
