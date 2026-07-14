use crate::cli::{DistributeModelArgs, InspectModelArgs, ModelCommand, PackModelArgs};
use anyhow::{Context, Result, bail};
use bymesh_edge::{
    checksum_file,
    config::{self, DataPaths},
    discover_local_hardware,
    model::{inspect_gguf, sha256_file},
    model_dir, registry, transfer,
};
use bymesh_protocol::ModelManifest;
use std::path::PathBuf;

pub fn run(paths: &DataPaths, command: ModelCommand) -> Result<()> {
    config::init(paths)?;
    match command {
        ModelCommand::List => list(paths),
        ModelCommand::Pull(args) => import(paths, args),
        ModelCommand::Distribute(args) => distribute(paths, args),
        ModelCommand::Inspect(args) => inspect(args),
        ModelCommand::Pack(args) => pack(paths, args),
        ModelCommand::VerifyShards { directory } => verify_shards(&directory),
    }
}

fn verify_shards(directory: &std::path::Path) -> Result<()> {
    let store = bymesh_protocol::ShardStore::load(directory)
        .with_context(|| format!("failed to validate shards in {}", directory.display()))?;
    println!(
        "valid shards: {} | tensors: {} | layers: {}",
        store.shards.len(),
        store.tensor_count(),
        store
            .layers()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    );
    Ok(())
}

fn pack(paths: &DataPaths, args: PackModelArgs) -> Result<()> {
    let model_dir = model_dir(paths, &args.model_id);
    let manifest: ModelManifest = serde_json::from_slice(
        &std::fs::read(model_dir.join("manifest.json"))
            .with_context(|| format!("model not registered: {}", args.model_id))?,
    )?;
    let source = manifest
        .weights_path
        .map(PathBuf::from)
        .filter(|path| path.is_file())
        .unwrap_or_else(|| model_dir.join("weights.gguf"));
    let output = args.output.unwrap_or_else(|| model_dir.join("shards"));
    let packed = bymesh_edge::shards::pack_gguf(&source, &output, args.max_bytes)?;
    println!(
        "{} shard(s) created at {}",
        packed.shards.len(),
        output.display()
    );
    for shard in packed.shards {
        println!("- {}: {} bytes", shard.file, shard.size_bytes);
    }
    Ok(())
}

fn distribute(paths: &DataPaths, args: DistributeModelArgs) -> Result<()> {
    let local_dir = model_dir(paths, &args.model_id);
    let local = local_dir.join("weights.gguf");
    if !local.is_file() {
        bail!("weights not found for model: {}", args.model_id);
    }
    let manifest: ModelManifest = serde_json::from_slice(
        &std::fs::read(local_dir.join("manifest.json"))
            .with_context(|| format!("model not registered: {}", args.model_id))?,
    )?;
    let remote_name = args.model_id.replace(['/', '\\'], "_");
    let node_ids = args
        .node
        .split(',')
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .collect::<Vec<_>>();
    if node_ids.is_empty() {
        bail!("provide at least one node with --node");
    }
    let nodes = node_ids
        .iter()
        .map(|id| registry::get(&paths.nodes, id))
        .collect::<Result<Vec<_>>>()?;
    let plan = bymesh_edge::planner::plan(&manifest, &discover_local_hardware(), &nodes)
        .ok()
        .and_then(|plans| {
            plans.into_iter().find(|plan| {
                matches!(
                    plan.kind,
                    bymesh_protocol::PlanKind::DistributedPipeline
                        | bymesh_protocol::PlanKind::LayerSplit
                )
            })
        });
    let shards = local_dir.join("shards");
    for node in &nodes {
        let report = transfer::distribute(node, &local, &remote_name)?;
        println!("Model distributed to {}", node.id);
        println!("Destino: {}", report.remote_path);
        println!("Resumed from: {} bytes", report.resumed_from);
        println!("Sent: {} bytes", report.bytes_sent);
        println!("Checksum: {}", report.checksum);
        let range = plan.as_ref().and_then(|plan| {
            plan.assignments
                .iter()
                .find(|assignment| assignment.node_id == node.id)
                .map(|assignment| (assignment.layers.first, assignment.layers.last))
        });
        if shards.join("manifest.json").is_file() {
            let native_final = plan.as_ref().is_some_and(|plan| {
                plan.assignments
                    .last()
                    .is_some_and(|assignment| assignment.node_id == node.id)
            });
            let shard_path =
                transfer::distribute_shards(node, &shards, &remote_name, range, native_final)?;
            println!(
                "Native shards: {shard_path}{}",
                range
                    .map(|(first, last)| format!(" (layers {first}–{last})"))
                    .unwrap_or_default()
            );
        } else {
            println!("Warning: BYMF shards not found; run model pack before --native mode");
        }
    }
    Ok(())
}

fn list(paths: &DataPaths) -> Result<()> {
    for entry in std::fs::read_dir(&paths.models)?.flatten() {
        if entry.path().join("manifest.json").is_file() {
            println!("{}", entry.file_name().to_string_lossy());
        }
    }
    Ok(())
}

fn import(paths: &DataPaths, args: crate::cli::PullModelArgs) -> Result<()> {
    let file = args
        .file
        .context("model pull requires --file with the model weights")?;
    let inspection = inspect_gguf(&file)?;
    let layers = args
        .layers
        .or(inspection.layers)
        .context("layers not found; provide --layers")?;
    let parameters = args
        .parameters
        .or_else(|| non_zero(inspection.parameter_count))
        .context("parameters not found; provide --parameters")?;
    let architecture = inspection
        .architecture
        .clone()
        .unwrap_or_else(|| "unknown".into());
    let dir = model_dir(paths, &args.model_id);
    std::fs::create_dir_all(&dir)?;
    let destination = dir.join("weights.gguf");
    std::fs::copy(&file, &destination)
        .with_context(|| format!("could not copy {}", file.display()))?;
    let size_bytes = std::fs::metadata(&destination)?.len();
    let checksum = Some(checksum_file(&destination)?);
    let weights_path = Some(destination.display().to_string());
    let manifest = ModelManifest {
        model_id: args.model_id.clone(),
        format: "gguf".into(),
        architecture,
        layers,
        parameters,
        active_parameters: bymesh_edge::gguf::active_parameter_count(&inspection),
        quantization_bits: args.quantization_bits,
        size_bytes,
        context_length: args.context.or(inspection.context_length).unwrap_or(4096),
        hidden_size: inspection.hidden_size,
        layer_sizes: bymesh_edge::model::layer_byte_sizes(&inspection, layers),
        weights_path,
        checksum,
        gguf_version: Some(inspection.header.version),
        tensor_count: Some(inspection.header.tensor_count),
        transformer_config: bymesh_edge::gguf::transformer_config(&inspection),
        tokenizer: inspection.tokenizer.clone(),
    };
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    println!("Model registered at {}", dir.display());
    println!("SHA-256: {}", sha256_file(&destination)?);
    Ok(())
}

fn inspect(args: InspectModelArgs) -> Result<()> {
    let inspection = inspect_gguf(&args.file)?;
    println!("file: {}", args.file.display());
    println!("GGUF: v{}", inspection.header.version);
    println!("tensors: {}", inspection.header.tensor_count);
    println!(
        "architecture: {}",
        inspection.architecture.as_deref().unwrap_or("desconhecida")
    );
    println!(
        "layers: {}",
        inspection
            .layers
            .map(|value| value.to_string())
            .unwrap_or_else(|| "desconhecidas".into())
    );
    println!("parameters: {}", inspection.parameter_count);
    println!(
        "contexto: {}",
        inspection
            .context_length
            .map(|value| value.to_string())
            .unwrap_or_else(|| "unknown".into())
    );
    println!(
        "hidden size: {}",
        inspection
            .hidden_size
            .map(|value| value.to_string())
            .unwrap_or_else(|| "unknown".into())
    );
    println!("alinhamento: {}", inspection.alignment);
    let known_bytes: u64 = inspection
        .tensors
        .iter()
        .filter_map(|tensor| tensor.byte_size)
        .sum();
    let unknown_tensors = inspection
        .tensors
        .iter()
        .filter(|tensor| tensor.byte_size.is_none())
        .count();
    println!("known tensor bytes: {known_bytes}");
    println!("tensors without safe size calculation: {unknown_tensors}");
    println!("tensors per layer: {}", count_layer_tensors(&inspection));
    Ok(())
}

fn count_layer_tensors(inspection: &bymesh_edge::model::GgufInspection) -> usize {
    inspection
        .tensors
        .iter()
        .filter(|tensor| tensor.layer.is_some())
        .count()
}

fn non_zero(value: u64) -> Option<u64> {
    (value > 0).then_some(value)
}
