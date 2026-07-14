use crate::cli::BenchmarkArgs;
use anyhow::Result;
use bymesh_edge::{config::DataPaths, engine_benchmark, registry};

pub(crate) async fn run(paths: &DataPaths, args: BenchmarkArgs) -> Result<()> {
    let result = engine_benchmark::run(
        &args.endpoint,
        &args.model_id,
        &args.engine,
        &args.prompt,
        args.max_tokens,
    )
    .await?;
    println!(
        "{} / {}: {:.2} tok/s, {:.2} ms, {} completion tokens, {} prompt tokens",
        result.model_id,
        result.engine,
        result.tokens_per_second,
        result.elapsed_ms,
        result.completion_tokens,
        result.prompt_tokens.unwrap_or_default()
    );
    if let Some(node_id) = args.record_node {
        let mut node = registry::get(&paths.nodes, &node_id)?;
        let hardware = node.hardware.get_or_insert_with(Default::default);
        hardware
            .engine_benchmarks
            .retain(|entry| entry.model_id != result.model_id || entry.engine != result.engine);
        hardware.engine_benchmarks.push(result.clone());
        registry::update(&paths.nodes, node)?;
        println!("benchmark recorded in the profile for {node_id}");
    }
    Ok(())
}
