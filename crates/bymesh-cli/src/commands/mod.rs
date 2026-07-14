mod benchmark;
mod engine;
mod local_worker;
mod model;
mod node;
pub(crate) mod node_probe;
mod pipeline_probe;
mod system;

use crate::cli::Command;
use anyhow::Result;
use bymesh_edge::config::DataPaths;

pub async fn execute(paths: &DataPaths, command: Command) -> Result<()> {
    match command {
        Command::Init => system::init(paths),
        Command::Node { command } => node::run(paths, command).await,
        Command::Model { command } => model::run(paths, command),
        Command::Plan { model_id } => system::plan(paths, &model_id),
        Command::Run(args) => system::run(paths, args).await,
        Command::Benchmark(args) => benchmark::run(paths, args).await,
        Command::Engine { command } => match command {
            crate::cli::EngineCommand::Install(args) => engine::install(paths, args),
        },
        Command::Doctor => system::doctor(paths),
    }
}
