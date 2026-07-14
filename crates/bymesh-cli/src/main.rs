mod api;
mod cli;
mod commands;
mod draft;
mod native_pipeline;
mod tunnel;

use anyhow::Result;
use clap::Parser;

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .json()
        .with_env_filter("info")
        .init();
    let cli = cli::Cli::parse();
    let paths = bymesh_edge::config::DataPaths::from_env()?;
    commands::execute(&paths, cli.command).await
}
