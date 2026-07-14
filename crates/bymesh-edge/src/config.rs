use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub struct DataPaths {
    pub root: PathBuf,
    pub config: PathBuf,
    pub nodes: PathBuf,
    pub models: PathBuf,
    pub cache: PathBuf,
    pub logs: PathBuf,
    pub state: PathBuf,
}

impl DataPaths {
    pub fn from_env() -> Result<Self> {
        let root = std::env::var_os("BYMESH_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".bymesh")))
            .context("defina HOME ou BYMESH_HOME")?;
        Ok(Self::from_root(root))
    }

    pub fn from_root(root: PathBuf) -> Self {
        Self {
            config: root.join("config.toml"),
            nodes: root.join("nodes.json"),
            models: root.join("models"),
            cache: root.join("cache"),
            logs: root.join("logs"),
            state: root.join("state"),
            root,
        }
    }

    pub fn create(&self) -> Result<()> {
        for path in [
            &self.root,
            &self.models,
            &self.cache,
            &self.logs,
            &self.state,
        ] {
            std::fs::create_dir_all(path)
                .with_context(|| format!("could not create {}", path.display()))?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EdgeConfig {
    pub api_bind: String,
    pub log_level: String,
    pub memory_reserve_percent: u8,
}

impl Default for EdgeConfig {
    fn default() -> Self {
        Self {
            api_bind: "127.0.0.1:11435".into(),
            log_level: "info".into(),
            memory_reserve_percent: 20,
        }
    }
}

pub fn init(paths: &DataPaths) -> Result<()> {
    paths.create()?;
    if !paths.config.exists() {
        let content = toml::to_string_pretty(&EdgeConfig::default())?;
        std::fs::write(&paths.config, content)?;
    }
    if !paths.nodes.exists() {
        std::fs::write(&paths.nodes, "{\"nodes\":[]}")?;
    }
    Ok(())
}

pub fn load(paths: &DataPaths) -> Result<EdgeConfig> {
    let raw = std::fs::read_to_string(&paths.config)
        .with_context(|| format!("could not read {}", paths.config.display()))?;
    Ok(toml::from_str(&raw)?)
}
