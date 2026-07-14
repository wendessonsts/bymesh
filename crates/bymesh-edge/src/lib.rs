pub mod benchmark;
pub mod bootstrap;
pub mod config;
pub mod engine_benchmark;
pub mod gguf;
pub mod latency;
pub mod model;
pub mod network;
pub mod partition;
pub mod planner;
pub mod registry;
pub mod shards;
pub mod spec_plan;
pub mod speculative;
pub mod ssh;
pub mod transfer;

use anyhow::{Context, Result};
use bymesh_protocol::{HardwareProfile, NodeRecord};
use std::path::{Path, PathBuf};
use sysinfo::{CpuRefreshKind, MemoryRefreshKind, RefreshKind, System};

pub fn discover_local_hardware() -> HardwareProfile {
    let mut system = System::new_with_specifics(
        RefreshKind::nothing()
            .with_cpu(CpuRefreshKind::everything())
            .with_memory(MemoryRefreshKind::everything()),
    );
    system.refresh_cpu_all();
    system.refresh_memory();
    let cpu = system.cpus().first();
    HardwareProfile {
        cpu_vendor: cpu.map(|c| c.vendor_id().to_string()).unwrap_or_default(),
        cpu_model: cpu.map(|c| c.brand().to_string()).unwrap_or_default(),
        vcpus: system.cpus().len() as u32,
        ram_bytes: system.total_memory(),
        available_ram_bytes: system.available_memory(),
        architecture: std::env::consts::ARCH.to_string(),
        avx2: false,
        avx512: false,
        fma: false,
        memory_bandwidth_gbps: None,
        network_bandwidth_mbps: None,
        rtt_ms: None,
        rtt_p95_ms: None,
        jitter_ms: None,
        engine_benchmarks: Vec::new(),
    }
}

pub fn checksum_file(path: &Path) -> Result<String> {
    let mut file =
        std::fs::File::open(path).with_context(|| format!("could not open {}", path.display()))?;
    let mut hasher = blake3::Hasher::new();
    std::io::copy(&mut file, &mut hasher).context("failed to calculate checksum")?;
    Ok(format!("blake3:{}", hasher.finalize().to_hex()))
}

pub fn model_dir(paths: &config::DataPaths, model_id: &str) -> PathBuf {
    paths.models.join(model_id.replace(['/', '\\'], "_"))
}

pub fn node_summary(node: &NodeRecord) -> String {
    let hardware = node.hardware.as_ref();
    format!(
        "{:<8} {:<24} {:>5} vCPU {:>8} RAM {:<11} {}",
        node.id,
        format!(
            "{}@{}:{}",
            node.address.user, node.address.host, node.address.port
        ),
        hardware.map(|h| h.vcpus).unwrap_or(0),
        hardware
            .map(|h| format_bytes(h.ram_bytes))
            .unwrap_or_else(|| "unknown".into()),
        format!("{:?}", node.status),
        node.address.endpoint
    )
}

pub fn format_bytes(bytes: u64) -> String {
    const GB: f64 = 1_073_741_824.0;
    if bytes >= 1_073_741_824 {
        format!("{:.1} GB", bytes as f64 / GB)
    } else {
        format!("{} MB", bytes / 1_048_576)
    }
}
