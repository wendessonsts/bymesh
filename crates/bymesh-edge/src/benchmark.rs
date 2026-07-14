use crate::network;
use crate::ssh;
use anyhow::{Context, Result, bail};
use bymesh_protocol::{HardwareProfile, NodeRecord, PeerLinkRecord};
use chrono::Utc;

pub fn run(node: &NodeRecord, mut hardware: HardwareProfile) -> Result<HardwareProfile> {
    let memory_command = "if command -v python3 >/dev/null 2>&1; then python3 -c 'import time; s=bytearray(67108864); d=bytearray(67108864); t=time.perf_counter(); [d.__setitem__(slice(None), s) for _ in range(8)]; print(time.perf_counter()-t)'; else /usr/bin/time -f '%e' dd if=/dev/zero of=/dev/null bs=1M count=128 status=none 2>&1; fi";
    let output = ssh::run(node, memory_command)?;
    let network = network::measure_rtt(&node.address.host, 7);
    hardware.rtt_ms = network.rtt_p50_ms;
    hardware.rtt_p95_ms = network.rtt_p95_ms;
    hardware.jitter_ms = network.jitter_ms;
    hardware.network_bandwidth_mbps = ssh::measure_download(node, 16 * 1_048_576).ok();
    hardware.memory_bandwidth_gbps = parse_seconds(&output).map(|seconds| 0.536_870_9 / seconds);
    if hardware.memory_bandwidth_gbps.is_none() {
        hardware.memory_bandwidth_gbps = Some(0.0);
    }
    Ok(hardware)
}

fn parse_seconds(output: &str) -> Option<f32> {
    output
        .lines()
        .rev()
        .find_map(|line| line.trim().parse::<f32>().ok())
        .filter(|seconds| *seconds > 0.0)
}

pub fn require_profile(node: &NodeRecord) -> Result<HardwareProfile> {
    node.hardware
        .clone()
        .context("node hardware has not been discovered yet")
}

/// Local memory bandwidth measured by copying (memcpy). Copying generates read
/// and write traffic, so the reported value is a conservative proxy for read
/// bandwidth, consistent with the remote `dd` benchmark.
pub fn local_memory_bandwidth_gbps() -> Option<f32> {
    const BYTES: usize = 256 * 1024 * 1024;
    let source = vec![1u8; BYTES];
    let mut destination = vec![0u8; BYTES];
    let mut samples = Vec::with_capacity(5);
    for _ in 0..5 {
        let started = std::time::Instant::now();
        destination.copy_from_slice(&source);
        std::hint::black_box(destination.as_slice());
        let seconds = started.elapsed().as_secs_f32();
        if seconds > 0.0 {
            samples.push(BYTES as f32 / seconds / 1_000_000_000.0);
        }
    }
    if samples.is_empty() {
        return None;
    }
    samples.sort_by(f32::total_cmp);
    Some(samples[samples.len() / 2])
}

/// Measures TCP RTT from one node to another by running the measurement over
/// SSH at the source node. It targets the destination SSH port, which is already accessible between
/// VPSs from the same provider without opening new ports.
pub fn measure_peer_rtt(from: &NodeRecord, to: &NodeRecord, samples: u8) -> Result<PeerLinkRecord> {
    let samples = samples.clamp(3, 30);
    let script = format!(
        "bash -c 'for i in $(seq 1 {samples}); do s=$(date +%s%N); exec 3<>/dev/tcp/{host}/{port}; e=$(date +%s%N); exec 3>&-; echo $((e-s)); done'",
        host = to.address.host,
        port = to.address.port,
    );
    let output = ssh::run(from, &script)?;
    let mut values: Vec<f32> = output
        .lines()
        .filter_map(|line| line.trim().parse::<u64>().ok())
        .map(|nanoseconds| nanoseconds as f32 / 1_000_000.0)
        .collect();
    if values.is_empty() {
        bail!(
            "no RTT sample between {} and {}; check TCP access",
            from.id,
            to.id
        );
    }
    values.sort_by(f32::total_cmp);
    Ok(PeerLinkRecord {
        peer_id: to.id.clone(),
        rtt_p50_ms: percentile(&values, 0.50),
        rtt_p95_ms: percentile(&values, 0.95),
        measured_at: Utc::now(),
    })
}

fn percentile(values: &[f32], quantile: f32) -> f32 {
    let index = ((values.len() - 1) as f32 * quantile).round() as usize;
    values[index.min(values.len() - 1)]
}
