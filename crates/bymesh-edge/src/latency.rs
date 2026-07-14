pub const TARGET_TPS: f32 = 40.0;
const MAX_TPOT_MS: f32 = 1_000.0 / TARGET_TPS;

#[derive(Debug, Clone, Copy)]
pub struct LatencyEstimate {
    pub network_ms: f32,
    pub tpot_ms: f32,
    pub tps: f32,
    pub target_tps: f32,
}

impl LatencyEstimate {
    pub fn target_is_viable(self) -> bool {
        self.tpot_ms <= MAX_TPOT_MS
    }

    pub fn summary(self) -> String {
        let verdict = if self.target_is_viable() {
            "compatible with the 40 tok/s target"
        } else {
            "below the 40 tok/s target"
        };
        format!(
            "network {:.1} ms, TPOT {:.1} ms, maximum {:.1} tok/s; {verdict}",
            self.network_ms, self.tpot_ms, self.tps
        )
    }
}

pub fn estimate(
    rtt_p95_ms: f32,
    bandwidth_mbps: f32,
    activation_bytes: u64,
    local_compute_ms: f32,
    remote_compute_ms: f32,
) -> LatencyEstimate {
    let transfer_ms = activation_bytes as f32 * 8.0 / bandwidth_mbps.max(0.1) / 1_000.0;
    let network_ms = rtt_p95_ms.max(0.0) / 2.0 + transfer_ms;
    let tpot_ms = (network_ms + local_compute_ms.max(0.0) + remote_compute_ms.max(0.0)).max(0.1);
    LatencyEstimate {
        network_ms,
        tpot_ms,
        tps: 1_000.0 / tpot_ms,
        target_tps: TARGET_TPS,
    }
}

#[cfg(test)]
mod tests {
    use super::estimate;

    #[test]
    fn rejects_wan_latency_for_forty_tokens() {
        let estimate = estimate(80.0, 100.0, 16 * 1024, 5.0, 5.0);
        assert!(!estimate.target_is_viable());
        assert!(estimate.tps < 40.0);
    }

    #[test]
    fn accepts_fast_private_link() {
        let estimate = estimate(2.0, 1_000.0, 16 * 1024, 5.0, 5.0);
        assert!(estimate.target_is_viable());
    }
}
