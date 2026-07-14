//! Speculative decoding sizing for distributed inference.
//!
//! On a WAN, link latency dominates token cost. Speculative decoding amortizes
//! it: one round proposes `K` draft tokens and the
//! pipeline verifies them in one batch (in memory-bound execution, reading the
//! weights once serves all K tokens) and emits `E(α, K)` tokens per round.
//!
//! TPOT_efetivo = (K·t_draft + t_verify·φ(K) + L_links + K·t_payload) / E(α, K)
//!
//! where `E(α, K) = (1 − α^{K+1}) / (1 − α)` is the expected number of tokens
//! emitted per round with acceptance rate `α` (including the target model's
//! correction or bonus token). Batched verification preserves the target
//! distribution exactly: low `α` reduces speed, not quality.

/// Compute overhead per additional token in the verification batch.
/// Weight reads dominate on CPU; this term covers activations and attention.
const BATCH_OVERHEAD_PER_TOKEN: f32 = 0.02;

/// Conservative acceptance rate for a draft aligned with the target family.
/// Public measurements range from 0.6–0.85; use the useful lower bound.
pub const DEFAULT_ACCEPTANCE_RATE: f32 = 0.6;

/// Typical ratio between bytes read by the draft and target (draft ~20× smaller).
pub const DEFAULT_DRAFT_READ_RATIO: f32 = 0.05;

#[derive(Debug, Clone, Copy)]
pub struct SpeculativeAssumptions {
    pub acceptance_rate: f32,
    pub draft_tpot_ms: f32,
}

/// Costs of one verification round, derived from the pipeline plan.
#[derive(Debug, Clone, Copy)]
pub struct RoundCost {
    /// Compute for one token crossing all stages (without network).
    pub verify_compute_ms: f32,
    /// Fixed round latency: sum of RTT_p95/2 across all links.
    pub link_latency_ms: f32,
    /// Activation payload cost per draft token across all links.
    pub payload_ms_per_token: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct SpeculativeEstimate {
    pub draft_tokens: u32,
    pub effective_tpot_ms: f32,
    pub expected_emitted: f32,
}

/// Expected tokens per round: accepted prefix plus correction/bonus token.
pub fn expected_emitted(acceptance_rate: f32, draft_tokens: u32) -> f32 {
    let alpha = acceptance_rate.clamp(0.0, 0.999);
    (1.0 - alpha.powi(draft_tokens as i32 + 1)) / (1.0 - alpha)
}

pub fn effective_tpot_ms(
    assumptions: SpeculativeAssumptions,
    cost: RoundCost,
    draft_tokens: u32,
) -> f32 {
    let batch_factor = 1.0 + BATCH_OVERHEAD_PER_TOKEN * draft_tokens.saturating_sub(1) as f32;
    let round_ms = draft_tokens as f32 * assumptions.draft_tpot_ms.max(0.0)
        + cost.verify_compute_ms.max(0.0) * batch_factor
        + cost.link_latency_ms.max(0.0)
        + draft_tokens as f32 * cost.payload_ms_per_token.max(0.0);
    round_ms / expected_emitted(assumptions.acceptance_rate, draft_tokens)
}

/// Finds the block size `K` that minimizes effective TPOT.
pub fn optimal_draft_length(
    assumptions: SpeculativeAssumptions,
    cost: RoundCost,
    max_draft_tokens: u32,
) -> SpeculativeEstimate {
    (1..=max_draft_tokens.max(1))
        .map(|draft_tokens| SpeculativeEstimate {
            draft_tokens,
            effective_tpot_ms: effective_tpot_ms(assumptions, cost, draft_tokens),
            expected_emitted: expected_emitted(assumptions.acceptance_rate, draft_tokens),
        })
        .min_by(|left, right| {
            left.effective_tpot_ms
                .partial_cmp(&right.effective_tpot_ms)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .expect("draft range is never empty")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wan_cost() -> RoundCost {
        RoundCost {
            verify_compute_ms: 30.0,
            link_latency_ms: 40.0,
            payload_ms_per_token: 0.1,
        }
    }

    #[test]
    fn expected_emitted_matches_geometric_series() {
        assert!((expected_emitted(0.0, 8) - 1.0).abs() < 1e-6);
        // α=0.5, K=3: 1 + 0.5 + 0.25 + 0.125 = 1.875
        assert!((expected_emitted(0.5, 3) - 1.875).abs() < 1e-6);
        // α→1 tende a K+1
        assert!(expected_emitted(0.999, 8) > 8.9);
    }

    #[test]
    fn speculation_amortizes_wan_latency() {
        let assumptions = SpeculativeAssumptions {
            acceptance_rate: 0.7,
            draft_tpot_ms: 2.0,
        };
        let sequential_tpot = effective_tpot_ms(assumptions, wan_cost(), 0)
            .max(wan_cost().verify_compute_ms + wan_cost().link_latency_ms);
        let best = optimal_draft_length(assumptions, wan_cost(), 16);
        assert!(best.draft_tokens > 1);
        assert!(best.effective_tpot_ms < sequential_tpot);
    }

    #[test]
    fn slow_draft_keeps_small_blocks() {
        let assumptions = SpeculativeAssumptions {
            acceptance_rate: 0.6,
            draft_tpot_ms: 50.0,
        };
        let best = optimal_draft_length(assumptions, wan_cost(), 16);
        assert!(best.draft_tokens <= 2);
    }
}
