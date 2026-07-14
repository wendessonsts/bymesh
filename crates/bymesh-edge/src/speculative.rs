#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerificationResult {
    pub emitted_tokens: Vec<u32>,
    pub accepted_draft_tokens: usize,
    pub rejected: bool,
}

impl VerificationResult {
    pub fn acceptance_rate(&self, proposed: usize) -> f32 {
        if proposed == 0 {
            return 0.0;
        }
        self.accepted_draft_tokens as f32 / proposed as f32
    }
}

/// Verifies a draft-model proposal against target-model tokens.
///
/// `target_tokens` must contain a prediction for each draft token and,
/// optionally, a bonus token at the end. The first mismatch emits the target
/// token at that position; when the full proposal is accepted, the bonus token
/// is emitted to preserve normal decoding progress.
pub fn verify(draft_tokens: &[u32], target_tokens: &[u32]) -> VerificationResult {
    let accepted = draft_tokens
        .iter()
        .zip(target_tokens.iter())
        .take_while(|(draft, target)| draft == target)
        .count();
    let rejected = accepted < draft_tokens.len();
    let mut emitted_tokens = draft_tokens[..accepted].to_vec();
    if rejected {
        if let Some(target) = target_tokens.get(accepted) {
            emitted_tokens.push(*target);
        }
    } else if let Some(bonus) = target_tokens.get(draft_tokens.len()) {
        emitted_tokens.push(*bonus);
    }
    VerificationResult {
        emitted_tokens,
        accepted_draft_tokens: accepted,
        rejected,
    }
}

#[cfg(test)]
mod tests {
    use super::verify;

    #[test]
    fn accepts_prefix_and_target_replacement() {
        let result = verify(&[10, 11, 12], &[10, 11, 99, 100]);
        assert_eq!(result.emitted_tokens, vec![10, 11, 99]);
        assert_eq!(result.accepted_draft_tokens, 2);
        assert!(result.rejected);
    }

    #[test]
    fn emits_bonus_after_full_acceptance() {
        let result = verify(&[10, 11], &[10, 11, 12]);
        assert_eq!(result.emitted_tokens, vec![10, 11, 12]);
        assert_eq!(result.accepted_draft_tokens, 2);
        assert!(!result.rejected);
    }
}
