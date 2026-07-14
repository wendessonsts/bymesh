use anyhow::{Context, Result, bail};
use bymesh_protocol::{ChatMessage, EngineBenchmarkRecord};
use chrono::Utc;
use reqwest::Client;
use serde_json::{Value, json};
use std::time::Instant;

pub async fn run(
    endpoint: &str,
    model_id: &str,
    engine: &str,
    prompt: &str,
    max_tokens: u32,
) -> Result<EngineBenchmarkRecord> {
    if prompt.trim().is_empty() {
        bail!("benchmark prompt cannot be empty");
    }
    if max_tokens == 0 {
        bail!("--max-tokens must be greater than zero");
    }
    let url = format!("{}/v1/chat/completions", endpoint.trim_end_matches('/'));
    let request = json!({
        "model": model_id,
        "messages": [ChatMessage { role: "user".into(), content: prompt.into() }],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": false
    });
    let started = Instant::now();
    let response = Client::new().post(url).json(&request).send().await?;
    let status = response.status();
    let body: Value = response
        .json()
        .await
        .context("engine returned a response that is not JSON")?;
    if !status.is_success() {
        bail!("engine respondeu HTTP {status}: {body}");
    }
    let usage = body
        .get("usage")
        .context("engine did not return usage; enable usage metrics in the backend")?;
    let completion_tokens = usage
        .get("completion_tokens")
        .and_then(Value::as_u64)
        .and_then(|value| u32::try_from(value).ok())
        .context("usage.completion_tokens is missing or invalid")?;
    if completion_tokens == 0 {
        bail!("engine returned zero completion tokens");
    }
    let elapsed_ms = started.elapsed().as_secs_f32() * 1_000.0;
    let (draft_tokens_proposed, draft_tokens_accepted, acceptance_rate) = draft_stats(&body);
    let tokens_per_second = generation_tokens_per_second(&body, completion_tokens, elapsed_ms);
    Ok(EngineBenchmarkRecord {
        model_id: model_id.into(),
        engine: engine.into(),
        prompt_tokens: usage
            .get("prompt_tokens")
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok()),
        completion_tokens,
        elapsed_ms,
        tokens_per_second,
        draft_tokens_proposed,
        draft_tokens_accepted,
        acceptance_rate,
        measured_at: Utc::now(),
    })
}

fn generation_tokens_per_second(body: &Value, completion_tokens: u32, elapsed_ms: f32) -> f32 {
    if let Some(value) = body
        .get("timings")
        .and_then(|timings| timings.get("predicted_per_second"))
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite() && *value > 0.0)
    {
        return value as f32;
    }
    completion_tokens as f32 / (elapsed_ms / 1_000.0).max(0.001)
}

/// Extracts speculative decoding statistics from `timings` returned by
/// llama-server when it runs with `--draft-model`. The acceptance rate
/// measurement replaces the planner's conservative α.
fn draft_stats(body: &Value) -> (Option<u64>, Option<u64>, Option<f32>) {
    let timings = body.get("timings");
    let proposed = timings
        .and_then(|timings| timings.get("draft_n"))
        .and_then(Value::as_u64);
    let accepted = timings
        .and_then(|timings| timings.get("draft_n_accepted"))
        .and_then(Value::as_u64);
    let acceptance_rate = match (proposed, accepted) {
        (Some(proposed), Some(accepted)) if proposed > 0 => {
            Some((accepted as f32 / proposed as f32).clamp(0.0, 1.0))
        }
        _ => None,
    };
    (proposed, accepted, acceptance_rate)
}

#[cfg(test)]
mod tests {
    use super::{draft_stats, generation_tokens_per_second};
    use serde_json::json;

    #[test]
    fn reads_acceptance_from_llama_server_timings() {
        let body = json!({"timings": {"draft_n": 40, "draft_n_accepted": 30}});
        let (proposed, accepted, rate) = draft_stats(&body);
        assert_eq!(proposed, Some(40));
        assert_eq!(accepted, Some(30));
        assert!((rate.unwrap() - 0.75).abs() < 1e-6);
    }

    #[test]
    fn missing_timings_keep_acceptance_unknown() {
        let (proposed, accepted, rate) = draft_stats(&json!({}));
        assert_eq!(proposed, None);
        assert_eq!(accepted, None);
        assert_eq!(rate, None);
    }

    #[test]
    fn prefers_generation_timing_over_total_request_time() {
        let body = json!({"timings": {"predicted_per_second": 12.5}});
        assert_eq!(generation_tokens_per_second(&body, 128, 30_000.0), 12.5);
    }

    #[test]
    fn falls_back_to_total_time_without_generation_timing() {
        let body = json!({});
        assert!((generation_tokens_per_second(&body, 128, 2_000.0) - 64.0).abs() < 1e-6);
    }
}
