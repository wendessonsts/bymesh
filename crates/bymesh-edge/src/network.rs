use std::process::Command;

#[derive(Debug, Clone, Copy, Default)]
pub struct NetworkStats {
    pub rtt_p50_ms: Option<f32>,
    pub rtt_p95_ms: Option<f32>,
    pub jitter_ms: Option<f32>,
}

pub fn measure_rtt(host: &str, samples: u8) -> NetworkStats {
    let output = Command::new("ping")
        .args(["-c", &samples.max(3).to_string(), host])
        .output();
    let Ok(output) = output else {
        return NetworkStats::default();
    };
    let text = String::from_utf8_lossy(&output.stdout);
    let mut values: Vec<f32> = text
        .lines()
        .filter_map(|line| line.split_whitespace().find_map(parse_ping_token))
        .collect();
    if values.is_empty() {
        return NetworkStats::default();
    }
    values.sort_by(f32::total_cmp);
    let p50 = percentile(&values, 0.50);
    let p95 = percentile(&values, 0.95);
    let jitter = values
        .windows(2)
        .map(|pair| (pair[1] - pair[0]).abs())
        .sum::<f32>()
        / values.len().saturating_sub(1).max(1) as f32;
    NetworkStats {
        rtt_p50_ms: Some(p50),
        rtt_p95_ms: Some(p95),
        jitter_ms: Some(jitter),
    }
}

fn parse_ping_token(token: &str) -> Option<f32> {
    token
        .strip_prefix("time=")
        .and_then(|value| value.trim_end_matches("ms").parse().ok())
}

fn percentile(values: &[f32], quantile: f32) -> f32 {
    let index = ((values.len() - 1) as f32 * quantile).round() as usize;
    values[index.min(values.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::parse_ping_token;

    #[test]
    fn parses_macos_and_linux_ping_tokens() {
        assert_eq!(parse_ping_token("time=12.3ms"), Some(12.3));
        assert_eq!(parse_ping_token("icmp_seq=1"), None);
    }
}
