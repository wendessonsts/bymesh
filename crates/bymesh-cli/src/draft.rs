use anyhow::{Context, Result, bail};
use reqwest::Client;
use serde::Deserialize;

#[derive(Clone)]
pub(crate) struct OllamaDraft {
    client: Client,
    endpoint: String,
    pub(crate) model: String,
}

impl OllamaDraft {
    pub(crate) fn new(endpoint: &str, model: &str) -> Result<Self> {
        if model.trim().is_empty() {
            bail!("draft model cannot be empty");
        }
        let endpoint = endpoint.trim_end_matches('/').to_owned();
        reqwest::Url::parse(&endpoint).context("invalid Ollama draft endpoint")?;
        Ok(Self {
            client: Client::new(),
            endpoint,
            model: model.to_owned(),
        })
    }

    pub(crate) async fn propose(&self, prompt: &str, tokens: usize) -> Result<String> {
        let response = self
            .client
            .post(format!("{}/api/generate", self.endpoint))
            .json(&serde_json::json!({
                "model": self.model,
                "prompt": prompt,
                "stream": false,
                "options": {
                    "temperature": 0.0,
                    "num_predict": tokens.max(1)
                }
            }))
            .send()
            .await
            .context("Ollama draft unavailable")?;
        let status = response.status();
        let body: OllamaResponse = response
            .json()
            .await
            .context("invalid Ollama draft response")?;
        if !status.is_success() {
            bail!("Ollama draft respondeu HTTP {status}");
        }
        Ok(if body.response.is_empty() {
            body.thinking.unwrap_or_default()
        } else {
            body.response
        })
    }
}

#[derive(Debug, Deserialize)]
struct OllamaResponse {
    #[serde(default)]
    response: String,
    #[serde(default)]
    thinking: Option<String>,
}
