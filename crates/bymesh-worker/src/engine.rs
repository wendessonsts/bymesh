use std::{
    net::TcpListener,
    path::Path,
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex},
    time::Duration,
};

pub(crate) struct EngineProcess {
    child: Mutex<Child>,
}

// Large GGUFs can require several minutes to populate the remote RPC cache
// over a WAN connection on their first start.
const STARTUP_CHECKS: usize = 18_000;
const STARTUP_INTERVAL: Duration = Duration::from_millis(100);

impl Drop for EngineProcess {
    fn drop(&mut self) {
        if let Ok(mut child) = self.child.lock() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

pub(crate) async fn spawn(
    engine_bin: &str,
    model_path: &Path,
    draft_model_path: Option<&Path>,
    draft_tokens: u32,
    rpc_endpoint: Option<&str>,
    tensor_split: Option<&str>,
    context_length: u32,
) -> anyhow::Result<(String, Option<Arc<EngineProcess>>)> {
    if !model_path.is_file() {
        anyhow::bail!("model not found: {}", model_path.display());
    }
    let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
    let mut command = Command::new(engine_bin);
    command
        .arg("--model")
        .arg(model_path)
        .arg("--host")
        .arg("127.0.0.1")
        .arg("--port")
        .arg(port.to_string());
    let draft_tokens = draft_tokens.clamp(2, 32);
    if let Some(draft_model_path) = draft_model_path {
        if !draft_model_path.is_file() {
            anyhow::bail!("draft model not found: {}", draft_model_path.display());
        }
        command
            .arg("--model-draft")
            .arg(draft_model_path)
            .arg("--spec-type")
            .arg("draft-simple")
            .arg("--spec-draft-n-max")
            .arg(draft_tokens.to_string())
            .arg("--parallel")
            .arg(draft_tokens.saturating_add(1).to_string());
    }
    if let Some(endpoint) = rpc_endpoint {
        validate_rpc_endpoint(endpoint)?;
        command.arg("--rpc").arg(endpoint);
    }
    if let Some(tensor_split) = tensor_split {
        validate_tensor_split(tensor_split)?;
        command.arg("--tensor-split").arg(tensor_split);
    }
    command.arg("--ctx-size").arg(context_length.to_string());
    if rpc_endpoint.is_some() && tensor_split.is_some() {
        if let Some(devices) = discover_devices(engine_bin, rpc_endpoint) {
            command.arg("--device").arg(devices);
        }
        command.args([
            "--n-gpu-layers",
            "all",
            "--fit",
            "on",
            "--fit-target",
            "512",
        ]);
    }
    let child = command
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|error| anyhow::anyhow!("could not start {engine_bin}: {error}"))?;
    let process = Arc::new(EngineProcess {
        child: Mutex::new(child),
    });
    let endpoint = format!("http://127.0.0.1:{port}");
    let client = reqwest::Client::new();
    for _ in 0..STARTUP_CHECKS {
        if client
            .get(format!("{endpoint}/health"))
            .send()
            .await
            .map(|response| response.status().is_success())
            .unwrap_or(false)
        {
            return Ok((endpoint, Some(process)));
        }
        if process
            .child
            .lock()
            .ok()
            .and_then(|mut child| child.try_wait().ok())
            .flatten()
            .is_some()
        {
            anyhow::bail!("{engine_bin} exited before becoming ready");
        }
        tokio::time::sleep(STARTUP_INTERVAL).await;
    }
    anyhow::bail!("{engine_bin} did not pass the health check")
}

fn discover_devices(engine_bin: &str, rpc_endpoint: Option<&str>) -> Option<String> {
    let endpoint = rpc_endpoint?;
    let output = Command::new(engine_bin)
        .args(["--rpc", endpoint, "--list-devices"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let mut local = Vec::new();
    let mut remote = Vec::new();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        let Some((name, _)) = line.trim().split_once(':') else {
            continue;
        };
        let device = name.trim();
        if device.is_empty() || device == "Available devices" || device == "BLAS" {
            continue;
        }
        if device.starts_with("RPC") {
            remote.push(device.to_owned());
        } else if !device.eq_ignore_ascii_case("CPU") {
            local.push(device.to_owned());
        }
    }
    local.extend(remote);
    (!local.is_empty()).then(|| local.join(","))
}

fn validate_tensor_split(value: &str) -> anyhow::Result<()> {
    let values = value.split(',').collect::<Vec<_>>();
    if values.is_empty()
        || values.iter().any(|item| {
            item.trim().parse::<f32>().is_err() || item.trim().parse::<f32>().unwrap_or(0.0) < 0.0
        })
        || values
            .iter()
            .all(|item| item.trim().parse::<f32>().unwrap_or(0.0) == 0.0)
    {
        anyhow::bail!("invalid tensor split; use positive comma-separated proportions");
    }
    Ok(())
}

fn validate_rpc_endpoint(endpoint: &str) -> anyhow::Result<()> {
    if endpoint.trim().is_empty()
        || endpoint
            .split(',')
            .any(|item| item.trim().is_empty() || item.contains(char::is_whitespace))
    {
        anyhow::bail!("invalid RPC endpoint; use host:port[,host:port]");
    }
    Ok(())
}
