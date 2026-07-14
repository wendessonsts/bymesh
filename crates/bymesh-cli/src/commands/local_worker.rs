use anyhow::{Context, Result, bail};
use std::{
    net::{SocketAddr, TcpListener},
    path::Path,
    process::{Child, Command, Stdio},
    time::Duration,
};

pub struct LocalWorker {
    child: Child,
}

pub struct LocalWorkerOptions<'a> {
    pub model_id: &'a str,
    pub model_path: &'a Path,
    pub draft_model_path: Option<&'a Path>,
    pub draft_tokens: u32,
    pub rpc_endpoint: Option<&'a str>,
    pub tensor_split: Option<&'a str>,
    pub context_length: u32,
    pub engine_bin: Option<&'a Path>,
    pub worker_binary: Option<&'a Path>,
}

// Large GGUFs can require several minutes to populate the remote RPC cache
// over a WAN connection on their first start.
const STARTUP_CHECKS: usize = 18_000;
const STARTUP_INTERVAL: Duration = Duration::from_millis(100);

impl Drop for LocalWorker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

pub async fn start(options: LocalWorkerOptions<'_>) -> Result<(String, LocalWorker)> {
    let LocalWorkerOptions {
        model_id,
        model_path,
        draft_model_path,
        draft_tokens,
        rpc_endpoint,
        tensor_split,
        context_length,
        engine_bin,
        worker_binary,
    } = options;
    if !model_path.is_file() {
        bail!("local model not found: {}", model_path.display());
    }
    let binary = worker_binary
        .map(Path::to_path_buf)
        .or_else(default_binary)
        .unwrap_or_else(|| "bymesh-worker".into());
    let engine_bin_value = engine_bin
        .map(|path| path.to_str().context("invalid engine path"))
        .transpose()?;
    let mut arguments = vec![
        "--model-path",
        model_path.to_str().context("invalid local path")?,
    ];
    let context_length = context_length.to_string();
    let draft_tokens = draft_tokens.clamp(2, 32).to_string();
    arguments.extend(["--context-length", &context_length]);
    if let Some(engine_bin) = engine_bin_value {
        arguments.extend(["--engine-bin", engine_bin]);
    }
    if let Some(draft_model_path) = draft_model_path {
        arguments.extend([
            "--draft-model-path",
            draft_model_path.to_str().context("invalid draft path")?,
            "--draft-tokens",
            &draft_tokens,
        ]);
    }
    if let Some(endpoint) = rpc_endpoint {
        arguments.extend(["--rpc-endpoint", endpoint]);
    }
    if let Some(tensor_split) = tensor_split {
        arguments.extend(["--tensor-split", tensor_split]);
    }
    let (endpoint, _, worker) = start_process(model_id, &binary, arguments, false).await?;
    Ok((endpoint, worker))
}

pub async fn start_native(
    model_id: &str,
    shard_dir: &Path,
    shard_range: Option<(u32, u32)>,
    native_final: bool,
    worker_binary: Option<&Path>,
) -> Result<(String, String, LocalWorker)> {
    if !shard_dir.join("manifest.json").is_file() {
        bail!(".bysh manifest not found: {}", shard_dir.display());
    }
    let binary = worker_binary
        .map(Path::to_path_buf)
        .or_else(default_binary)
        .unwrap_or_else(|| "bymesh-worker".into());
    let mut arguments = vec![
        "--shard-dir",
        shard_dir.to_str().context("invalid shard directory")?,
    ];
    let range_values;
    if let Some((first, last)) = shard_range {
        range_values = [first.to_string(), last.to_string()];
        arguments.extend([
            "--first-layer",
            &range_values[0],
            "--last-layer",
            &range_values[1],
        ]);
    }
    if native_final {
        arguments.push("--native-final");
    }
    start_process(model_id, &binary, arguments, true).await
}

async fn start_process(
    model_id: &str,
    binary: &Path,
    arguments: Vec<&str>,
    native: bool,
) -> Result<(String, String, LocalWorker)> {
    let http_port = reserve_port()?;
    let grpc_port = reserve_port()?;
    let mut command = Command::new(binary);
    command
        .arg("serve")
        .arg("--bind")
        .arg(format!("127.0.0.1:{http_port}"))
        .arg("--grpc-bind")
        .arg(format!("127.0.0.1:{grpc_port}"))
        .arg("--worker-id")
        .arg("edge-local")
        .arg("--model-id")
        .arg(model_id);
    for argument in arguments {
        command.arg(argument);
    }
    command.stdout(Stdio::null()).stderr(Stdio::null());
    let child = command
        .spawn()
        .map_err(|error| anyhow::anyhow!("could not start {}: {error}", binary.display()))?;
    let mut worker = LocalWorker { child };
    let endpoint = format!("http://127.0.0.1:{http_port}");
    let grpc_endpoint = format!("http://127.0.0.1:{grpc_port}");
    let client = reqwest::Client::new();
    for _ in 0..STARTUP_CHECKS {
        if client
            .get(format!("{endpoint}/health"))
            .send()
            .await
            .map(|response| response.status().is_success())
            .unwrap_or(false)
        {
            return Ok((endpoint, grpc_endpoint, worker));
        }
        if worker.child.try_wait()?.is_some() {
            bail!("local bymesh-worker exited before becoming ready");
        }
        tokio::time::sleep(STARTUP_INTERVAL).await;
    }
    drop(worker);
    bail!("local bymesh-worker did not pass the health check ({native})")
}

fn default_binary() -> Option<std::path::PathBuf> {
    std::env::current_exe()
        .ok()?
        .parent()
        .map(|directory| directory.join("bymesh-worker"))
        .filter(|path| path.is_file())
}

fn reserve_port() -> Result<u16> {
    let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
        .context("could not reserve a local port")?;
    Ok(listener.local_addr()?.port())
}
