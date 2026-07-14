use crate::cli::InstallEngineArgs;
use anyhow::{Context, Result, bail};
use bymesh_edge::{config::DataPaths, registry, ssh};
use std::{env, path::PathBuf, process::Command};

const LLAMA_CPP_TAG: &str = "b9992";

pub fn install(paths: &DataPaths, args: InstallEngineArgs) -> Result<()> {
    let llama_server = ensure_local_engine(paths, "llama-server", args.node.is_some())?;
    println!("llama-server: {}", llama_server.display());
    if let Some(node_id) = args.node {
        let node = registry::get(&paths.nodes, &node_id)?;
        install_remote_rpc(&node, args.rpc_port)?;
        println!("rpc-server provisioned on {node_id}:{}", args.rpc_port);
    }
    Ok(())
}

pub(crate) fn resolve_local_engine(paths: &DataPaths, rpc_required: bool) -> Result<PathBuf> {
    ensure_local_engine(paths, "llama-server", rpc_required)
}

fn install_remote_rpc(node: &bymesh_protocol::NodeRecord, port: u16) -> Result<()> {
    if !(1024..=65535).contains(&port) {
        bail!("invalid RPC port: {port}");
    }
    let threads = node
        .hardware
        .as_ref()
        .map(|hardware| hardware.vcpus)
        .filter(|threads| *threads > 0)
        .unwrap_or(2);
    let command = format!(
        r#"set -eu
if ! command -v cmake >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1; then
    sudo apt-get update -y
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y cmake build-essential pkg-config
fi
if [ ! -d /tmp/bymesh-llama.cpp/.git ]; then
    rm -rf /tmp/bymesh-llama.cpp
    git clone --depth 1 --branch {LLAMA_CPP_TAG} https://github.com/ggml-org/llama.cpp.git /tmp/bymesh-llama.cpp
fi
cmake -S /tmp/bymesh-llama.cpp -B /tmp/bymesh-llama.cpp/build -DGGML_RPC=ON -DLLAMA_BUILD_SERVER=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/bymesh-llama.cpp/build --config Release --target ggml-rpc-server -j$(nproc)
rpc_binary=$(find /tmp/bymesh-llama.cpp/build/bin -type f \( -name rpc-server -o -name ggml-rpc-server \) -perm -111 | head -n 1)
test -n "$rpc_binary"
sudo install -d -m 0755 /opt/bymesh/bin /opt/bymesh/lib
sudo install -m 0755 "$rpc_binary" /opt/bymesh/bin/ggml-rpc-server
sudo cp -a /tmp/bymesh-llama.cpp/build/bin/libggml*.so* /opt/bymesh/lib/
sudo sh -c 'cat > /etc/systemd/system/bymesh-rpc.service <<"UNIT"
[Unit]
Description=ByMesh llama.cpp RPC
After=network-online.target
Wants=network-online.target

[Service]
User=bymesh
Group=bymesh
Environment=LD_LIBRARY_PATH=/opt/bymesh/lib:/opt/bymesh/lib64
ExecStart=/opt/bymesh/bin/ggml-rpc-server -t {threads} -p {port} -c
Restart=always
RestartSec=3
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths=/var/lib/bymesh

[Install]
WantedBy=multi-user.target
UNIT
'
sudo systemctl daemon-reload
sudo systemctl enable bymesh-rpc
sudo systemctl restart bymesh-rpc
sudo systemctl is-active --quiet bymesh-rpc"#
    );
    ssh::run(node, &command).context("failed to build/provision rpc-server on the VPS")?;
    Ok(())
}

fn ensure_local_engine(paths: &DataPaths, name: &str, rpc_required: bool) -> Result<PathBuf> {
    if let Some(path) = find_executable(name)
        && (!rpc_required || executable_supports_rpc(&path))
    {
        return Ok(path);
    }
    if rpc_required {
        let cached = paths.root.join("engines/llama.cpp/build/bin").join(name);
        if cached.is_file() && executable_supports_rpc(&cached) {
            return Ok(cached);
        }
    }
    if cfg!(target_os = "macos") && find_executable("brew").is_some() {
        let status = Command::new("brew")
            .args(["install", "llama.cpp"])
            .status()
            .with_context(|| format!("could not run brew to install {name}"))?;
        if status.success()
            && let Some(path) = find_executable(name)
            && (!rpc_required || executable_supports_rpc(&path))
        {
            return Ok(path);
        }
    }
    if rpc_required && name == "llama-server" {
        return build_local_llama_cpp(paths);
    }
    bail!("{name} not found; install llama.cpp or provide a compatible system package")
}

fn executable_supports_rpc(path: &PathBuf) -> bool {
    Command::new(path)
        .arg("--help")
        .output()
        .map(|output| {
            let help = String::from_utf8_lossy(&output.stdout);
            let help_err = String::from_utf8_lossy(&output.stderr);
            output.status.success() && format!("{help}{help_err}").contains("--rpc")
        })
        .unwrap_or(false)
}

fn build_local_llama_cpp(paths: &DataPaths) -> Result<PathBuf> {
    let source = paths.root.join("engines").join("llama.cpp");
    let build = source.join("build");
    let cmake = ensure_build_tool("cmake")?;
    if !source.join(".git").is_dir() {
        if source.exists() {
            std::fs::remove_dir_all(&source)
                .with_context(|| format!("could not clean {}", source.display()))?;
        }
        std::fs::create_dir_all(source.parent().context("invalid engine source directory")?)?;
        let status = Command::new("git")
            .args([
                "clone",
                "--depth",
                "1",
                "--branch",
                LLAMA_CPP_TAG,
                "https://github.com/ggml-org/llama.cpp.git",
            ])
            .arg(&source)
            .status()
            .context("could not clone llama.cpp")?;
        if !status.success() {
            bail!("llama.cpp clone exited with code {}", status);
        }
    }
    run_status(
        Command::new(&cmake).args([
            "-S",
            source.to_str().context("invalid source path")?,
            "-B",
            build.to_str().context("invalid build path")?,
            "-DGGML_RPC=ON",
            "-DLLAMA_BUILD_SERVER=ON",
            "-DCMAKE_BUILD_TYPE=Release",
        ]),
        "local llama.cpp configuration",
    )?;
    run_status(
        Command::new(&cmake).args([
            "--build",
            build.to_str().context("invalid build path")?,
            "--target",
            "llama-server",
            "-j",
            "4",
        ]),
        "local RPC-enabled llama-server build",
    )?;
    let binary = build.join("bin").join("llama-server");
    if !binary.is_file() || !executable_supports_rpc(&binary) {
        bail!(
            "llama-server was built without RPC support: {}",
            binary.display()
        );
    }
    Ok(binary)
}

fn ensure_build_tool(name: &str) -> Result<PathBuf> {
    if let Some(path) = find_executable(name) {
        return Ok(path);
    }
    if cfg!(target_os = "macos") && find_executable("brew").is_some() {
        let status = Command::new("brew")
            .args(["install", name])
            .status()
            .with_context(|| format!("could not install {name}"))?;
        if status.success()
            && let Some(path) = find_executable(name)
        {
            return Ok(path);
        }
    }
    bail!("build tool not found: {name}")
}

fn run_status(command: &mut Command, description: &str) -> Result<()> {
    let status = command
        .status()
        .with_context(|| format!("could not start {description}"))?;
    if !status.success() {
        bail!("{description} exited with code {status}");
    }
    Ok(())
}

fn find_executable(name: &str) -> Option<PathBuf> {
    let path = env::var_os("PATH")?;
    env::split_paths(&path)
        .map(|directory| directory.join(name))
        .find(|candidate| candidate.is_file())
}
