use crate::ssh;
use anyhow::{Result, bail};
use bymesh_protocol::{HardwareProfile, NodeRecord, NodeStatus};

pub fn bootstrap(
    node: &mut NodeRecord,
    worker_binary: Option<&str>,
    backend_url: Option<&str>,
    model_path: Option<&str>,
    rpc_endpoint: Option<&str>,
    rpc_binary: Option<&str>,
    rpc_port: u16,
) -> Result<()> {
    if !(1024..=65535).contains(&rpc_port) {
        bail!("invalid RPC port: {rpc_port}; use a port between 1024 and 65535");
    }
    node.status = NodeStatus::Bootstrapping;
    let probe = ssh::run(
        node,
        "sudo -n true && uname -s && uname -m && (nproc 2>/dev/null || getconf _NPROCESSORS_ONLN) && awk '/MemTotal/ {print $2}' /proc/meminfo",
    )?;
    let mut lines = probe.lines();
    let os = lines.next().unwrap_or_default();
    let architecture = lines.next().unwrap_or_default().to_string();
    if os != "Linux" || architecture != "x86_64" {
        bail!(
            "incompatible VPS: system={os:?}, architecture={architecture:?}; expected Linux x86_64"
        );
    }
    let vcpus = lines.next().unwrap_or("0").trim().parse().unwrap_or(0);
    let ram_kib = lines
        .next()
        .unwrap_or("0")
        .trim()
        .parse::<u64>()
        .unwrap_or(0);
    ssh::run(
        node,
        "sudo install -d -m 0755 /opt/bymesh/bin /etc/bymesh /var/lib/bymesh/models /var/lib/bymesh/shards /var/lib/bymesh/sessions /var/log/bymesh && (id bymesh >/dev/null 2>&1 || sudo useradd --system --home /var/lib/bymesh --shell /usr/sbin/nologin bymesh) && sudo chown -R bymesh:bymesh /var/lib/bymesh /var/log/bymesh",
    )?;
    if let Some(binary) = worker_binary {
        ssh::copy(node, binary, "/tmp/bymesh-worker")?;
        ssh::run(
            node,
            "sudo install -m 0755 /tmp/bymesh-worker /opt/bymesh/bin/bymesh-worker && rm -f /tmp/bymesh-worker",
        )?;
        if let Some(rpc_binary) = rpc_binary {
            ssh::copy(node, rpc_binary, "/tmp/ggml-rpc-server")?;
            ssh::run(
                node,
                "sudo install -m 0755 /tmp/ggml-rpc-server /opt/bymesh/bin/ggml-rpc-server && rm -f /tmp/ggml-rpc-server",
            )?;
            let rpc_unit = format!(
                "[Unit]\nDescription=ByMesh ggml RPC\nAfter=network-online.target\nWants=network-online.target\n\n[Service]\nUser=bymesh\nGroup=bymesh\nExecStart=/opt/bymesh/bin/ggml-rpc-server -p {rpc_port} -c\nRestart=always\nRestartSec=3\nNoNewPrivileges=true\nPrivateTmp=true\nProtectSystem=strict\nProtectHome=true\nReadWritePaths=/var/lib/bymesh\n\n[Install]\nWantedBy=multi-user.target\n"
            );
            let encoded = base64_encode(rpc_unit.as_bytes());
            ssh::run(
                node,
                &format!(
                    "echo {encoded} | base64 -d | sudo tee /etc/systemd/system/bymesh-rpc.service >/dev/null && sudo systemctl daemon-reload && sudo systemctl enable --now bymesh-rpc"
                ),
            )?;
            ssh::run(node, "sudo systemctl is-active --quiet bymesh-rpc")?;
        }
        if let Some(url) = backend_url {
            validate_env_value(url)?;
        }
        if let Some(path) = model_path {
            validate_env_value(path)?;
        }
        if let Some(endpoint) = rpc_endpoint {
            validate_env_value(endpoint)?;
        }
        let effective_rpc_endpoint = rpc_endpoint
            .map(str::to_owned)
            .or_else(|| rpc_binary.map(|_| format!("127.0.0.1:{rpc_port}")));
        let url_line = backend_url
            .map(|url| format!("BYMESH_BACKEND_URL={url}\n"))
            .unwrap_or_default();
        let model_line = model_path
            .map(|path| format!("BYMESH_MODEL_PATH={path}\n"))
            .unwrap_or_default();
        let rpc_line = effective_rpc_endpoint
            .map(|endpoint| format!("BYMESH_RPC_ENDPOINT={endpoint}\n"))
            .unwrap_or_default();
        let env = base64_encode(format!("{url_line}{model_line}{rpc_line}").as_bytes());
        ssh::run(
            node,
            &format!(
                "sudo sh -c 'touch /etc/bymesh/worker.env; tmp=$(mktemp); grep -E \"^(BYMESH_SHARD_DIR|BYMESH_FIRST_LAYER|BYMESH_LAST_LAYER|BYMESH_NATIVE_FINAL)=\" /etc/bymesh/worker.env > \"$tmp\" || true; echo {env} | base64 -d >> \"$tmp\"; install -m 0644 \"$tmp\" /etc/bymesh/worker.env; rm -f \"$tmp\"'"
            ),
        )?;
        let unit = "[Unit]\nDescription=ByMesh Worker\nAfter=network-online.target\nWants=network-online.target\n\n[Service]\nUser=bymesh\nGroup=bymesh\nEnvironmentFile=-/etc/bymesh/worker.env\nExecStart=/opt/bymesh/bin/bymesh-worker serve --bind 127.0.0.1:7443 --grpc-bind 127.0.0.1:7444\nRestart=always\nRestartSec=3\nLimitNOFILE=1048576\nNoNewPrivileges=true\nPrivateTmp=true\nProtectSystem=strict\nProtectHome=true\nReadWritePaths=/var/lib/bymesh /var/log/bymesh\n\n[Install]\nWantedBy=multi-user.target\n";
        let encoded = base64_encode(unit.as_bytes());
        ssh::run(
            node,
            &format!(
                "echo {encoded} | base64 -d | sudo tee /etc/systemd/system/bymesh-worker.service >/dev/null && sudo systemctl daemon-reload && sudo systemctl enable --now bymesh-worker"
            ),
        )?;
        ssh::run(node, "sudo systemctl is-active --quiet bymesh-worker")?;
    }
    node.hardware = Some(HardwareProfile {
        cpu_model: "remote Linux x86_64".into(),
        vcpus,
        ram_bytes: ram_kib * 1024,
        available_ram_bytes: ram_kib * 1024,
        architecture,
        ..Default::default()
    });
    node.status = if worker_binary.is_some() {
        NodeStatus::Ready
    } else {
        NodeStatus::Registered
    };
    Ok(())
}

fn validate_env_value(value: &str) -> Result<()> {
    if value
        .chars()
        .any(|c| c == '\n' || c == '\r' || c == '"' || c.is_whitespace())
    {
        bail!("environment value contains invalid characters");
    }
    Ok(())
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in input.chunks(3) {
        let n = ((chunk[0] as u32) << 16)
            | ((chunk.get(1).copied().unwrap_or(0) as u32) << 8)
            | chunk.get(2).copied().unwrap_or(0) as u32;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}
