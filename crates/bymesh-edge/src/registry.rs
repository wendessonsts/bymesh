use anyhow::{Context, Result, bail};
use bymesh_protocol::{NodeAddress, NodeRecord, NodeRegistry, NodeStatus, Transport};
use chrono::Utc;
use std::path::Path;

pub fn load(path: &Path) -> Result<NodeRegistry> {
    if !path.exists() {
        return Ok(NodeRegistry::default());
    }
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("could not read {}", path.display()))?;
    Ok(serde_json::from_str(&raw)?)
}

pub fn save(path: &Path, registry: &NodeRegistry) -> Result<()> {
    let tmp = path.with_extension("json.tmp");
    let data = serde_json::to_vec_pretty(registry)?;
    std::fs::write(&tmp, data)?;
    std::fs::rename(tmp, path)?;
    Ok(())
}

#[derive(Debug, Default)]
pub struct TargetOptions {
    pub port: u16,
    pub ssh_key: Option<String>,
    pub endpoint: Option<String>,
    pub grpc_endpoint: Option<String>,
    pub grpc_tls_domain: Option<String>,
    pub grpc_ca: Option<String>,
    pub grpc_client_cert: Option<String>,
    pub grpc_client_key: Option<String>,
}

pub fn parse_target(target: &str, options: TargetOptions) -> Result<NodeAddress> {
    let (user, host) = target
        .split_once('@')
        .map(|(user, host)| (user.to_string(), host.to_string()))
        .unwrap_or_else(|| ("root".into(), target.to_string()));
    if user.is_empty() || host.is_empty() || host.contains('/') || host.contains(' ') {
        bail!("invalid SSH address: {target}; use [user@]host");
    }
    let transport = if options.endpoint.is_some() {
        Transport::Direct
    } else {
        Transport::SshTunnel
    };
    Ok(NodeAddress {
        user,
        host: host.clone(),
        port: options.port,
        ssh_key: options.ssh_key,
        endpoint: options
            .endpoint
            .unwrap_or_else(|| "http://127.0.0.1:7443".into()),
        grpc_endpoint: options.grpc_endpoint,
        grpc_tls_domain: options.grpc_tls_domain,
        grpc_ca: options.grpc_ca,
        grpc_client_cert: options.grpc_client_cert,
        grpc_client_key: options.grpc_client_key,
        transport,
    })
}

pub fn next_id(registry: &NodeRegistry) -> String {
    let mut n = 1;
    loop {
        let id = format!("node-{n:02}");
        if registry.nodes.iter().all(|node| node.id != id) {
            return id;
        }
        n += 1;
    }
}

pub fn add(path: &Path, address: NodeAddress) -> Result<NodeRecord> {
    let mut registry = load(path)?;
    if let Some(node) = registry
        .nodes
        .iter_mut()
        .find(|node| node.address.host == address.host && node.address.port == address.port)
    {
        // `node add` is intentionally idempotent: rerunning provisioning must
        // be able to refresh a worker after a new CLI build is produced.
        node.address = address;
        node.status = NodeStatus::Registered;
        node.fingerprint = None;
        node.hardware = None;
        node.last_seen_at = None;
        let refreshed = node.clone();
        save(path, &registry)?;
        return Ok(refreshed);
    }
    let node = NodeRecord {
        id: next_id(&registry),
        address,
        status: NodeStatus::Registered,
        fingerprint: None,
        hardware: None,
        peer_links: Vec::new(),
        created_at: Utc::now(),
        last_seen_at: None,
    };
    registry.nodes.push(node.clone());
    save(path, &registry)?;
    Ok(node)
}

pub fn update(path: &Path, updated: NodeRecord) -> Result<()> {
    let mut registry = load(path)?;
    let node = registry
        .nodes
        .iter_mut()
        .find(|node| node.id == updated.id)
        .context("node not found")?;
    *node = updated;
    save(path, &registry)
}

pub fn get(path: &Path, id: &str) -> Result<NodeRecord> {
    load(path)?
        .nodes
        .into_iter()
        .find(|node| node.id == id)
        .with_context(|| format!("node not found: {id}"))
}
