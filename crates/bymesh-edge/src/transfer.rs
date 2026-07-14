use crate::{model::sha256_file, ssh};
use anyhow::{Context, Result, bail};
use bymesh_protocol::NodeRecord;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
};

const CHUNK_SIZE: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct TransferReport {
    pub remote_path: String,
    pub resumed_from: u64,
    pub bytes_sent: u64,
    pub checksum: String,
}

pub fn distribute(
    node: &NodeRecord,
    local_path: &Path,
    remote_name: &str,
) -> Result<TransferReport> {
    validate_name(remote_name)?;
    let local_size = std::fs::metadata(local_path)?.len();
    let checksum = sha256_file(local_path)?;
    let remote_path = format!("/var/lib/bymesh/models/{remote_name}.gguf");
    let partial_path = format!("{remote_path}.part");
    ssh::run(
        node,
        "sudo install -d -o bymesh -g bymesh /var/lib/bymesh/models",
    )?;
    let mut resumed_from = remote_size(node, &partial_path)?;
    if resumed_from > local_size {
        ssh::run(node, &format!("sudo truncate -s 0 {partial_path}"))?;
        resumed_from = 0;
    }
    if resumed_from < local_size {
        append(node, &partial_path, local_path, resumed_from)?;
    }
    let mut remote_checksum = ssh::run(
        node,
        &format!("sha256sum {partial_path} | awk '{{print $1}}'"),
    )?;
    if remote_checksum.trim() != checksum.trim_start_matches("sha256:") && resumed_from > 0 {
        ssh::run(node, &format!("sudo truncate -s 0 {partial_path}"))?;
        append(node, &partial_path, local_path, 0)?;
        remote_checksum = ssh::run(
            node,
            &format!("sha256sum {partial_path} | awk '{{print $1}}'"),
        )?;
    }
    if remote_checksum.trim() != checksum.trim_start_matches("sha256:") {
        bail!("remote checksum differs for {remote_name}");
    }
    ssh::run(
        node,
        &format!("sudo mv {partial_path} {remote_path} && sudo chown bymesh:bymesh {remote_path}"),
    )?;
    let _ = ssh::run(node, "sudo systemctl try-restart bymesh-worker || true");
    Ok(TransferReport {
        remote_path,
        resumed_from,
        bytes_sent: local_size.saturating_sub(resumed_from),
        checksum,
    })
}

pub fn distribute_shards(
    node: &NodeRecord,
    local_dir: &Path,
    remote_name: &str,
    layer_range: Option<(u32, u32)>,
    native_final: bool,
) -> Result<String> {
    validate_name(remote_name)?;
    let store = bymesh_protocol::ShardStore::load(local_dir)
        .with_context(|| format!("invalid local shards: {}", local_dir.display()))?;
    let remote_path = format!("/var/lib/bymesh/shards/{remote_name}");
    let temporary_path = format!("/tmp/bymesh-shards-{remote_name}");
    ssh::run(
        node,
        &format!(
            "rm -rf {temporary_path} && mkdir -p {temporary_path} && sudo install -d -o bymesh -g bymesh /var/lib/bymesh/shards"
        ),
    )?;
    if let Some((first, last)) = layer_range {
        let selected = store
            .manifest
            .shards
            .iter()
            .filter(|shard| {
                shard.tensors.iter().any(|tensor| {
                    tensor
                        .layer
                        .map(|layer| (first..=last).contains(&layer))
                        .unwrap_or_else(|| {
                            (native_final
                                && (tensor.name == "output_norm.weight"
                                    || tensor.name == "output.weight"
                                    || tensor.name == "token_embd.weight"))
                                || (first == 0 && tensor.name == "token_embd.weight")
                        })
                })
            })
            .collect::<Vec<_>>();
        if selected.is_empty() {
            bail!("no shard matches range {first}–{last}");
        }
        ssh::copy(
            node,
            &local_dir.join("manifest.json").display().to_string(),
            &format!("{temporary_path}/manifest.json"),
        )?;
        for shard in selected {
            ssh::copy(
                node,
                &local_dir.join(&shard.file).display().to_string(),
                &format!("{temporary_path}/{}", shard.file),
            )?;
        }
    } else {
        ssh::copy_dir(
            node,
            &format!("{}/.", local_dir.display()),
            &format!("{temporary_path}/"),
        )?;
    }
    ssh::run(
        node,
        &format!(
            "sudo rm -rf {remote_path} && sudo mv {temporary_path} {remote_path} && sudo chown -R bymesh:bymesh {remote_path}"
        ),
    )?;
    configure_shard_dir(node, &remote_path, layer_range, native_final)?;
    Ok(remote_path)
}

fn configure_shard_dir(
    node: &NodeRecord,
    remote_path: &str,
    layer_range: Option<(u32, u32)>,
    native_final: bool,
) -> Result<()> {
    let range_lines = layer_range
        .map(|(first, last)| {
            format!(
                "echo BYMESH_FIRST_LAYER={first} >> \"$tmp\"; echo BYMESH_LAST_LAYER={last} >> \"$tmp\"; echo BYMESH_NATIVE_FINAL={native_final} >> \"$tmp\";"
            )
        })
        .unwrap_or_default();
    let command = format!(
        "sudo sh -c 'touch /etc/bymesh/worker.env; tmp=$(mktemp); grep -v -E \"^(BYMESH_SHARD_DIR|BYMESH_FIRST_LAYER|BYMESH_LAST_LAYER|BYMESH_NATIVE_FINAL)=\" /etc/bymesh/worker.env > \"$tmp\" || true; echo BYMESH_SHARD_DIR={remote_path} >> \"$tmp\"; {range_lines} install -m 0644 \"$tmp\" /etc/bymesh/worker.env; rm -f \"$tmp\"; systemctl try-restart bymesh-worker || true'"
    );
    ssh::run(node, &command)?;
    Ok(())
}

fn append(node: &NodeRecord, remote_path: &str, local_path: &Path, offset: u64) -> Result<()> {
    let command = format!("sudo sh -c 'cat >> {remote_path}'");
    let mut child = ssh::spawn(node, &command)?;
    let mut stdin = child.stdin.take().context("SSH stdin unavailable")?;
    let mut file = File::open(local_path)?;
    file.seek(SeekFrom::Start(offset))?;
    let mut buffer = vec![0; CHUNK_SIZE];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        stdin.write_all(&buffer[..read])?;
    }
    drop(stdin);
    let status = child.wait()?;
    if !status.success() {
        bail!("SSH transfer interrupted");
    }
    Ok(())
}

fn remote_size(node: &NodeRecord, path: &str) -> Result<u64> {
    let output = ssh::run(
        node,
        &format!("if test -f {path}; then stat -c%s {path}; else echo 0; fi"),
    )?;
    output
        .trim()
        .parse()
        .with_context(|| format!("invalid remote size: {output:?}"))
}

fn validate_name(name: &str) -> Result<()> {
    if name.is_empty()
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
    {
        bail!("invalid remote name: {name}");
    }
    Ok(())
}
