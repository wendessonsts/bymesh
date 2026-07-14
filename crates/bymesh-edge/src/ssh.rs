use anyhow::{Context, Result, bail};
use bymesh_protocol::NodeRecord;
use std::{
    process::{Child, Command, Stdio},
    time::Instant,
};

pub fn run(node: &NodeRecord, command: &str) -> Result<String> {
    let output = base_command(node)
        .arg(command)
        .output()
        .context("could not run ssh; install OpenSSH")?;
    if !output.status.success() {
        bail!(
            "SSH failed for {}: {}",
            node.id,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

pub fn copy(node: &NodeRecord, source: &str, destination: &str) -> Result<()> {
    copy_with_options(node, source, destination, false)
}

pub fn copy_dir(node: &NodeRecord, source: &str, destination: &str) -> Result<()> {
    copy_with_options(node, source, destination, true)
}

fn copy_with_options(
    node: &NodeRecord,
    source: &str,
    destination: &str,
    recursive: bool,
) -> Result<()> {
    let mut command = Command::new("scp");
    if recursive {
        command.arg("-r");
    }
    command
        .arg("-P")
        .arg(node.address.port.to_string())
        .arg("-o")
        .arg("BatchMode=yes")
        .arg("-o")
        .arg("StrictHostKeyChecking=accept-new");
    if let Some(key) = &node.address.ssh_key {
        command.arg("-i").arg(key);
    }
    let output = command
        .arg(source)
        .arg(format!(
            "{}@{}:{destination}",
            node.address.user, node.address.host
        ))
        .output()
        .context("could not run scp")?;
    if !output.status.success() {
        bail!(
            "copy to {} failed: {}",
            node.id,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(())
}

pub fn measure_download(node: &NodeRecord, bytes: u64) -> Result<f32> {
    let megabytes = (bytes / 1_048_576).max(1);
    let started = Instant::now();
    let status = base_command(node)
        .arg(format!(
            "dd if=/dev/zero bs=1M count={megabytes} status=none"
        ))
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .context("could not measure SSH throughput")?;
    if !status.success() {
        bail!("SSH throughput measurement failed for {}", node.id);
    }
    let seconds = started.elapsed().as_secs_f32();
    Ok((megabytes as f32 * 8.0) / seconds.max(0.001))
}

pub fn spawn(node: &NodeRecord, command: &str) -> Result<Child> {
    base_command(node)
        .arg(command)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .context("could not start ssh")
}

fn base_command(node: &NodeRecord) -> Command {
    let mut command = Command::new("ssh");
    command
        .arg("-o")
        .arg("BatchMode=yes")
        .arg("-o")
        .arg("StrictHostKeyChecking=accept-new")
        .arg("-o")
        .arg("ConnectTimeout=10")
        .arg("-p")
        .arg(node.address.port.to_string());
    if let Some(key) = &node.address.ssh_key {
        command.arg("-i").arg(key);
    }
    command.arg(format!("{}@{}", node.address.user, node.address.host));
    command
}
