use anyhow::{Context, Result, bail};
use bymesh_protocol::NodeRecord;
use std::{
    net::TcpListener,
    process::{Child, Command, Stdio},
    time::Duration,
};

pub struct SshTunnel {
    child: Child,
    local_port: u16,
    local_grpc_port: u16,
}

pub struct SshRpcTunnel {
    child: Child,
    local_port: u16,
}

impl SshTunnel {
    pub async fn connect(node: &NodeRecord) -> Result<Self> {
        let local_port = reserve_port()?;
        let local_grpc_port = reserve_port()?;
        let mut command = Command::new("ssh");
        command
            .arg("-N")
            .arg("-o")
            .arg("BatchMode=yes")
            .arg("-o")
            .arg("StrictHostKeyChecking=accept-new")
            .arg("-o")
            .arg("ExitOnForwardFailure=yes")
            .arg("-o")
            .arg("ConnectTimeout=10")
            .arg("-p")
            .arg(node.address.port.to_string())
            .arg("-L")
            .arg(format!("{local_port}:127.0.0.1:7443"))
            .arg("-L")
            .arg(format!("{local_grpc_port}:127.0.0.1:7444"));
        if let Some(key) = &node.address.ssh_key {
            command.arg("-i").arg(key);
        }
        let child = command
            .arg(format!("{}@{}", node.address.user, node.address.host))
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .context("could not start the SSH tunnel; install OpenSSH")?;
        let tunnel = Self {
            child,
            local_port,
            local_grpc_port,
        };
        tunnel.wait_until_ready().await?;
        Ok(tunnel)
    }

    pub fn endpoint(&self) -> String {
        format!("http://127.0.0.1:{}", self.local_port)
    }

    pub fn grpc_endpoint(&self) -> String {
        format!("http://127.0.0.1:{}", self.local_grpc_port)
    }

    async fn wait_until_ready(&self) -> Result<()> {
        let client = reqwest::Client::new();
        let url = format!("{}/health", self.endpoint());
        for _ in 0..30 {
            if client.get(&url).send().await.is_ok() {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        bail!("worker did not respond through the SSH tunnel in time")
    }
}

impl Drop for SshTunnel {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl SshRpcTunnel {
    pub async fn connect(node: &NodeRecord, remote_port: u16) -> Result<Self> {
        let local_port = reserve_port()?;
        let mut command = Command::new("ssh");
        command
            .arg("-N")
            .arg("-o")
            .arg("BatchMode=yes")
            .arg("-o")
            .arg("StrictHostKeyChecking=accept-new")
            .arg("-o")
            .arg("ExitOnForwardFailure=yes")
            .arg("-o")
            .arg("ConnectTimeout=10")
            .arg("-p")
            .arg(node.address.port.to_string())
            .arg("-L")
            .arg(format!("{local_port}:127.0.0.1:{remote_port}"));
        if let Some(key) = &node.address.ssh_key {
            command.arg("-i").arg(key);
        }
        let child = command
            .arg(format!("{}@{}", node.address.user, node.address.host))
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .context("could not start the SSH RPC tunnel")?;
        let tunnel = Self { child, local_port };
        tunnel.wait_until_ready().await?;
        Ok(tunnel)
    }

    pub fn endpoint(&self) -> String {
        format!("127.0.0.1:{}", self.local_port)
    }

    async fn wait_until_ready(&self) -> Result<()> {
        for _ in 0..30 {
            if tokio::net::TcpStream::connect(self.endpoint())
                .await
                .is_ok()
            {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        bail!("ggml-rpc-server did not respond through the SSH tunnel in time")
    }
}

impl Drop for SshRpcTunnel {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn reserve_port() -> Result<u16> {
    Ok(TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}
