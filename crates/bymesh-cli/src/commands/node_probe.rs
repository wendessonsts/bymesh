use crate::{cli::SessionProbeArgs, tunnel::SshTunnel};
use anyhow::{Context, Result, bail};
use bymesh_edge::{config::DataPaths, registry};
use bymesh_protocol::grpc::{
    CloseSessionRequest, FramePacket, HealthRequest as GrpcHealthRequest,
    OpenSessionRequest as GrpcOpenSessionRequest, by_mesh_worker_client::ByMeshWorkerClient,
};
use bymesh_protocol::{ExecutionFrame, FrameSpec, OpenSessionRequest, SessionResponse, Transport};
use tonic::{
    Request,
    transport::{Certificate, Channel, ClientTlsConfig, Identity},
};

pub(crate) async fn session_probe(paths: &DataPaths, args: SessionProbeArgs) -> Result<()> {
    let node = registry::get(&paths.nodes, &args.node_id)?;
    let tunnel = if node.address.transport == Transport::SshTunnel {
        Some(SshTunnel::connect(&node).await?)
    } else {
        None
    };
    let endpoint = tunnel
        .as_ref()
        .map(SshTunnel::endpoint)
        .unwrap_or_else(|| node.address.endpoint.clone());
    let client = reqwest::Client::new();
    let session: SessionResponse = client
        .post(format!("{endpoint}/internal/sessions"))
        .json(&OpenSessionRequest {
            model_id: args.model_id.clone(),
        })
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let frame = probe_frame(session.session_id);
    let response = client
        .post(format!("{endpoint}/internal/execute"))
        .header("content-type", "application/octet-stream")
        .body(frame.encode()?)
        .send()
        .await?
        .error_for_status()?
        .bytes()
        .await?;
    let decoded = ExecutionFrame::decode(&response)?;
    if decoded.session_id != session.session_id
        || decoded.sequence != 1
        || decoded.payload != frame.payload
    {
        bail!("data-plane response does not match the sent frame");
    }
    client
        .delete(format!(
            "{endpoint}/internal/sessions/{}",
            session.session_id
        ))
        .send()
        .await?
        .error_for_status()?;
    println!(
        "Session {} validated on node {}",
        session.session_id, node.id
    );
    Ok(())
}

pub(crate) async fn grpc_probe(paths: &DataPaths, args: SessionProbeArgs) -> Result<()> {
    let node = registry::get(&paths.nodes, &args.node_id)?;
    let tunnel = if node.address.transport == Transport::SshTunnel {
        Some(SshTunnel::connect(&node).await?)
    } else {
        None
    };
    let endpoint = match tunnel.as_ref() {
        Some(tunnel) => tunnel.grpc_endpoint(),
        None => direct_grpc_endpoint(
            &node.address.endpoint,
            node.address.grpc_endpoint.as_deref(),
        )?,
    };
    let channel = connect_grpc(&node, endpoint).await?;
    let mut client = ByMeshWorkerClient::new(channel);
    let health = client
        .health(Request::new(GrpcHealthRequest {}))
        .await?
        .into_inner();
    if health.protocol_version != bymesh_protocol::PROTOCOL_VERSION as u32 {
        bail!("incompatible protocol version: {}", health.protocol_version);
    }
    let session = client
        .open_session(Request::new(GrpcOpenSessionRequest {
            model_id: args.model_id,
        }))
        .await?
        .into_inner();
    let session_id = session.session_id.parse()?;
    let frame = probe_frame(session_id);
    let mut responses = client
        .execute(Request::new(tokio_stream::iter([FramePacket {
            data: frame.encode()?,
        }])))
        .await?
        .into_inner();
    let response = responses
        .message()
        .await?
        .context("worker ended the gRPC stream without responding")?;
    let decoded = ExecutionFrame::decode(&response.data)?;
    if decoded.session_id != session_id || decoded.sequence != 1 || decoded.payload != frame.payload
    {
        bail!("gRPC response does not match the sent frame");
    }
    client
        .close_session(Request::new(CloseSessionRequest {
            session_id: session.session_id,
        }))
        .await?;
    println!("gRPC session {} validated on node {}", session_id, node.id);
    Ok(())
}

fn probe_frame(session_id: uuid::Uuid) -> ExecutionFrame {
    ExecutionFrame::new(
        FrameSpec {
            session_id,
            sequence: 1,
            first_layer: 0,
            last_layer: 0,
            rows: 1,
            cols: 1,
            dtype: "FP32".into(),
            flags: 0,
        },
        vec![0, 0, 128, 63],
    )
}

pub(crate) fn direct_grpc_endpoint(endpoint: &str, configured: Option<&str>) -> Result<String> {
    if let Some(configured) = configured {
        return Ok(configured.trim_end_matches('/').into());
    }
    let mut url = endpoint.parse::<reqwest::Url>()?;
    let port = url
        .port_or_known_default()
        .context("endpoint has no known port")?;
    url.set_port(Some(port.checked_add(1).context("invalid gRPC port")?))
        .map_err(|_| anyhow::anyhow!("could not derive gRPC endpoint"))?;
    Ok(url.to_string().trim_end_matches('/').into())
}

pub(crate) async fn connect_grpc(
    node: &bymesh_protocol::NodeRecord,
    endpoint: String,
) -> Result<Channel> {
    let parsed = reqwest::Url::parse(&endpoint)?;
    let mut channel = Channel::from_shared(endpoint)?;
    if parsed.scheme() == "https" {
        let domain = node
            .address
            .grpc_tls_domain
            .as_deref()
            .or_else(|| parsed.host_str())
            .context("TLS endpoint has no domain")?;
        let mut tls = ClientTlsConfig::new()
            .domain_name(domain)
            .with_native_roots();
        if let Some(ca) = &node.address.grpc_ca {
            tls = tls.ca_certificate(Certificate::from_pem(std::fs::read(ca)?));
        }
        match (
            &node.address.grpc_client_cert,
            &node.address.grpc_client_key,
        ) {
            (Some(cert), Some(key)) => {
                tls = tls.identity(Identity::from_pem(
                    std::fs::read(cert)?,
                    std::fs::read(key)?,
                ));
            }
            (None, None) => {}
            _ => bail!("gRPC TLS requires a client certificate and key"),
        }
        channel = channel.tls_config(tls)?;
    } else if node.address.grpc_tls_domain.is_some()
        || node.address.grpc_ca.is_some()
        || node.address.grpc_client_cert.is_some()
        || node.address.grpc_client_key.is_some()
    {
        bail!("gRPC TLS options require an https:// endpoint");
    }
    Ok(channel.connect().await?)
}
