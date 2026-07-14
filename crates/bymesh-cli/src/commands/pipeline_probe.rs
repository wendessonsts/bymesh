use super::{node_probe, node_probe::direct_grpc_endpoint};
use crate::{cli::PipelineProbeArgs, tunnel::SshTunnel};
use anyhow::{Context, Result, bail};
use bymesh_edge::{
    config::{self, DataPaths},
    discover_local_hardware, model_dir, planner, registry,
};
use bymesh_protocol::grpc::{
    CloseSessionRequest, FramePacket, OpenSessionRequest as GrpcOpenSessionRequest,
    by_mesh_worker_client::ByMeshWorkerClient,
};
use bymesh_protocol::{
    ExecutionFrame, ExecutionPlan, FRAME_FLAG_DENSE_LINEAR, FrameSpec, LayerRange, PlanKind,
    Transport,
};
use std::time::{Duration, Instant};
use tonic::{Request, transport::Channel};
use uuid::Uuid;

struct Stage {
    node_id: String,
    range: LayerRange,
    channel: Channel,
}

struct StageReport {
    node_id: String,
    range: LayerRange,
    elapsed: Duration,
    input_bytes: usize,
    output_bytes: usize,
}

pub(crate) async fn run(paths: &DataPaths, args: PipelineProbeArgs) -> Result<()> {
    config::init(paths)?;
    let manifest_path = model_dir(paths, &args.model_id).join("manifest.json");
    let manifest = serde_json::from_slice(&std::fs::read(&manifest_path)?)
        .with_context(|| format!("model not registered: {}", args.model_id))?;
    let nodes = registry::load(&paths.nodes)?.nodes;
    let plans = planner::plan(&manifest, &discover_local_hardware(), &nodes)?;
    let plan = plans
        .iter()
        .find(|plan| matches!(plan.kind, PlanKind::DistributedPipeline))
        .context("no DistributedPipeline was calculated for the registered nodes")?;
    let (stages, _tunnels) = build_stages(plan, &args, &nodes).await?;
    let mut reports = Vec::with_capacity(stages.len());
    let mut payload = vec![0, 0, 128, 63];
    let mut cols = 1u32;
    for (sequence, stage) in (1u64..).zip(stages) {
        let input_bytes = payload.len();
        let mut client = ByMeshWorkerClient::new(stage.channel);
        let session = client
            .open_session(Request::new(GrpcOpenSessionRequest {
                model_id: args.model_id.clone(),
            }))
            .await?
            .into_inner();
        let session_id: Uuid = session.session_id.parse()?;
        let frame = ExecutionFrame::new(
            FrameSpec {
                session_id,
                sequence,
                first_layer: stage.range.first,
                last_layer: stage.range.last,
                rows: 1,
                cols,
                dtype: "FP32".into(),
                flags: if args.dense_linear {
                    FRAME_FLAG_DENSE_LINEAR
                } else {
                    0
                },
            },
            payload,
        );
        let started = Instant::now();
        let mut responses = client
            .execute(Request::new(tokio_stream::iter([FramePacket {
                data: frame.encode()?,
            }])))
            .await?
            .into_inner();
        let response = responses
            .message()
            .await?
            .context("Worker ended the pipeline without responding")?;
        let decoded = ExecutionFrame::decode(&response.data)?;
        if decoded.session_id != session_id || decoded.sequence != sequence {
            bail!("invalid response from stage {}", stage.node_id);
        }
        let output_bytes = decoded.payload.len();
        payload = decoded.payload;
        cols = decoded.cols;
        client
            .close_session(Request::new(CloseSessionRequest {
                session_id: session.session_id,
            }))
            .await?;
        reports.push(StageReport {
            node_id: stage.node_id,
            range: stage.range,
            elapsed: started.elapsed(),
            input_bytes,
            output_bytes,
        });
    }
    print_report(&reports);
    Ok(())
}

async fn build_stages(
    plan: &ExecutionPlan,
    args: &PipelineProbeArgs,
    nodes: &[bymesh_protocol::NodeRecord],
) -> Result<(Vec<Stage>, Vec<SshTunnel>)> {
    let local_range = plan
        .local_layers
        .clone()
        .context("DistributedPipeline has no local range")?;
    if plan.assignments.len() != args.node_ids.len() {
        bail!(
            "the plan requires {} VPSs, but {} were provided",
            plan.assignments.len(),
            args.node_ids.len()
        );
    }
    let local_channel = Channel::from_shared(args.local_grpc_endpoint.clone())?
        .connect()
        .await
        .context("local gRPC Worker unavailable")?;
    let mut stages = vec![Stage {
        node_id: "local".into(),
        range: local_range,
        channel: local_channel,
    }];
    let mut tunnels = Vec::new();
    for (assignment, node_id) in plan.assignments.iter().zip(&args.node_ids) {
        if &assignment.node_id != node_id {
            bail!(
                "node order differs from the plan: expected {}, received {}",
                assignment.node_id,
                node_id
            );
        }
        let node = nodes
            .iter()
            .find(|node| &node.id == node_id)
            .with_context(|| format!("node not found in the plan: {node_id}"))?;
        let tunnel = if node.address.transport == Transport::SshTunnel {
            Some(SshTunnel::connect(node).await?)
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
        let channel = node_probe::connect_grpc(node, endpoint).await?;
        if let Some(tunnel) = tunnel {
            tunnels.push(tunnel);
        }
        stages.push(Stage {
            node_id: node.id.clone(),
            range: assignment.layers.clone(),
            channel,
        });
    }
    Ok((stages, tunnels))
}

fn print_report(reports: &[StageReport]) {
    println!(
        "ExecutionPlan pipeline: {} stage(s) validated",
        reports.len()
    );
    for (index, report) in reports.iter().enumerate() {
        println!(
            "- {} [{}–{}]: {:.2} ms | {} -> {} bytes",
            report.node_id,
            report.range.first,
            report.range.last,
            report.elapsed.as_secs_f64() * 1_000.0,
            report.input_bytes,
            report.output_bytes
        );
        if index > 0 {
            println!("  hop {} measured including transport + execution", index);
        }
    }
}
