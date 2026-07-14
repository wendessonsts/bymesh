use crate::{
    backend::{Backend, FrameExecutionError},
    session::{SessionError, SessionManager},
};
use bymesh_protocol::grpc::{
    CloseSessionRequest, CloseSessionResponse, FramePacket, HealthRequest, HealthResponse,
    OpenSessionRequest as GrpcOpenSessionRequest, RollbackSessionRequest, RollbackSessionResponse,
    SessionResponse,
    by_mesh_worker_server::{ByMeshWorker, ByMeshWorkerServer},
};
use bymesh_protocol::{ExecutionFrame, OpenSessionRequest};
use std::{net::SocketAddr, path::PathBuf, time::Instant};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status, Streaming, transport::Server};
use uuid::Uuid;

#[derive(Clone)]
struct Service {
    worker_id: String,
    model_id: Option<String>,
    backend: Backend,
    sessions: SessionManager,
    started: Instant,
}

pub async fn serve(
    bind: SocketAddr,
    worker_id: String,
    model_id: Option<String>,
    backend: Backend,
    sessions: SessionManager,
    started: Instant,
    tls: Option<TlsFiles>,
) -> anyhow::Result<()> {
    let service = Service {
        worker_id,
        model_id,
        backend,
        sessions,
        started,
    };
    if let Some(tls) = tls {
        let certificate = std::fs::read(&tls.cert)?;
        let key = std::fs::read(&tls.key)?;
        let identity = tonic::transport::Identity::from_pem(certificate, key);
        let mut config = tonic::transport::ServerTlsConfig::new().identity(identity);
        if let Some(client_ca) = tls.client_ca {
            config = config.client_ca_root(tonic::transport::Certificate::from_pem(std::fs::read(
                client_ca,
            )?));
        }
        Server::builder()
            .tls_config(config)?
            .add_service(ByMeshWorkerServer::new(service))
            .serve(bind)
            .await?;
    } else {
        Server::builder()
            .add_service(ByMeshWorkerServer::new(service))
            .serve(bind)
            .await?;
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct TlsFiles {
    pub cert: PathBuf,
    pub key: PathBuf,
    pub client_ca: Option<PathBuf>,
}

#[tonic::async_trait]
impl ByMeshWorker for Service {
    async fn health(
        &self,
        _request: Request<HealthRequest>,
    ) -> Result<Response<HealthResponse>, Status> {
        Ok(Response::new(HealthResponse {
            protocol_version: bymesh_protocol::PROTOCOL_VERSION as u32,
            worker_id: self.worker_id.clone(),
            status: self.backend.status().into(),
            model_id: self.model_id.clone().unwrap_or_default(),
            uptime_seconds: self.started.elapsed().as_secs(),
        }))
    }

    async fn open_session(
        &self,
        request: Request<GrpcOpenSessionRequest>,
    ) -> Result<Response<SessionResponse>, Status> {
        let opened = self
            .sessions
            .open(OpenSessionRequest {
                model_id: request.into_inner().model_id,
            })
            .map_err(session_status)?;
        Ok(Response::new(SessionResponse {
            session_id: opened.session_id.to_string(),
            model_id: opened.model_id,
            status: opened.status,
        }))
    }

    async fn close_session(
        &self,
        request: Request<CloseSessionRequest>,
    ) -> Result<Response<CloseSessionResponse>, Status> {
        let id = Uuid::parse_str(&request.into_inner().session_id)
            .map_err(|_| Status::invalid_argument("invalid session_id"))?;
        let closed = self.sessions.close(id);
        if closed {
            self.backend.clear_session(id);
        }
        Ok(Response::new(CloseSessionResponse { closed }))
    }

    async fn rollback_session(
        &self,
        request: Request<RollbackSessionRequest>,
    ) -> Result<Response<RollbackSessionResponse>, Status> {
        let request = request.into_inner();
        let session_id = Uuid::parse_str(&request.session_id)
            .map_err(|_| Status::invalid_argument("invalid session_id"))?;
        self.backend
            .rollback_session(
                session_id,
                usize::try_from(request.kv_length)
                    .map_err(|_| Status::invalid_argument("invalid kv_length"))?,
            )
            .map_err(Status::failed_precondition)?;
        self.sessions
            .rollback(session_id, request.last_sequence)
            .map_err(session_status)?;
        Ok(Response::new(RollbackSessionResponse { rolled_back: true }))
    }

    type ExecuteStream = ReceiverStream<Result<FramePacket, Status>>;

    async fn execute(
        &self,
        request: Request<Streaming<FramePacket>>,
    ) -> Result<Response<Self::ExecuteStream>, Status> {
        let mut stream = request.into_inner();
        let sessions = self.sessions.clone();
        let backend = self.backend.clone();
        let (sender, receiver) = mpsc::channel(8);
        tokio::spawn(async move {
            loop {
                let packet = match stream.message().await {
                    Ok(Some(packet)) => packet,
                    Ok(None) => break,
                    Err(error) => {
                        let _ = sender.send(Err(error)).await;
                        break;
                    }
                };
                let result = execute_packet(&sessions, &backend, packet).map_err(|error| {
                    let status = *error;
                    tracing::warn!(code = ?status.code(), message = %status.message(), "failed to execute gRPC frame");
                    status
                });
                if sender.send(result).await.is_err() {
                    break;
                }
            }
        });
        Ok(Response::new(ReceiverStream::new(receiver)))
    }
}

fn execute_packet(
    sessions: &SessionManager,
    backend: &Backend,
    packet: FramePacket,
) -> Result<FramePacket, Box<Status>> {
    let frame = ExecutionFrame::decode(&packet.data)
        .map_err(|error| Box::new(Status::invalid_argument(error.to_string())))?;
    let accepted = sessions
        .accept(frame)
        .map_err(|error| Box::new(session_status(error)))?;
    let response = backend
        .execute_frame(accepted)
        .map_err(|error| Box::new(frame_status(error)))?;
    Ok(FramePacket {
        data: response
            .encode()
            .map_err(|error| Box::new(Status::internal(error.to_string())))?,
    })
}

fn frame_status(error: FrameExecutionError) -> Status {
    match error {
        FrameExecutionError::Unsupported => Status::unimplemented(error.to_string()),
        FrameExecutionError::Native(_) => Status::invalid_argument(error.to_string()),
    }
}

fn session_status(error: SessionError) -> Status {
    match error {
        SessionError::NotFound => Status::not_found("session not found"),
        SessionError::Sequence { .. } => Status::already_exists(error.to_string()),
        SessionError::Lock => Status::internal("session state unavailable"),
        SessionError::Limit => Status::resource_exhausted("active session limit reached"),
    }
}
