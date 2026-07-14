use bymesh_protocol::{ExecutionFrame, OpenSessionRequest, SessionResponse};
use std::{
    collections::HashMap,
    sync::{Arc, RwLock},
};
use thiserror::Error;
use uuid::Uuid;

const MAX_SESSIONS: usize = 1024;

#[derive(Clone, Default)]
pub(crate) struct SessionManager {
    sessions: Arc<RwLock<HashMap<Uuid, Session>>>,
}

struct Session {
    model_id: String,
    last_sequence: Option<u64>,
}

#[derive(Debug, Error)]
pub(crate) enum SessionError {
    #[error("session not found")]
    NotFound,
    #[error("invalid sequence: expected greater than {last}, received {received}")]
    Sequence { last: u64, received: u64 },
    #[error("internal session state unavailable")]
    Lock,
    #[error("active session limit reached")]
    Limit,
}

impl SessionManager {
    pub(crate) fn open(
        &self,
        request: OpenSessionRequest,
    ) -> Result<SessionResponse, SessionError> {
        let session_id = Uuid::new_v4();
        let mut sessions = self.sessions.write().map_err(|_| SessionError::Lock)?;
        if sessions.len() >= MAX_SESSIONS {
            return Err(SessionError::Limit);
        }
        sessions.insert(
            session_id,
            Session {
                model_id: request.model_id.clone(),
                last_sequence: None,
            },
        );
        Ok(SessionResponse {
            session_id,
            model_id: request.model_id,
            status: "open".into(),
        })
    }

    pub(crate) fn close(&self, session_id: Uuid) -> bool {
        self.sessions
            .write()
            .map(|mut sessions| sessions.remove(&session_id).is_some())
            .unwrap_or(false)
    }

    pub(crate) fn rollback(
        &self,
        session_id: Uuid,
        last_sequence: u64,
    ) -> Result<(), SessionError> {
        let mut sessions = self.sessions.write().map_err(|_| SessionError::Lock)?;
        let session = sessions
            .get_mut(&session_id)
            .ok_or(SessionError::NotFound)?;
        session.last_sequence = Some(last_sequence);
        Ok(())
    }

    pub(crate) fn accept(&self, frame: ExecutionFrame) -> Result<ExecutionFrame, SessionError> {
        let mut sessions = self.sessions.write().map_err(|_| SessionError::Lock)?;
        let session = sessions
            .get_mut(&frame.session_id)
            .ok_or(SessionError::NotFound)?;
        if let Some(last) = session.last_sequence
            && frame.sequence <= last
        {
            return Err(SessionError::Sequence {
                last,
                received: frame.sequence,
            });
        }
        session.last_sequence = Some(frame.sequence);
        let _ = &session.model_id;
        Ok(frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bymesh_protocol::FrameSpec;

    #[test]
    fn rejects_replayed_sequence() {
        let manager = SessionManager::default();
        let opened = manager
            .open(OpenSessionRequest {
                model_id: "demo".into(),
            })
            .unwrap();
        let frame = ExecutionFrame::new(
            FrameSpec {
                session_id: opened.session_id,
                sequence: 1,
                first_layer: 0,
                last_layer: 0,
                rows: 1,
                cols: 1,
                dtype: "FP32".into(),
                flags: 0,
            },
            vec![1],
        );
        manager.accept(frame.clone()).unwrap();
        assert!(matches!(
            manager.accept(frame),
            Err(SessionError::Sequence { .. })
        ));
    }
}
