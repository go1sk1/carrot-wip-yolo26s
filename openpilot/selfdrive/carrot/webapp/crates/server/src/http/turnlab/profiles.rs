//! Bounded, direct-LAN requests. No uploaded weights, file paths or shell arguments.
//! The helper owns the device lock, offroad proof, single-use challenge and transaction.
use super::super::{Access, Policy, SettingsSource, access::LocalPeer};
use axum::{
    Extension, Json, Router,
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::post,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{process::Stdio, sync::Arc, time::Duration};
use tokio::{io::AsyncWriteExt, sync::Mutex};

#[derive(Clone)]
struct Profiles {
    live: bool,
    lock: Arc<Mutex<()>>,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "action", rename_all = "lowercase", deny_unknown_fields)]
enum Request {
    List {},
    Prepare { revision: String, target: String },
    Confirm { ticket: String, code: String },
    Cancel { ticket: String },
}

impl Request {
    fn valid(&self) -> bool {
        let hex = |s: &str, n| s.len() == n && s.bytes().all(|x| x.is_ascii_hexdigit());
        match self {
            Self::List {} => true,
            Self::Prepare { revision, target } => hex(revision, 64) && hex(target, 64),
            Self::Confirm { ticket, code } => {
                hex(ticket, 32) && code.len() == 6 && code.bytes().all(|x| x.is_ascii_digit())
            }
            Self::Cancel { ticket } => hex(ticket, 32),
        }
    }
}

async fn invoke(request: Request) -> Option<Value> {
    let mut process = tokio::process::Command::new("/usr/local/venv/bin/python3")
        .args(["-B", "-m", "openpilot.selfdrive.turnlab.profile_api"])
        .current_dir("/data/openpilot")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .process_group(0)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(false)
        .spawn()
        .ok()?;
    let mut input = process.stdin.take()?;
    input
        .write_all(&serde_json::to_vec(&request).ok()?)
        .await
        .ok()?;
    drop(input);
    let result = process.wait_with_output().await.ok()?;
    if !result.status.success() || result.stdout.len() > 262144 {
        return None;
    }
    serde_json::from_slice(&result.stdout).ok()
}

async fn handle(
    LocalPeer(local): LocalPeer,
    Extension(service): Extension<Profiles>,
    Extension(source): Extension<SettingsSource>,
    Json(request): Json<Request>,
) -> Response {
    if !local
        || !service.live
        || source.recovers()
        || !source.write_models
        || source.models.is_none()
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    if !request.valid() {
        return StatusCode::BAD_REQUEST.into_response();
    }
    if !std::path::Path::new("/AGNOS").is_file() {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    let Ok(lock) = service.lock.try_lock_owned() else {
        return StatusCode::TOO_MANY_REQUESTS.into_response();
    };
    // Closing the HTTP connection must not interrupt a durable profile switch.
    let task = tokio::spawn(async move {
        let _guard = lock;
        invoke(request).await
    });
    let value = tokio::time::timeout(Duration::from_secs(10), task)
        .await
        .ok()
        .and_then(Result::ok)
        .flatten()
        .unwrap_or_else(|| json!({"error":"unavailable"}));
    ([(header::CACHE_CONTROL, "no-store")], Json(value)).into_response()
}

pub(super) fn routes(access: &Access, live: bool) -> Router {
    Router::new()
        .route(
            "/api/turnlab/models",
            access.guard(Policy::Maintenance, post(handle)),
        )
        .layer(Extension(Profiles {
            live,
            lock: Arc::default(),
        }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_fixed_owner_operations_are_accepted() {
        for bad in [
            json!({"action":"list","path":"/tmp/x"}),
            json!({"action":"enable"}),
            json!({"action":"confirm","ticket":"0".repeat(32),"code":"12345x"}),
            json!({"action":"prepare","revision":"a".repeat(64),"target":"../x"}),
        ] {
            assert!(!serde_json::from_value::<Request>(bad).is_ok_and(|r| r.valid()));
        }
        assert!(
            serde_json::from_value::<Request>(json!({"action":"list"}))
                .unwrap()
                .valid()
        );
    }
}
