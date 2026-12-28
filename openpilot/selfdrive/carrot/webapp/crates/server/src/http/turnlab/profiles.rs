//! Direct LAN only. The helper verifies a paired signature and PC-sealed packet
//! before accepting a new model. No file paths or shell arguments are accepted.
use super::super::{Access, Policy, SettingsSource, access::LocalPeer};
use axum::{
    Extension, Json, Router,
    extract::DefaultBodyLimit,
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
    Prepare {
        revision: String,
        target: String,
        on_reboot: bool,
    },
    Confirm {
        ticket: String,
        code: String,
    },
    Cancel {
        ticket: String,
    },
    Reboot {
        ticket: String,
    },
    Bind {
        key: String,
    },
    Bindconfirm {
        ticket: String,
        code: String,
    },
    Authorize {
        key: String,
        revision: String,
        target: String,
        on_reboot: bool,
    },
    Signed {
        ticket: String,
        signature: String,
        packet: String,
    },
}

impl Request {
    fn valid(&self) -> bool {
        let hex = |s: &str, n| s.len() == n && s.bytes().all(|x| x.is_ascii_hexdigit());
        let b64 = |s: &str| {
            s.bytes()
                .all(|c| c.is_ascii_alphanumeric() || b"+/=".contains(&c))
        };
        match self {
            Self::List {} => true,
            Self::Prepare {
                revision,
                target,
                on_reboot,
            } => *on_reboot && hex(revision, 64) && hex(target, 64),
            Self::Confirm { ticket, code } | Self::Bindconfirm { ticket, code } => {
                hex(ticket, 32) && code.len() == 6 && code.bytes().all(|x| x.is_ascii_digit())
            }
            Self::Cancel { ticket } | Self::Reboot { ticket } => hex(ticket, 32),
            Self::Bind { key } => key.len() == 392 && b64(key),
            Self::Authorize {
                key,
                revision,
                target,
                on_reboot,
            } => *on_reboot && hex(key, 64) && hex(revision, 64) && hex(target, 64),
            Self::Signed {
                ticket,
                signature,
                packet,
            } => {
                hex(ticket, 32)
                    && signature.len() == 344
                    && b64(signature)
                    && packet.len() <= 11 * 1024 * 1024
                    && b64(packet)
            }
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
            access
                .guard(Policy::Maintenance, post(handle))
                .layer(DefaultBodyLimit::max(12 * 1024 * 1024)),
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
            json!({"action":"reboot","ticket":"abc"}),
            json!({"action":"reboot","ticket":"a".repeat(32),"force":true}),
            json!({"action":"prepare","revision":"a".repeat(64),"target":"b".repeat(64)}),
            json!({"action":"authorize","key":"a".repeat(64),"revision":"b".repeat(64),"target":"c".repeat(64),"on_reboot":false}),
            json!({"action":"confirm","ticket":"0".repeat(32),"code":"12345x"}),
            json!({"action":"prepare","revision":"a".repeat(64),"target":"../x","on_reboot":true}),
            json!({"action":"bind","key":"short"}),
            json!({"action":"signed","ticket":"a".repeat(32),"signature":"b".repeat(344),"packet":"!"}),
            json!({"action":"authorize","key":"c".repeat(64),"revision":"d".repeat(64),"target":"x","on_reboot":true}),
        ] {
            assert!(!serde_json::from_value::<Request>(bad).is_ok_and(|r| r.valid()));
        }
        for good in [
            json!({"action":"reboot","ticket":"a".repeat(32)}),
            json!({"action":"prepare","revision":"a".repeat(64),"target":"b".repeat(64),"on_reboot":true}),
            json!({"action":"authorize","key":"a".repeat(64),"revision":"b".repeat(64),"target":"c".repeat(64),"on_reboot":true}),
        ] {
            assert!(serde_json::from_value::<Request>(good).is_ok_and(|r| r.valid()));
        }
        assert!(
            serde_json::from_value::<Request>(json!({"action":"list"}))
                .unwrap()
                .valid()
        );
        assert!(
            serde_json::from_value::<Request>(json!({"action":"signed","ticket":"a".repeat(32),
                "signature":"b".repeat(344),"packet":"AA=="}))
            .unwrap()
            .valid()
        );
    }
}
