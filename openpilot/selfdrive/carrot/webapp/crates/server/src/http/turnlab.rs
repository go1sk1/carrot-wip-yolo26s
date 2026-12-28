//! A private, read-only path comparison. The existing Python/cereal reader runs
//! only while requested, and never opens a camera or publishes vehicle messages.
use super::{Access, Policy};
use axum::{
    Extension, Json, Router,
    http::header,
    response::{IntoResponse, Response},
    routing::get,
};
use serde_json::{Value, json};
use std::{
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::Mutex;

const PROTOCOL: &str = "carrot-turnlab-view-v1";
const CSP: &str = "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'";
const PAGE: &str = include_str!("../../../../../../turnlab/viewer.html");
const SCRIPT: &str = include_str!("../../../../../../turnlab/viewer.mjs");
const STYLE: &str = include_str!("../../../../../../turnlab/viewer.css");

#[derive(Clone, Default)]
struct Feed(Arc<Mutex<Session>>);

#[derive(Default)]
struct Session {
    cached: Option<(Instant, Value)>,
    #[cfg(target_os = "linux")]
    worker: Option<Worker>,
}

fn waiting() -> Value {
    json!({"protocol":PROTOCOL,"boot":"","state":"waiting","reason":"input_unavailable",
           "valid_for_ms":0,"data":null,"vehicle":null,"enabled":false})
}

fn aged(mut value: Value, elapsed: Duration) -> Value {
    let ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
    if value.get("protocol").and_then(Value::as_str) != Some(PROTOCOL) {
        return waiting();
    }
    let remaining = value
        .get("valid_for_ms")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        .min(300)
        .saturating_sub(ms);
    value["valid_for_ms"] = json!(remaining);
    if remaining == 0 {
        value["state"] = json!("waiting");
        value["reason"] = json!("expired");
        value["data"] = Value::Null;
        value["vehicle"] = Value::Null;
    } else {
        let age = value.get("age_ms").and_then(Value::as_u64).unwrap_or(0);
        value["age_ms"] = json!(age.saturating_add(ms));
        let applied = value
            .get("applied_for_ms")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .saturating_sub(ms);
        value["applied_for_ms"] = json!(applied);
        if value.get("state").and_then(Value::as_str) == Some("applied") && applied == 0 {
            value["state"] = json!("proposal");
        }
    }
    value
}

impl Session {
    async fn snapshot(&mut self) -> Value {
        if let Some((at, value)) = &self.cached
            && at.elapsed() < Duration::from_millis(45)
        {
            return aged(value.clone(), at.elapsed());
        }
        let started = Instant::now();
        let value = self.read().await;
        self.cached = Some((started, value.clone()));
        aged(value, started.elapsed())
    }

    #[cfg(not(target_os = "linux"))]
    async fn read(&mut self) -> Value {
        waiting()
    }

    #[cfg(target_os = "linux")]
    async fn read(&mut self) -> Value {
        if !std::path::Path::new("/AGNOS").is_file() {
            return waiting();
        }
        if self
            .worker
            .as_mut()
            .is_some_and(|worker| worker.child.try_wait().ok().flatten().is_some())
        {
            self.worker = None;
        }
        let first = self.worker.is_none();
        // Own the worker across await. Cancelling a disconnected HTTP request
        // drops its pipes and child, so the next request cannot consume its reply.
        let worker = self.worker.take().or_else(|| Worker::spawn().ok());
        let Some(mut worker) = worker else {
            return waiting();
        };
        let limit = Duration::from_millis(if first { 3000 } else { 750 });
        match tokio::time::timeout(limit, worker.reply()).await {
            Ok(Ok(value)) => {
                self.worker = Some(worker);
                value
            }
            _ => waiting(),
        }
    }
}

#[cfg(target_os = "linux")]
struct Worker {
    child: tokio::process::Child,
    input: tokio::process::ChildStdin,
    output: tokio::io::BufReader<tokio::process::ChildStdout>,
}

#[cfg(target_os = "linux")]
impl Worker {
    fn spawn() -> std::io::Result<Self> {
        use std::process::Stdio;
        let mut child = tokio::process::Command::new("/usr/local/venv/bin/python3")
            .args(["-B", "-m", "openpilot.selfdrive.turnlab.viewer"])
            .current_dir("/data/openpilot")
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("OMP_NUM_THREADS", "1")
            .env("PYTHONDONTWRITEBYTECODE", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()?;
        let input = child.stdin.take().expect("piped worker input");
        let output = tokio::io::BufReader::new(child.stdout.take().expect("piped worker output"));
        Ok(Self {
            child,
            input,
            output,
        })
    }

    async fn reply(&mut self) -> std::io::Result<Value> {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt};
        self.input.write_all(b"snapshot\n").await?;
        self.input.flush().await?;
        let mut line = String::new();
        let count = (&mut self.output).take(16385).read_line(&mut line).await?;
        if count == 0 || count > 16384 || !line.ends_with('\n') {
            return Err(std::io::Error::other("invalid local viewer reply"));
        }
        serde_json::from_str(&line).map_err(std::io::Error::other)
    }
}

async fn info() -> Json<Value> {
    Json(json!({"protocol":PROTOCOL,"page":"/turnlab/","read_only":true}))
}
async fn state(Extension(feed): Extension<Feed>) -> Response {
    (
        [(header::CACHE_CONTROL, "no-store")],
        Json(feed.0.lock().await.snapshot().await),
    )
        .into_response()
}
fn text(body: &'static str, mime: &'static str) -> Response {
    (
        [
            (header::CONTENT_TYPE, mime),
            (header::CACHE_CONTROL, "no-store"),
            (header::CONTENT_SECURITY_POLICY, CSP),
        ],
        body,
    )
        .into_response()
}
async fn page() -> Response {
    text(PAGE, "text/html; charset=utf-8")
}
async fn script() -> Response {
    text(SCRIPT, "text/javascript; charset=utf-8")
}
async fn style() -> Response {
    text(STYLE, "text/css; charset=utf-8")
}

pub(super) fn routes(access: &Access) -> Router {
    Router::new()
        .route("/api/turnlab/info", access.guard(Policy::Read, get(info)))
        .route("/api/turnlab/state", access.guard(Policy::Read, get(state)))
        .route("/turnlab/", access.guard(Policy::Read, get(page)))
        .route(
            "/turnlab/assets/viewer.mjs",
            access.guard(Policy::Read, get(script)),
        )
        .route(
            "/turnlab/assets/viewer.css",
            access.guard(Policy::Read, get(style)),
        )
        .layer(Extension(Feed::default()))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cached_input_cannot_extend_geometry_or_control_confirmation() {
        let original = json!({"protocol":PROTOCOL,"state":"applied","valid_for_ms":200,"age_ms":60,
            "applied_for_ms":20,"data":{"peak_m":0.15},"vehicle":{"speed_kph":20}});
        let next = aged(original.clone(), Duration::from_millis(30));
        assert_eq!(next["state"], "proposal");
        assert_eq!(next["valid_for_ms"], 170);
        assert_eq!(next["data"]["peak_m"], 0.15);
        let expired = aged(original, Duration::from_millis(200));
        assert_eq!(expired["state"], "waiting");
        assert!(expired["data"].is_null());
    }
    #[test]
    fn routes_embed_only_the_read_only_comparison_assets() {
        assert!(PAGE.contains("v5 보정 제안 경로"));
        assert!(!PAGE.contains("젯슨"));
        assert!(SCRIPT.contains("/api/turnlab/state"));
        assert!(STYLE.contains("canvas"));
    }
}
