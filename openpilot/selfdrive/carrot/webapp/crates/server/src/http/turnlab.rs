//! The path comparison remains read-only. Owner-confirmed profile maintenance uses
//! a separate worker with its own parking checks. The Python/cereal reader runs
//! only while requested, and never opens a camera or publishes vehicle messages.
use super::{Access, Policy};
#[cfg(target_os = "linux")]
mod profiles;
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
struct Feed(Arc<Mutex<Session>>, bool);

#[derive(Default)]
struct Session {
    cached: Option<(Instant, Value)>,
    instruments: Option<(Instant, Value)>,
    #[cfg(target_os = "linux")]
    worker: Option<Worker>,
    #[cfg(target_os = "linux")]
    last_start: Option<Instant>,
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
    let vehicle = value["vehicle"]["valid_for_ms"]
        .as_u64()
        .unwrap_or(0)
        .min(100)
        .saturating_sub(ms);
    let control = value["vehicle"]["control_valid_for_ms"]
        .as_u64()
        .map_or(vehicle, |ttl| ttl.saturating_sub(ms).min(vehicle));
    if vehicle > 0 {
        value["vehicle"]["valid_for_ms"] = json!(vehicle);
        if value["vehicle"]["control_valid_for_ms"].is_u64() {
            value["vehicle"]["control_valid_for_ms"] = json!(control);
            if control == 0 {
                value["vehicle"]["lat_active"] = Value::Null;
            }
        }
    } else {
        value["vehicle"] = Value::Null;
    }
    if value["state"] == "instruments" {
        // An instrument update never confirms a control target or renews a path.
        value["applied_for_ms"] = json!(0);
        value["data"] = Value::Null;
    } else if remaining == 0 {
        value["state"] = json!("waiting");
        if !value["data"].is_null() {
            value["reason"] = json!("expired");
        }
        value["data"] = Value::Null;
        value["applied_for_ms"] = json!(0);
    } else {
        let age = value.get("age_ms").and_then(Value::as_u64).unwrap_or(0);
        value["age_ms"] = json!(age.saturating_add(ms));
        let applied = value
            .get("applied_for_ms")
            .and_then(Value::as_u64)
            .unwrap_or(0)
            .saturating_sub(ms)
            .min(control);
        value["applied_for_ms"] = json!(applied);
        if value.get("state").and_then(Value::as_str) == Some("applied") && applied == 0 {
            value["state"] = json!("proposal");
        }
    }
    value
}

impl Session {
    async fn snapshot(&mut self, fast: bool) -> Value {
        let reuse = Duration::from_millis(if fast { 6 } else { 45 });
        if fast
            && let Some((at, value)) = &self.instruments
            && at.elapsed() < reuse
        {
            return aged(value.clone(), at.elapsed());
        }
        if let Some((at, value)) = &self.cached
            && at.elapsed() < reuse
        {
            return aged(value.clone(), at.elapsed());
        }
        let started = Instant::now();
        let value = self.read(fast).await;
        if fast && value["state"] == "instruments" {
            self.instruments = Some((started, value.clone()));
        } else {
            self.instruments = None;
            self.cached = Some((started, value.clone()));
        }
        aged(value, started.elapsed())
    }

    #[cfg(not(target_os = "linux"))]
    async fn read(&mut self, _fast: bool) -> Value {
        waiting()
    }

    #[cfg(target_os = "linux")]
    async fn read(&mut self, fast: bool) -> Value {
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
        if first {
            if self
                .last_start
                .is_some_and(|at| at.elapsed() < Duration::from_secs(3))
            {
                return waiting();
            }
            self.last_start = Some(Instant::now());
        }
        // Own the worker across await. Cancellation closes its pipes, so the
        // next request cannot consume its reply. EOF lets cereal free its slots.
        let worker = self.worker.take().or_else(|| Worker::spawn().ok());
        let Some(mut worker) = worker else {
            return waiting();
        };
        let limit = Duration::from_millis(if first { 3000 } else { 750 });
        match tokio::time::timeout(limit, worker.reply(fast)).await {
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
            .process_group(0)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            // A killed cereal reader can leak shared queue slots. Closing the
            // pipes lets the Python worker unwind and release its subscriptions.
            .kill_on_drop(false)
            .spawn()?;
        let input = child.stdin.take().expect("piped worker input");
        let output = tokio::io::BufReader::new(child.stdout.take().expect("piped worker output"));
        Ok(Self {
            child,
            input,
            output,
        })
    }

    async fn reply(&mut self, fast: bool) -> std::io::Result<Value> {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt};
        let command: &[u8] = if fast { b"live\n" } else { b"snapshot\n" };
        self.input.write_all(command).await?;
        self.input.flush().await?;
        let mut line = String::new();
        let count = (&mut self.output).take(65537).read_line(&mut line).await?;
        if count == 0 || count > 65536 || !line.ends_with('\n') {
            return Err(std::io::Error::other("invalid local viewer reply"));
        }
        serde_json::from_str(&line).map_err(std::io::Error::other)
    }
}

async fn info() -> Json<Value> {
    Json(json!({"protocol":PROTOCOL,"page":"/turnlab/","read_only":true}))
}
async fn sample(feed: Feed, fast: bool) -> Option<Value> {
    // Only one reader request can run. A disconnected HTTP client drops its
    // JoinHandle, letting this bounded task finish and return the worker to the
    // cache. Competing callers never create queued work or another subscriber.
    let value = if !feed.1 {
        let mut value = waiting();
        value["reason"] = json!("live_disabled");
        value
    } else if let Ok(mut session) = feed.0.try_lock_owned() {
        tokio::spawn(async move { session.snapshot(fast).await })
            .await
            .unwrap_or_else(|_| waiting())
    } else {
        return None;
    };
    Some(value)
}
async fn state(Extension(feed): Extension<Feed>) -> Response {
    let value = sample(feed, false).await.unwrap_or_else(waiting);
    ([(header::CACHE_CONTROL, "no-store")], Json(value)).into_response()
}

// Send the plot before the optional, much larger diagnostic record. When the
// conflated vehicle summary is absent, retain just the last raw measurement.
#[cfg(target_os = "linux")]
fn dashboard(mut value: Value) -> Value {
    let missing = value["vehicle"].is_null();
    if let Some(fields) = value.as_object_mut() {
        fields.remove("comparison");
        if let Some(events) = fields.remove("events")
            && missing
            && events["schema"] == 1
            && let Some(row) = events["carState"].as_array().and_then(|rows| rows.last())
        {
            fields.insert(
                "events".into(),
                json!({"schema":1,"at_ns":events["at_ns"],"carState":[row]}),
            );
        }
    }
    value
}

#[cfg(target_os = "linux")]
fn stream_period(headers: &axum::http::HeaderMap) -> (bool, Duration) {
    // The fastest negotiated cadence is the published carState rate.
    let fast = headers
        .get("x-turnlab-instruments")
        .is_some_and(|v| v == "1");
    let ms = if !fast {
        50
    } else if headers.get("x-turnlab-meter-ms").is_some_and(|v| v == "10") {
        10
    } else {
        20
    };
    (fast, Duration::from_millis(ms))
}

#[cfg(target_os = "linux")]
async fn stream(Extension(feed): Extension<Feed>, headers: axum::http::HeaderMap) -> Response {
    use axum::body::Body;
    use futures_util::stream::unfold;
    use tokio::time::{MissedTickBehavior, interval};

    if !feed.1 {
        return axum::http::StatusCode::SERVICE_UNAVAILABLE.into_response();
    }
    let log = headers.get("x-turnlab-journal").is_some_and(|v| v == "1");
    let (fast, period) = stream_period(&headers);
    let start = Instant::now();
    let mut ticks = interval(period);
    ticks.set_missed_tick_behavior(MissedTickBehavior::Skip);
    // Backpressure skips ticks. Never start another cereal subscription or
    // buffer a queue of frames. Renew the read policy and clock every 30 s.
    let body = unfold((ticks, None::<Vec<u8>>), move |(mut ticks, pending)| {
        let feed = feed.clone();
        async move {
            if let Some(bytes) = pending {
                return Some((Ok::<_, std::io::Error>(bytes), (ticks, None)));
            }
            loop {
                ticks.tick().await;
                if start.elapsed() >= Duration::from_secs(30) {
                    return None;
                }
                let Some(value) = sample(feed.clone(), fast).await else {
                    continue;
                };
                // Offset from request admission, before encoding. It allows
                // the phone to charge queued bytes and transit against TTLs.
                let offset = start.elapsed().as_millis();
                let record = if log && value["state"] != "instruments" {
                    let mut bytes = serde_json::to_vec(&value).ok()?;
                    bytes.push(b'\n');
                    Some(bytes)
                } else {
                    None
                };
                let mut bytes = serde_json::to_vec(&(offset, dashboard(value))).ok()?;
                bytes.push(b'\n');
                return Some((Ok(bytes), (ticks, record)));
            }
        }
    });
    (
        [
            (header::CACHE_CONTROL, "no-store"),
            (header::CONTENT_TYPE, "application/x-ndjson"),
            (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        ],
        Body::from_stream(body),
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

pub(super) fn routes(access: &Access, live: bool) -> Router {
    let router = Router::new();
    #[cfg(target_os = "linux")]
    let router = router.merge(profiles::routes(access, live)).route(
        "/api/turnlab/stream",
        access.guard(Policy::Read, get(stream)),
    );
    router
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
        .layer(Extension(Feed(Arc::default(), live)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn stream_sends_plot_first_and_only_logs_on_request() {
        use axum::http::HeaderMap;
        use futures_util::StreamExt;
        let disabled = stream(Extension(Feed::default()), HeaderMap::new()).await;
        assert_eq!(
            disabled.status(),
            axum::http::StatusCode::SERVICE_UNAVAILABLE
        );
        for log in [true, false] {
            let feed = Feed(Arc::default(), true);
            let record = json!({"protocol":PROTOCOL,"state":"native","valid_for_ms":240,
                "vehicle":null,"events":{"schema":1,"at_ns":100,"carState":[[1],[2]],"carControl":[[3]]},
                "comparison":{"inputs":42}});
            feed.0.lock().await.cached = Some((Instant::now(), record));
            let mut headers = HeaderMap::new();
            if log {
                headers.insert("x-turnlab-journal", "1".parse().unwrap());
            }
            let response = stream(Extension(feed), headers).await;
            let mut body = response.into_body().into_data_stream();
            let first = body.next().await.unwrap().unwrap();
            assert_eq!(first.last(), Some(&b'\n'));
            let frame: Value = serde_json::from_slice(&first).unwrap();
            assert!(frame[0].is_u64());
            assert_eq!(frame[1]["events"]["carState"], json!([[2]]));
            assert!(frame[1]["events"]["carControl"].is_null());
            assert!(frame[1]["comparison"].is_null());
            let second: Value =
                serde_json::from_slice(&body.next().await.unwrap().unwrap()).unwrap();
            if log {
                assert_eq!(second["comparison"]["inputs"], 42);
                assert_eq!(second["events"]["carState"], json!([[1], [2]]));
            } else {
                assert!(second.is_array());
            }
        }
    }
    #[tokio::test]
    async fn fast_instruments_never_replace_a_legacy_snapshot() {
        let feed = Feed(Arc::default(), true);
        let mut s = feed.0.lock().await;
        s.cached = Some((
            Instant::now(),
            json!({"protocol":PROTOCOL,"state":"native","valid_for_ms":240}),
        ));
        s.instruments = Some((
            Instant::now(),
            json!({"protocol":PROTOCOL,"state":"instruments",
            "vehicle":{"valid_for_ms":80,"steering_deg":21}}),
        ));
        let v = s.snapshot(true).await;
        assert_eq!(v["state"], "instruments");
        assert_eq!(v["vehicle"]["steering_deg"], 21);
        assert_eq!(v["applied_for_ms"], 0);
        assert!(aged(v, Duration::from_millis(81))["vehicle"].is_null());
        assert_eq!(s.snapshot(false).await["state"], "native");
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn fast_instrument_lines_do_not_consume_a_journal_line() {
        use axum::http::HeaderMap;
        use futures_util::StreamExt;
        let feed = Feed(Arc::default(), true);
        let mut headers = HeaderMap::new();
        headers.insert("x-turnlab-instruments", "1".parse().unwrap());
        headers.insert("x-turnlab-journal", "1".parse().unwrap());
        let response = stream(Extension(feed.clone()), headers).await;
        let mut body = response.into_body().into_data_stream();
        feed.0.lock().await.instruments = Some((
            Instant::now(),
            json!({"protocol":PROTOCOL,
            "state":"instruments","vehicle":{"valid_for_ms":95,"speed_kph":24}}),
        ));
        let line: Value = serde_json::from_slice(&body.next().await.unwrap().unwrap()).unwrap();
        assert_eq!(line[1]["state"], "instruments");
        let next: Value = serde_json::from_slice(&body.next().await.unwrap().unwrap()).unwrap();
        assert!(next.is_array());
    }

    #[tokio::test]
    async fn competing_clients_do_not_queue_or_start_another_reader() {
        let feed = Feed(Arc::default(), true);
        let owner = feed.0.lock().await;
        let response =
            tokio::time::timeout(Duration::from_millis(100), state(Extension(feed.clone())))
                .await
                .expect("a competing request must return without waiting for the reader");
        assert_eq!(response.status(), axum::http::StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), 16384)
            .await
            .unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["protocol"], PROTOCOL);
        assert_eq!(value["state"], "waiting");
        assert!(value["data"].is_null());
        drop(owner);
    }

    #[tokio::test]
    async fn recovery_and_disabled_live_sources_never_start_or_read_a_worker() {
        let feed = Feed::default();
        let owner = feed.0.lock().await;
        let response = state(Extension(feed.clone())).await;
        let bytes = axum::body::to_bytes(response.into_body(), 16384)
            .await
            .unwrap();
        let value: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(value["state"], "waiting");
        assert_eq!(value["reason"], "live_disabled");
        assert!(value["data"].is_null());
        #[cfg(target_os = "linux")]
        assert!(owner.worker.is_none());
        drop(owner);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn stream_keeps_legacy_rates_and_bounds_the_new_rate() {
        let mut h = axum::http::HeaderMap::new();
        h.insert("x-turnlab-meter-ms", "10".parse().unwrap());
        assert_eq!(stream_period(&h), (false, Duration::from_millis(50)));
        h.insert("x-turnlab-instruments", "1".parse().unwrap());
        assert_eq!(stream_period(&h), (true, Duration::from_millis(10)));
        h.remove("x-turnlab-meter-ms");
        assert_eq!(stream_period(&h), (true, Duration::from_millis(20)));
        for requested in ["0", "1", "0.001", "9999999"] {
            h.insert("x-turnlab-meter-ms", requested.parse().unwrap());
            assert_eq!(stream_period(&h), (true, Duration::from_millis(20)));
        }
    }

    #[test]
    fn a_fresh_angle_cannot_renew_a_stale_control_sample() {
        let value = json!({"protocol":PROTOCOL,"state":"instruments",
            "vehicle":{"valid_for_ms":80,"control_valid_for_ms":15,"steering_deg":-0.7,"lat_active":true}});
        let mut model = value.clone();
        model["state"] = json!("applied");
        model["valid_for_ms"] = json!(200);
        model["applied_for_ms"] = json!(75);
        let expired = aged(model, Duration::from_millis(18));
        assert_eq!(expired["state"], "proposal");
        assert_eq!(expired["applied_for_ms"], 0);
        let aged = aged(value, Duration::from_millis(18));
        assert_eq!(aged["vehicle"]["valid_for_ms"], 62);
        assert_eq!(aged["vehicle"]["control_valid_for_ms"], 0);
        assert!(aged["vehicle"]["lat_active"].is_null());
    }

    #[test]
    fn vehicle_expires_independently_of_the_model() {
        let input = json!({"protocol":PROTOCOL,"state":"native","valid_for_ms":10,
            "data":{"frame":2},"vehicle":{"speed_kph":0,"valid_for_ms":80}});
        let waiting = aged(input, Duration::from_millis(20));
        assert_eq!(waiting["reason"], "expired");
        assert!(waiting["data"].is_null());
        assert_eq!(waiting["vehicle"]["valid_for_ms"], 60);
        let next = aged(waiting, Duration::from_millis(60));
        assert!(next["vehicle"].is_null());
    }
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
