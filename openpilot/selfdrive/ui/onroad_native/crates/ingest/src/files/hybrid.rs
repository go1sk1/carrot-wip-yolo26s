//! 기존 cutin_badge.py, steering_badge.py와 같은 기록을 읽는다.
use std::path::Path;

use serde_json::Value;

use super::Status;
use crate::hybrid::{Application, Events};

pub(super) struct Reader {
    cutin: Status,
    application: Status,
    owner: Status,
    session: String,
}

impl Reader {
    pub fn new(memory: &Path) -> Self {
        Self {
            cutin: Status::new(memory.join("n16-cutin-hud.json"), 128),
            application: Status::new(memory.join("yolop-lateral-application.json"), 4096),
            owner: Status::new(memory.join("yolop-owner.json"), 4096),
            session: std::fs::read_to_string("/proc/sys/kernel/random/boot_id").unwrap_or_default(),
        }
    }

    pub fn read(&mut self) -> Events {
        let cutin = self.cutin.read();
        let stamp = |key: &str| cutin.and_then(|v| v.get(key)?.as_u64()).unwrap_or(0);
        let applied =
            self.application.read().and_then(|a| application(a, self.owner.read()?, self.session.trim()));
        Events { braking: stamp("braking"), approach: stamp("approach"), applied }
    }
}

fn application(a: &Value, owner: &Value, session: &str) -> Option<Application> {
    let cfg = owner.get("cfg")?;
    let relay = owner.get("relay_id")?.as_str()?;
    if session.is_empty()
        || a.get("session")? != session
        || relay.len() != 32
        || a.get("relay_id")? != relay
        || a.get("stage")? != "lateralPlan"
        || a.get("lateral_applied")? != true
        || a.get("longitudinal_applied")? != false
        || !a.get("hold")?.is_null()
        || a.get("candidate_sequence")?.as_u64()? == 0
        || cfg.get("control_enabled")? != true
        || cfg.get("turn_enabled")? != true
    {
        return None;
    }
    let plan = Application {
        left: match a.get("turn")?.as_str()? {
            "left" => true,
            "right" => false,
            _ => return None,
        },
        model: a.get("model_mono_ns")?.as_u64()?,
        start: a.get("plan_start_ns")?.as_u64()?,
        end: a.get("plan_end_ns")?.as_u64()?,
        source: a.get("source_timestamp_ns")?.as_u64()?,
        published: a.get("timestamp_ns")?.as_u64()?,
        owner: owner.get("at")?.as_u64()?,
        max_age_ms: cfg.get("max_source_age_ms")?.as_u64()?,
    };
    (plan.model > 0
        && plan.model <= plan.start
        && plan.start <= plan.end
        && plan.source > 0
        && plan.source <= plan.published
        && (50..=200).contains(&plan.max_age_ms))
    .then_some(plan)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::files::testing::Folder;

    #[test]
    fn reject_cross_session_malformed_or_oversized_records() {
        let folder = Folder::new("hybrid");
        let mut reader = Reader::new(&folder.0);
        reader.session = "session\n".into();
        let relay = "a".repeat(32);
        let app = json!({"session":"session", "relay_id":relay, "stage":"lateralPlan",
            "lateral_applied":true, "longitudinal_applied":false, "hold":null, "candidate_sequence":1,
            "turn":"left", "model_mono_ns":2, "plan_start_ns":3, "plan_end_ns":4,
            "source_timestamp_ns":5, "timestamp_ns":6});
        let owner = json!({"relay_id":relay, "at":5, "cfg":{"turn_enabled":true,
            "control_enabled":true, "max_source_age_ms":120}});
        folder.write("n16-cutin-hud.json", r#"{"braking":123,"approach":true}"#);
        folder.write("yolop-lateral-application.json", app.to_string());
        assert_eq!(reader.read(), Events { braking: 123, ..Events::default() });
        folder.write("yolop-owner.json", owner.to_string());
        assert!(reader.read().applied.unwrap().left);
        for (key, invalid) in [
            ("session", json!("old")),
            ("turn", json!("straight")),
            ("relay_id", json!("b".repeat(32))),
            ("hold", json!(false)),
            ("plan_start_ns", json!(5)),
            ("lateral_applied", json!(1)),
            ("candidate_sequence", json!(true)),
            ("longitudinal_applied", json!(true)),
        ] {
            let mut bad = app.clone();
            bad[key] = invalid;
            assert!(application(&bad, &owner, "session").is_none());
        }
        folder.write("n16-cutin-hud.json", format!("{:129}", r#"{"braking":123}"#));
        folder.write("yolop-owner.json", format!("{:4097}", owner.to_string()));
        assert_eq!(reader.read(), Events::default());
    }
}
