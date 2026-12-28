//! Turn Lab comparison state. A receipt can never claim a steering command.
use super::Status;
use crate::hybrid::{Comparison, Events};
use model::HybridNotice;
use serde_json::Value;
use std::path::Path;

pub(super) struct Reader {
    state: Status,
    session: String,
}
impl Reader {
    pub fn new(memory: &Path) -> Self {
        Self {
            state: Status::new(memory.join("carrot-turnlab.json"), 1024),
            session: std::fs::read_to_string("/proc/sys/kernel/random/boot_id").unwrap_or_default(),
        }
    }
    pub fn read(&mut self) -> Events {
        let comparison = self.state.read().and_then(|v| read_comparison(v, self.session.trim()));
        Events { comparison }
    }
}
fn read_comparison(v: &Value, boot: &str) -> Option<Comparison> {
    if boot.is_empty()
        || v.get("schema")?.as_u64()? != 2
        || v.get("boot")?.as_str()? != boot
        || v.get("sent")?.as_bool()?
    {
        return None;
    }
    let frame = u32::try_from(v.get("frame")?.as_u64()?).ok()?;
    if frame == 0 {
        return None;
    }
    let shift = v.get("shift_um")?.as_i64()?;
    let side = v.get("side")?.as_i64()?;
    let inferred = match (v.get("direction_inferred"), v.get("indicator")) {
        (None, None) => false,
        (Some(flag), Some(raw)) => {
            let inferred = flag.as_bool()?;
            let raw = raw.as_i64()?;
            if (inferred && raw != 0) || (!inferred && raw != side) {
                return None;
            }
            inferred
        }
        _ => return None,
    };
    Some(Comparison {
        left: match side {
            -1 => true,
            1 => false,
            _ => return None,
        },
        inferred,
        graph: match v.get("model")?.as_str()? {
            "cd210" => "cd210",
            "scarab" => "scarab",
            "k-model" => "k-model",
            _ => return None,
        },
        mode: match v.get("mode")?.as_i64()? {
            1 if (1..=150_000).contains(&shift) => HybridNotice::Under,
            -1 if (-150_000..=-1).contains(&shift) => HybridNotice::Over,
            _ => return None,
        },
        frame,
        capture: v.get("capture")?.as_u64()?,
        decision: v.get("decision")?.as_u64()?,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::files::testing::Folder;
    use serde_json::json;
    #[test]
    fn reject_wrong_session_authority_and_malformed_records() {
        let folder = Folder::new("hybrid");
        let mut reader = Reader::new(&folder.0);
        reader.session = "session".into();
        let file = "carrot-turnlab.json";
        let v = json!({"boot":"session","sent":false,"schema":2,"shift_um":-75000,"side":-1,"model":"cd210","mode":-1,"frame":33,"capture":5,"decision":9});
        folder.write(file, v.to_string());
        assert_eq!(reader.read().comparison.unwrap().mode, HybridNotice::Over);
        for (k, x) in [
            ("sent", json!(true)),
            ("model", json!("n16")),
            ("boot", json!("other")),
            ("side", json!(0)),
            ("mode", json!(2)),
            ("mode", json!(0)),
            ("schema", json!(1)),
            ("shift_um", json!(0)),
            ("shift_um", json!(1000)),
            ("shift_um", json!(-150001)),
            ("frame", json!(0)),
        ] {
            let mut invalid = v.clone();
            invalid[k] = x;
            assert!(read_comparison(&invalid, "session").is_none());
        }
        folder.write(file, format!("{:1025}", v.to_string()));
        assert!(reader.read().comparison.is_none());
    }
}
