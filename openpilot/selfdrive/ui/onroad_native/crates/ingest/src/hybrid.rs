//! NOO와 끼어들기·조향 안내. 제어 입력은 만들지 않는다.
use model::{HybridHud, HybridNotice, NooState};

use crate::derive::Frame;
use crate::service::Service as S;

const MS: u64 = 1_000_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Events {
    pub(crate) braking: u64,
    pub(crate) approach: u64,
    pub(crate) applied: Option<Application>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Application {
    pub left: bool,
    pub model: u64,
    pub start: u64,
    pub end: u64,
    pub source: u64,
    pub published: u64,
    pub owner: u64,
    pub max_age_ms: u64,
}

impl Events {
    // 끼어들기와 릴레이 시각은 절전 시간을 포함한다. 계획 발행 구간은 cereal의 단조 시계다.
    fn notice(&self, f: &Frame<'_>, boot: u64) -> Option<HybridNotice> {
        let now = f.link.now_ns();
        let elapsed = now.saturating_sub(f.session.started_ns);
        let fresh = |at, limit| at > 0 && boot.checked_sub(at).is_some_and(|age| age < limit);
        if fresh(self.braking, elapsed.min(200 * MS)) {
            return Some(HybridNotice::Braking);
        }
        if fresh(self.approach, elapsed.min(550 * MS)) {
            return Some(HybridNotice::Approach);
        }
        let a = self.applied?;
        let car = &f.msg.car;
        let plan = &f.msg.lateral_plan;
        let logged = f.link.logged_ns(S::LateralPlan);
        if car.blinker.left != a.left
            || car.blinker.right == a.left
            || !car.lat_enabled
            || !f.msg.control.lat_active
            || car.steering_pressed
            || car.brake_pressed
            || car.gas_pressed
            || !plan.use_lane_lines
            || ![S::CarState, S::CarControl, S::LateralPlan].iter().all(|&s| f.link.healthy(s))
            || a.model != plan.model_ns
            || a.start <= f.session.started_ns
            || !(a.start..=a.end).contains(&logged)
            || a.end > now
            || !fresh(a.owner, 1_000 * MS)
            || !fresh(a.published, 80 * MS)
            || !fresh(a.source, a.max_age_ms * MS)
        {
            return None;
        }
        Some(if a.left { HybridNotice::Left } else { HybridNotice::Right })
    }
}

#[derive(Default)]
pub(crate) struct History {
    active_seen: bool,
    lost: Option<u64>,
    count: u8,
    last: Option<u64>,
}

impl History {
    pub fn update(&mut self, f: &Frame<'_>, alert: bool) -> HybridHud {
        if f.session.restarted || !f.session.started || alert {
            *self = Self::default();
        }
        if !f.session.started || alert {
            return HybridHud::default();
        }
        let events = &f.inputs.files.hybrid;
        let notice = if *events == Events::default() {
            None
        } else {
            #[cfg(feature = "native")]
            let boot = crate::clock::ingest_boottime_ns();
            #[cfg(not(feature = "native"))]
            let boot = f.link.now_ns();
            events.notice(f, boot)
        };
        HybridHud { noo: self.noo(f), notice }
    }

    // noo_badge.py와 같이 유실 즉시 파란색을 지우고, 서로 다른 정상 메시지 세 개를 기다린다.
    fn noo(&mut self, f: &Frame<'_>) -> Option<NooState> {
        if !f.msg.model.native_noo || !f.link.since(S::ModelV2, f.session.started_frame) {
            *self = Self::default();
            return None;
        }
        let now = f.link.now_ns();
        let healthy = f.link.healthy(S::ModelV2);
        if !healthy || !f.msg.model.noo_map {
            if self.active_seen {
                self.lost.get_or_insert(now);
            }
            self.count = 0;
            self.last = None;
        } else {
            if self.lost.is_none() {
                self.active_seen = true;
                return Some(NooState::Active);
            }
            if self.last.is_some_and(|t| now < t || now - t > 200 * MS) {
                self.count = 0;
            }
            if f.link.updated(S::ModelV2) {
                self.last = Some(now);
                self.count += 1;
                if self.count >= 3 {
                    self.lost = None;
                    return Some(NooState::Active);
                }
            }
        }
        let checking = healthy && self.lost.is_some_and(|t| now.saturating_sub(t) < 1_000 * MS);
        Some(if checking { NooState::Checking } else { NooState::Inactive })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{decode::Messages, derive::Session, inputs::Inputs, link::Links};
    use model::HybridNotice::{Approach, Braking, Left, Right};

    #[test]
    fn only_current_applied_turns_are_shown_and_cutin_takes_priority() {
        let mut msg = Messages::default();
        let mut links = Links::new();
        let mut session = Session::default();
        let mut inputs = Inputs::default();
        msg.device.started = true;
        msg.ignition.on = true;
        links.check(200 * MS);
        session.update(&msg, &links);
        links.finish_frame();
        let now = 1000 * MS;
        let boot = 3000 * MS;
        for s in [S::CarState, S::CarControl, S::LateralPlan] {
            links.receive(s, now - 2 * MS, true, now);
        }
        links.check(now);
        session.update(&msg, &links);
        msg.car.lat_enabled = true;
        msg.car.blinker.left = true;
        msg.control.lat_active = true;
        msg.lateral_plan.model_ns = now - 12 * MS;
        msg.lateral_plan.use_lane_lines = true;
        let receipt = Application {
            left: true,
            model: msg.lateral_plan.model_ns,
            start: now - 3 * MS,
            end: now - MS,
            source: boot - 40 * MS,
            published: boot - MS,
            owner: boot - 90 * MS,
            max_age_ms: 120,
        };
        inputs.files.hybrid.applied = Some(receipt);
        let show = |msg: &Messages, inputs: &Inputs| {
            inputs.files.hybrid.notice(&Frame { msg, link: &links, inputs, session: &session }, boot)
        };
        assert_eq!(show(&msg, &inputs), Some(Left));
        for invalid in [
            Application { left: false, ..receipt },
            Application { model: 1, ..receipt },
            Application { end: now - 3 * MS, ..receipt },
            Application { start: now - MS, ..receipt },
            Application { source: boot - 120 * MS, ..receipt },
            Application { source: boot - 90 * MS, published: boot - 80 * MS, ..receipt },
            Application { owner: boot - 1000 * MS, ..receipt },
        ] {
            inputs.files.hybrid.applied = Some(invalid);
            assert_eq!(show(&msg, &inputs), None);
        }
        inputs.files.hybrid.applied = Some(Application { left: false, ..receipt });
        msg.car.blinker.right = true;
        assert_eq!(show(&msg, &inputs), None);
        msg.car.blinker.left = false;
        assert_eq!(show(&msg, &inputs), Some(Right));
        msg.car.steering_pressed = true;
        assert_eq!(show(&msg, &inputs), None);
        msg.car.steering_pressed = false;
        inputs.files.hybrid.approach = boot - 549 * MS;
        inputs.files.hybrid.braking = boot - 199 * MS;
        assert_eq!(show(&msg, &inputs), Some(Braking));
        inputs.files.hybrid.braking -= MS;
        assert_eq!(show(&msg, &inputs), Some(Approach));
        inputs.files.hybrid.approach -= MS;
        assert_eq!(show(&msg, &inputs), Some(Right));
        let f = Frame { msg: &msg, link: &links, inputs: &inputs, session: &session };
        assert_eq!(History::default().update(&f, true), HybridHud::default());
        links.receive(S::CarControl, now, false, now);
        let f = Frame { msg: &msg, link: &links, inputs: &inputs, session: &session };
        assert_eq!(inputs.files.hybrid.notice(&f, boot), None);
    }
}
