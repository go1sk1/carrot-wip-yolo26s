//! 주행 모델과 학습 경로의 비교 표시. 조향과 가감속에는 반영하지 않는다.
use model::{HybridHud, HybridNotice, NooState};

use crate::derive::Frame;
use crate::service::Service as S;

const MS: u64 = 1_000_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Events {
    pub(crate) comparison: Option<Comparison>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Comparison {
    pub left: bool,
    pub inferred: bool,
    pub graph: &'static str,
    pub frame: u32,
    pub capture: u64,
    pub decision: u64,
    pub mode: HybridNotice,
}

fn lamps_match(left: bool, right: bool, turning_left: bool, inferred: bool) -> bool {
    if inferred { !left && !right } else { left == turning_left && right != turning_left }
}

impl Events {
    fn notice(&self, f: &Frame<'_>, boot: u64) -> Option<HybridNotice> {
        let a = self.comparison?;
        let car = &f.msg.car;
        let elapsed = f.link.now_ns().saturating_sub(f.session.started_ns);
        let age = boot.checked_sub(a.capture)?;
        if !lamps_match(car.blinker.left, car.blinker.right, a.left, a.inferred)
            || !car.lat_enabled
            || !f.msg.control.lat_active
            || car.steering_pressed
            || car.brake_pressed
            || car.gas_pressed
            || !(2.0..=if a.left { 60.0 / 3.6 } else { 40.0 / 3.6 }).contains(&car.v_ego)
            || ![(S::CarState, 100), (S::CarControl, 100), (S::ModelV2, 180)].iter().all(|&(s, limit)| {
                f.link.healthy(s)
                    && f.link.now_ns().checked_sub(f.link.logged_ns(s)).is_some_and(|age| age <= limit * MS)
            })
            || a.capture == 0
            || a.graph != f.msg.model.graph?
            || f.msg.model.frame.checked_sub(a.frame)? > 6
            || age >= elapsed.min(350 * MS)
            || a.decision.checked_sub(a.capture)? > 200 * MS
            || boot.checked_sub(a.decision)? >= 285 * MS
        {
            return None;
        }
        Some(a.mode)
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
    fn control_notice(f: &Frame<'_>) -> Option<HybridNotice> {
        let a = f.msg.controls.turnlab?;
        let car = &f.msg.car;
        if a.frame != f.msg.model.frame
            || a.model_ns != f.link.logged_ns(S::ModelV2)
            || f.msg.model.graph.is_none()
            || !car.lat_enabled
            || !f.msg.control.lat_active
            || car.steering_pressed
            || car.brake_pressed
            || car.gas_pressed
            || !lamps_match(car.blinker.left, car.blinker.right, a.left, a.inferred)
            || ![(S::ControlsState, 100), (S::CarState, 100), (S::CarControl, 100), (S::ModelV2, 100)]
                .iter()
                .all(|&(s, limit)| {
                    f.link.healthy(s)
                        && f.link
                            .now_ns()
                            .checked_sub(f.link.logged_ns(s))
                            .is_some_and(|age| age <= limit * MS)
                })
            || f.link.logged_ns(S::ControlsState) <= f.session.started_ns
        {
            return None;
        }
        Some(a.mode)
    }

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
        let controlled = Self::control_notice(f);
        HybridHud { noo: self.noo(f), notice: controlled.or(notice), control_target: controlled.is_some() }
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
    use model::HybridNotice::{Over, Under};

    #[test]
    fn control_target_is_bound_to_the_exact_current_model() {
        let mut msg = Messages::default();
        let mut links = Links::new();
        let mut session = Session::default();
        let inputs = Inputs::default();
        msg.device.started = true;
        msg.ignition.on = true;
        links.check(200 * MS);
        session.update(&msg, &links);
        links.finish_frame();
        let now = 1000 * MS;
        let source = now - 2 * MS;
        for service in [S::ControlsState, S::CarState, S::CarControl, S::ModelV2] {
            links.receive(service, source, true, now);
        }
        links.check(now);
        session.update(&msg, &links);
        msg.car.lat_enabled = true;
        msg.car.blinker.left = true;
        msg.control.lat_active = true;
        msg.model.graph = Some("cd210");
        msg.model.frame = 48;
        let mut message = capnp::message::Builder::new_default();
        let mut root = message.init_root::<crate::log_capnp::controls_state::Builder>();
        {
            let mut a = root.reborrow().init_turnlab_assist();
            a.set_active(true);
            a.set_frame(48);
            a.set_model_mono_time(source);
            a.set_weight("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
            a.set_status("control_target");
            a.set_side(-1);
            a.set_mode(1);
            a.set_path_peak_m(0.15);
            a.set_curvature_delta(-0.0001);
        }
        msg.controls.read(root.into_reader()).unwrap();
        let show = |msg: &Messages| {
            History::control_notice(&Frame { msg, link: &links, inputs: &inputs, session: &session })
        };
        assert_eq!(show(&msg), Some(Under));
        msg.model.frame = 49;
        assert_eq!(show(&msg), None);
        msg.model.frame = 48;
        msg.car.steering_pressed = true;
        assert_eq!(show(&msg), None);
        msg.car.steering_pressed = false;
        msg.car.blinker.left = false;
        assert_eq!(show(&msg), None, "an old indicated target cannot become an inferred one");
        msg.controls.turnlab.as_mut().unwrap().inferred = true;
        assert_eq!(show(&msg), Some(Under));
        msg.car.blinker.left = true;
        msg.car.blinker.right = true;
        assert_eq!(show(&msg), None, "hazards never stand in for an unsignalled turn");
    }

    #[test]
    fn expired_or_unrelated_predictions_do_not_show() {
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
        for s in [S::CarState, S::CarControl, S::ModelV2] {
            links.receive(s, now - 2 * MS, true, now);
        }
        links.check(now);
        session.update(&msg, &links);
        msg.car.lat_enabled = true;
        msg.car.blinker.left = true;
        msg.car.v_ego = 10.0;
        msg.control.lat_active = true;
        msg.model.graph = Some("cd210");
        msg.model.frame = 48;
        let receipt = Comparison {
            left: true,
            inferred: false,
            graph: "cd210",
            frame: 47,
            capture: boot - 90 * MS,
            decision: boot - 30 * MS,
            mode: Under,
        };
        let show = |msg: &Messages, inputs: &Inputs| {
            inputs.files.hybrid.notice(&Frame { msg, link: &links, inputs, session: &session }, boot)
        };
        for mode in [Under, Over] {
            inputs.files.hybrid.comparison = Some(Comparison { mode, ..receipt });
            assert_eq!(show(&msg, &inputs), Some(mode));
        }
        for invalid in [
            Comparison { left: false, ..receipt },
            Comparison { graph: "scarab", ..receipt },
            Comparison { frame: 41, ..receipt },
            Comparison { frame: 49, ..receipt },
            Comparison { decision: boot + MS, ..receipt },
            Comparison { capture: boot - 340 * MS, decision: boot - 300 * MS, ..receipt },
            Comparison { capture: boot - 250 * MS, ..receipt },
            Comparison { decision: boot - 100 * MS, ..receipt },
        ] {
            inputs.files.hybrid.comparison = Some(invalid);
            assert_eq!(show(&msg, &inputs), None);
        }
        inputs.files.hybrid.comparison = Some(receipt);
        msg.car.steering_pressed = true;
        assert_eq!(show(&msg, &inputs), None);
        msg.car.steering_pressed = false;
        msg.car.v_ego = 17.0;
        assert_eq!(show(&msg, &inputs), None);
        msg.car.v_ego = 10.0;
        msg.control.lat_active = false;
        assert_eq!(show(&msg, &inputs), None);
        msg.control.lat_active = true;
        for stale in [now + MS, now - 181 * MS] {
            links.receive(S::ModelV2, stale, true, now);
            links.check(now);
            let f = Frame { msg: &msg, link: &links, inputs: &inputs, session: &session };
            assert_eq!(inputs.files.hybrid.notice(&f, boot), None);
        }
    }
}
