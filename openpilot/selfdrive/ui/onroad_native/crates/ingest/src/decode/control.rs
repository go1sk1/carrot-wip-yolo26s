use capnp::Result;
use model::{AlertStatus, HybridNotice, Line};

use super::model::read_line;
use super::{finite, number_at, read_text};
use crate::car_capnp::car_control::h_u_d_control::{AudibleAlert, VisualAlert};
use crate::log_capnp::{
    controls_state, lateral_plan, live_parameters_data, longitudinal_plan, selfdrive_state,
};

#[derive(Debug, Default)]
pub(crate) struct ControlsState {
    pub curvature: Option<f32>,
    pub desired_curvature: Option<f32>,
    /// 차가 따로 알리지 않을 때 쓰는 설정속도
    pub v_cruise: f32,
    pub active_lane_line: bool,
    pub angle_control: bool,
    /// 패럴랙스가 고른 조향을 쓰는 중
    pub parallax_steering: bool,
    pub turnlab: Option<TurnTarget>,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TurnTarget {
    pub frame: u32,
    pub model_ns: u64,
    pub left: bool,
    pub inferred: bool,
    pub mode: HybridNotice,
}

fn turn_target(m: controls_state::Reader) -> Option<TurnTarget> {
    let a = m.get_turnlab_assist().ok()?;
    let side = a.get_side();
    let mode = a.get_mode();
    let peak = finite(a.get_path_peak_m())?;
    let delta = finite(a.get_curvature_delta())?;
    let inferred = a.get_direction_inferred();
    let indicator = a.get_indicator();
    if !a.get_active()
        || ![-1, 1].contains(&side)
        || ![-1, 1].contains(&mode)
        || peak * f32::from(mode) <= 0.0
        || peak.abs() > 0.150_001
        || delta * f32::from(side * mode) <= 0.0
        || (inferred && indicator != 0)
        || (!inferred && indicator != 0 && indicator != side)
        || a.get_status().ok()?.to_str().ok()? != "control_target"
    {
        return None;
    }
    let weight = a.get_weight().ok()?.to_str().ok()?;
    if weight.len() != 64 || !weight.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some(TurnTarget {
        frame: a.get_frame(),
        model_ns: a.get_model_mono_time(),
        left: side == -1,
        inferred,
        mode: if mode == 1 { HybridNotice::Under } else { HybridNotice::Over },
    })
}

impl ControlsState {
    pub fn read(&mut self, m: controls_state::Reader) -> Result<()> {
        use controls_state::lateral_control_state::Which;
        self.curvature = finite(m.get_curvature());
        self.desired_curvature = finite(m.get_desired_curvature());
        self.v_cruise = finite(m.get_deprecated().get_v_cruise()).unwrap_or_default();
        self.active_lane_line = m.get_active_lane_line();
        self.parallax_steering = m.get_parallax_steering_active();
        self.turnlab = turn_target(m);
        self.angle_control = matches!(m.get_lateral_control_state().which()?, Which::AngleState(_));
        Ok(())
    }
}

#[derive(Debug, Default)]
pub(crate) struct SelfdriveState {
    /// 켜지기 직전이거나 운전자가 개입하는 중
    pub overriding: bool,
    pub enabled: bool,
    pub active: bool,
    pub engageable: bool,
    pub experimental_mode: bool,
    /// 차간 성향 번호. 0 부터
    pub personality: u16,
    /// 0 없음 · 1 작게 · 2 중간 · 3 화면 전체
    pub alert_size: u16,
    pub alert_status: AlertStatus,
    pub alert_kind: String,
    pub alert_text1: String,
    pub alert_text2: String,
    pub steer_required: bool,
    /// 소리나 계기판으로도 알리는 것이 없다
    pub quiet: bool,
}

impl SelfdriveState {
    pub fn read(&mut self, m: selfdrive_state::Reader) -> Result<()> {
        use selfdrive_state::OpenpilotState as S;
        self.overriding = matches!(m.get_state()?, S::PreEnabled | S::Overriding);
        self.enabled = m.get_enabled();
        self.active = m.get_active();
        self.engageable = m.get_engageable();
        self.experimental_mode = m.get_experimental_mode();
        self.personality = m.get_personality()? as u16;
        self.alert_size = m.get_alert_size()? as u16;
        self.alert_status = match m.get_alert_status()? {
            selfdrive_state::AlertStatus::Normal => AlertStatus::Normal,
            selfdrive_state::AlertStatus::UserPrompt => AlertStatus::UserPrompt,
            selfdrive_state::AlertStatus::Critical => AlertStatus::Critical,
        };
        let (visual, sound) = (m.get_alert_hud_visual(), m.get_alert_sound());
        self.steer_required = visual == Ok(VisualAlert::SteerRequired);
        self.quiet = visual == Ok(VisualAlert::None) && sound == Ok(AudibleAlert::None);
        read_text(&mut self.alert_kind, m.get_alert_type()?);
        read_text(&mut self.alert_text1, m.get_alert_text1()?);
        read_text(&mut self.alert_text2, m.get_alert_text2()?);
        Ok(())
    }
}

#[derive(Debug, Default)]
pub(crate) struct LongitudinalPlan {
    pub x_state: i32,
    pub traffic_state: i32,
    pub cruise_target: f32,
    pub desired_distance: f32,
    pub driving_mode: i32,
    pub signal_suspended: bool,
    /// 0 없음 · 1 출발 막기 · 2 준비 · 3 초록 확인
    pub assist_action: u8,
    /// 2.5초 뒤의 속도(m/s)
    pub speed_ahead: Option<f32>,
}

/// 계획의 속도 17칸 가운데 2.5초 뒤인 마지막 칸.
const AHEAD: u32 = 16;

impl LongitudinalPlan {
    pub fn read(&mut self, m: longitudinal_plan::Reader) -> Result<()> {
        self.x_state = m.get_x_state();
        self.traffic_state = m.get_traffic_state();
        self.cruise_target = finite(m.get_cruise_target()).unwrap_or_default();
        self.desired_distance = finite(m.get_desired_distance()).unwrap_or_default();
        self.driving_mode = m.get_my_driving_mode();
        self.signal_suspended = m.get_signal_detection_suspended();
        self.assist_action = m.get_signal_assist_action();
        self.speed_ahead = number_at(m.get_speeds()?, AHEAD);
        Ok(())
    }
}

#[derive(Debug, Default)]
pub(crate) struct LateralPlan {
    pub model_ns: u64,
    pub use_lane_lines: bool,
    pub path: Line,
}

impl LateralPlan {
    pub fn read(&mut self, m: lateral_plan::Reader) -> Result<()> {
        self.model_ns = m.get_model_mono_time();
        self.use_lane_lines = m.get_use_lane_lines();
        read_line(&mut self.path, m.get_position()?)
    }
}

#[derive(Debug, Default)]
pub(crate) struct LiveParameters {
    pub roll: f32,
    pub steer_ratio: Option<f32>,
}

impl LiveParameters {
    pub fn read(&mut self, m: live_parameters_data::Reader) {
        self.roll = finite(m.get_roll()).unwrap_or_default();
        self.steer_ratio = finite(m.get_steer_ratio());
    }
}

#[cfg(test)]
mod turnlab_tests {
    use super::*;

    #[test]
    fn only_controller_provenance_has_a_control_target() {
        let mut message = capnp::message::Builder::new_default();
        let mut root = message.init_root::<controls_state::Builder>();
        assert!(turn_target(root.reborrow().into_reader()).is_none());
        {
            let mut a = root.reborrow().init_turnlab_assist();
            a.set_active(true);
            a.set_frame(32);
            a.set_model_mono_time(100);
            a.set_weight("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
            a.set_status("control_target");
            a.set_side(-1);
            a.set_mode(1);
            a.set_path_peak_m(0.15);
            a.set_curvature_delta(-0.0001);
        }
        assert!(turn_target(root.reborrow().into_reader()).unwrap().left);
        root.reborrow().get_turnlab_assist().unwrap().set_curvature_delta(0.0001);
        assert!(turn_target(root.reborrow().into_reader()).is_none());
        root.reborrow().get_turnlab_assist().unwrap().set_curvature_delta(-0.0001);
        root.reborrow().get_turnlab_assist().unwrap().set_direction_inferred(true);
        assert!(turn_target(root.reborrow().into_reader()).unwrap().inferred);
        root.reborrow().get_turnlab_assist().unwrap().set_indicator(-1);
        assert!(
            turn_target(root.reborrow().into_reader()).is_none(),
            "inferred means the real lamps were off"
        );
        root.reborrow().get_turnlab_assist().unwrap().set_direction_inferred(false);
        assert!(!turn_target(root.reborrow().into_reader()).unwrap().inferred);
        root.reborrow().get_turnlab_assist().unwrap().set_active(false);
        assert!(turn_target(root.into_reader()).is_none());
    }
}
