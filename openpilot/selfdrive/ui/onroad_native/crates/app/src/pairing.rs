//! The phone code exists only in the local display process. It is never part
//! of a shared snapshot, a recording, the web viewer or a diagnostic event.
use model::{AlertSize, AlertStatus, ControlState, UiSnapshot};
use scene::{Fonts, Painter, Point, Rect, Rgba, Scene, TextStyle};
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub struct Prompt {
    fingerprint: u32,
    code: u32,
    remaining_ms: u32,
    received: Instant,
}

impl Prompt {
    pub fn new(fingerprint: u32, code: u32, remaining_ms: u32) -> Option<Self> {
        (code < 1_000_000 && (1..=60_000).contains(&remaining_ms)).then(|| Self {
            fingerprint,
            code,
            remaining_ms,
            received: Instant::now(),
        })
    }

    fn seconds(self, s: &UiSnapshot, elapsed: Duration) -> Option<u32> {
        let drive = &s.drive;
        // Independently check what the road renderer sees. The host checks
        // raw standstill, CAN validity, ignition and control on every 50 ms tick.
        if !drive.started
            || !drive.ignition
            || drive.engaged
            || drive.state != ControlState::Disengaged
            || drive.lat_active
            || drive.long_active
            || s.car.gear.as_str() != "P"
            || s.car.lost
            || !s.car.v_ego_mps.is_finite()
            || s.car.v_ego_mps.abs() >= 0.01
            || s.shell.impact.is_some()
            || drive.alert.as_ref().is_some_and(|a| {
                a.size == AlertSize::Full || a.status == AlertStatus::Critical || a.steer_required
            })
            || elapsed >= Duration::from_millis(150)
        {
            return None;
        }
        let left = self.remaining_ms.saturating_sub(elapsed.as_millis() as u32);
        (left > 0).then_some(left.div_ceil(1000))
    }

    pub fn draw(self, snapshot: &UiSnapshot, fonts: &Fonts, scene: &mut Scene) -> bool {
        let Some(seconds) = self.seconds(snapshot, self.received.elapsed()) else {
            return false;
        };
        let k = (scene.width / 536.0).min(scene.height / 240.0);
        let (center, top) = (scene.width / 2.0, scene.height * 0.29);
        let bounds = Rect::new(center - 157.0 * k, top, 314.0 * k, 91.0 * k);
        let mut p = Painter::new(scene);
        p.fill_rounded(bounds, 11.0 * k, Rgba::hex(0x0a2436));
        p.stroke_rounded(bounds, 11.0 * k, k, Rgba::hex(0x55d6eb));
        let label = format!("휴대폰 등록  ·  {:08x}  ·  {}초", self.fingerprint, seconds);
        let code = format!("{:03}  {:03}", self.code / 1000, self.code % 1000);
        let hint = "식별자가 같을 때만 앱에 입력하세요. 기존 등록은 교체됩니다.";
        for (text, y, size, weight, rgb) in [
            (label.as_str(), 21.0, 15.0, 700, 0x83e7fa),
            (code.as_str(), 58.0, 34.0, 800, 0xffffff),
            (hint, 79.0, 11.0, 600, 0xc3dfed),
        ] {
            let run = fonts.shape(text, weight);
            let size = (size * k).min(290.0 * k / run.width.max(1.0));
            let at = Point::new(center - run.width * size / 2.0, top + y * k);
            let style = TextStyle { size, color: Rgba::hex(rgb), under: None };
            p.text(weight, &style, |put| put(&run, at));
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use model::{Alert, Device};

    fn parked() -> UiSnapshot {
        let mut s = UiSnapshot::default();
        s.drive.started = true;
        s.drive.ignition = true;
        s.car.gear.push('P');
        s
    }

    #[test]
    fn permit_lapses_without_host_and_never_extends_the_code() {
        assert!(Prompt::new(0, 0, 0).is_none());
        assert!(Prompt::new(0, 1_000_000, 1).is_none());
        assert!(Prompt::new(0, 1, 60_001).is_none());
        let p = Prompt::new(0, 0, 60_000).unwrap();
        assert_eq!(p.seconds(&parked(), Duration::from_millis(149)), Some(60));
        assert_eq!(p.seconds(&parked(), Duration::from_millis(150)), None);
        let p = Prompt::new(0, 0, 53).unwrap();
        assert_eq!(p.seconds(&parked(), Duration::from_millis(52)), Some(1));
        assert_eq!(p.seconds(&parked(), Duration::from_millis(53)), None);
    }

    #[test]
    fn motion_control_and_important_alerts_have_priority() {
        let p = Prompt::new(10, 27, 9000).unwrap();
        let changes: &[fn(&mut UiSnapshot)] = &[
            |s| s.drive.started = false,
            |s| s.drive.ignition = false,
            |s| s.drive.engaged = true,
            |s| s.drive.state = ControlState::Override,
            |s| s.drive.lat_active = true,
            |s| s.drive.long_active = true,
            |s| s.car.gear.clear(),
            |s| s.car.lost = true,
            |s| s.car.v_ego_mps = f32::NAN,
            |s| s.car.v_ego_mps = -0.1,
            |s| s.car.v_ego_mps = 0.1,
            |s| s.shell.impact = Some(Default::default()),
            |s| s.drive.alert = Some(Alert { size: AlertSize::Full, ..Alert::default() }),
            |s| s.drive.alert = Some(Alert { status: AlertStatus::Critical, ..Alert::default() }),
        ];
        for change in changes {
            let mut s = parked();
            change(&mut s);
            assert_eq!(p.seconds(&s, Duration::ZERO), None);
        }
    }

    #[test]
    fn local_code_is_drawn_only_on_a_parked_display() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/fonts/PretendardVariable.ttf");
        let fonts = Fonts::new(std::fs::read(path).unwrap(), vec![]).unwrap();
        for device in [Device::C3, Device::C4] {
            let (width, height) = components::size(device);
            let mut scene = Scene::default();
            scene.begin(width, height, Rgba::hex(0));
            let p = Prompt::new(0x00c0ffee, 42, 58_000).unwrap();
            assert!(!p.draw(&UiSnapshot::default(), &fonts, &mut scene));
            assert!(scene.items.is_empty());
            assert!(p.draw(&parked(), &fonts, &mut scene));
            assert_eq!(scene.items.len(), 5);
            assert!(scene.glyphs.len() > 40);
            assert!(scene.glyphs.iter().all(|g| (0.0..width).contains(&g.x) && g.y < height));
        }
    }
}
