//! 주행 중에만 그리는 하이브리드 안내. 만료되거나 경고가 오면 잔상 없이 지운다.
use model::{HybridNotice, NooState};
use scene::{Painter, Point, Rect, Rgba, StrokeStyle};

use crate::{Look, Ui};

pub(crate) fn draw(ui: &Ui<'_>, p: &mut Painter<'_>) {
    if !ui.now.drive.started || ui.now.drive.alert.is_some() || ui.covered > 0.0 {
        return;
    }
    if let Some(state) = ui.now.hybrid.noo {
        noo(ui, state, p);
    }
    if let Some(notice) = ui.now.hybrid.notice {
        notice_plate(ui, notice, p);
    }
}

fn noo(ui: &Ui<'_>, state: NooState, p: &mut Painter<'_>) {
    let (color, label) = match state {
        NooState::Active => (Rgba::hex(0x2085FF), "경로 안내"),
        NooState::Checking => (Rgba::hex(0xC4CAD6), "경로 신호 확인 중"),
        NooState::Inactive => (Rgba::hex(0x949DAA), "미작동"),
    };
    let dark = Rgba::hex(0x060F1B);
    if !ui.is_c3() {
        let frame = Rect::new(2.0, 2.0, ui.whole_width() - 4.0, ui.height() - 4.0);
        p.stroke_rounded(frame, 0.0, 4.0, color);
        let name = if state == NooState::Checking { "NOO?" } else { "NOO" };
        p.fill_rounded(Rect::new(16.0, 53.0, 60.0, 16.0), 5.0, color);
        ui.text(p, name, 46.0, 66.0, Look::text(14.0, dark).centered().plain());
        return;
    }
    // 네이티브 화면은 중앙 윗줄을 기기 상태가 쓴다. 시각 아래에 표시해 신호등을 피한다.
    let width = 464.0_f32.min(ui.width() * 0.40);
    if width < 240.0 || ui.height() < 380.0 {
        return;
    }
    let rect = Rect::new(52.0, ui.rows_end().max(200.0) + 30.0, width, 94.0);
    let white = Rgba::hex(0xFFFFFF);
    p.fill_rounded(rect, 47.0, dark);
    p.stroke_rounded(rect, 47.0, 5.0, color);
    let mid = rect.y + 47.0;
    p.fill_circle(Point::new(rect.x + width * 0.09, mid), 12.0, color);
    ui.text(
        p,
        "NOO",
        rect.x + width * 0.29,
        mid + 15.0,
        Look::text(44.0, white).centered().within(width * 0.27).plain(),
    );
    let size = if state == NooState::Checking { 26.0 } else { 42.0 };
    ui.text(
        p,
        label,
        rect.x + width * 0.69,
        mid + size * 0.36,
        Look::text(size, white).centered().within(width * 0.49).plain(),
    );
}

fn notice_plate(ui: &Ui<'_>, notice: HybridNotice, p: &mut Painter<'_>) {
    use HybridNotice::*;
    let (label, color, fill) = match notice {
        Braking => ("끼어들기 감속", 0xFF4747, 0x260405),
        Approach => ("끼어들기 접근", 0xFFEB3B, 0x2C2602),
        Left | Right => ("조향보정중", 0x76FFC3, 0x032F26),
    };
    let color = Rgba::hex(color);
    let (pad, top, size, stroke) = if ui.is_c3() {
        (24.0, (ui.height() * 0.16 + 90.0).max(308.0), 88.0_f32, 5.0)
    } else {
        (8.0, 98.0, 23.0, 2.0)
    };
    let size = size.min((ui.width() * 0.5 - 4.0 * pad) / 6.5);
    let turn = matches!(notice, Left | Right);
    let arrow = if turn { size * 1.35 } else { 0.0 };
    let width = 2.0 * pad + arrow + size * if turn { 5.1 } else { 6.4 };
    let height = 1.24 * size + pad;
    if size < 16.0 || top + height > ui.height() {
        return;
    }
    let rect = Rect::new(ui.width() - pad - width, top, width, height);
    p.fill_rounded(rect, 0.23 * height, Rgba::hex(fill));
    p.stroke_rounded(rect, 0.23 * height, stroke, color);
    let mid = top + height * 0.5;
    if turn {
        let sign = if notice == Left { 1.0 } else { -1.0 };
        let at = |x: f32, y: f32| Point::new(rect.x + pad + size * (0.6 + sign * x), mid + size * y);
        let tip = at(-0.38, -0.23);
        let line = StrokeStyle::round(0.12 * size);
        p.stroke(&[at(0.32, 0.42), at(0.32, 0.03), at(0.25, -0.15), at(0.08, -0.23), tip], line, |_| color);
        p.stroke(&[at(-0.14, -0.47), tip, at(-0.14, 0.01)], line, |_| color);
    }
    ui.text(
        p,
        label,
        rect.x + (width + arrow) * 0.5,
        mid + size * 0.36,
        Look::text(size, color).centered().within(width - arrow - 2.0 * pad).plain(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::testing::{fonts, ui};
    use model::{Alert, Device, UiSnapshot};
    use scene::Scene;

    #[test]
    fn both_displays_clear_notices_on_alert_or_end_of_drive() {
        let fonts = fonts();
        for device in [Device::C3, Device::C4] {
            let shown = |snapshot: &UiSnapshot| {
                let mut scene = Scene::default();
                let ui = ui(snapshot, device, 1.0, &fonts);
                scene.begin(ui.whole_width(), ui.height(), Rgba::TRANSPARENT);
                draw(&ui, &mut Painter::new(&mut scene));
                scene.glyphs.len()
            };
            let mut now = UiSnapshot::default();
            now.drive.started = true;
            assert_eq!(shown(&now), 0);
            now.hybrid.noo = Some(NooState::Checking);
            let tag = shown(&now);
            assert!(tag > 0);
            for notice in
                [HybridNotice::Left, HybridNotice::Right, HybridNotice::Braking, HybridNotice::Approach]
            {
                now.hybrid.notice = Some(notice);
                assert!(shown(&now) > tag);
            }
            now.drive.alert = Some(Alert::default());
            assert_eq!(shown(&now), 0);
            now.drive.alert = None;
            now.drive.started = false;
            assert_eq!(shown(&now), 0);
        }
    }
}
