//! 주행 중에만 그리는 하이브리드 안내. 만료되거나 경고가 오면 잔상 없이 지운다.
use model::{HybridNotice, NooState};
use scene::{Painter, Point, Rect, Rgba};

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
    let (label, accent) = match notice {
        HybridNotice::Under => ("자동보정중 - 회전률 추가", 0x70E1CD),
        HybridNotice::Over => ("자동보정중 - 회전률 감소", 0xD5B6FF),
    };
    let color = Rgba::hex(accent);
    let (pad, top, size, stroke) = if ui.is_c3() {
        (24.0, (ui.height() * 0.16 + 90.0).max(308.0), 56.0_f32, 4.0)
    } else {
        (8.0, 116.0, 18.0, 2.0)
    };
    // On C4 the last 80 px carry the speed limit, driver icon and turn arrow.
    let (right, left) = if ui.is_c3() { (pad, ui.width() * 0.5) } else { (80.0, 156.0) };
    let size = size.min((ui.width() - left - right - 2.0 * pad) / 12.2);
    let width = 2.0 * pad + 12.2 * size;
    let height = 2.40 * size + pad;
    if size < 14.0 || top + height > ui.height() {
        return;
    }
    let rect = Rect::new(ui.width() - right - width, top, width, height);
    p.fill_rounded(rect, 0.16 * height, Rgba::hex(0x102A3B));
    p.stroke_rounded(rect, 0.16 * height, stroke, color);
    let cx = rect.x + width * 0.5;
    ui.text(
        p,
        if ui.now.hybrid.control_target {
            "v5 조향목표 반영"
        } else {
            "모의 계산 · 조향 미반영"
        },
        cx,
        top + pad * 0.5 + size * 0.88,
        Look::text(size * 0.90, Rgba::hex(0xFFFFFF)).centered().within(width - 2.0 * pad).plain(),
    );
    ui.text(
        p,
        label,
        cx,
        top + pad * 0.5 + size * 2.04,
        Look::text(size, color).centered().within(width - 2.0 * pad).plain(),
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
            for notice in [HybridNotice::Under, HybridNotice::Over] {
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
