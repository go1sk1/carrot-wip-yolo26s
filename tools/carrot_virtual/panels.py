from __future__ import annotations
import base64
import math

from PySide6.QtCore import Qt, QPointF, QRectF, Signal
from PySide6.QtGui import (QColor, QFont, QImage, QPainter, QPainterPath, QPen, QLinearGradient, QPixmap, QIcon)
from PySide6.QtWidgets import QWidget, QSizePolicy

import drive
import replay

ORANGE = "#FF9C4A"
TEAL = "#54DFC2"
MUTED = "#A5B6C8"
WHITE = "#F2F6FB"
BLUE = "#7DADFF"
RED = "#FF9989"
DARK = "#111C27"
LINE = "#273846"
FONT = "Malgun Gothic"
C = QColor
LEFT = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
CENTER = Qt.AlignmentFlag.AlignCenter
NONE = Qt.PenStyle.NoPen


def text(p, x, y, w, h, s, size=13, color=WHITE, bold=False, align=LEFT, font=FONT):
    f = QFont(font)
    f.setPixelSize(size)
    if bold:
        f.setWeight(QFont.Weight.Bold)
    p.setFont(f)
    p.setPen(C(color))
    p.drawText(QRectF(x, y, max(1, w), max(1, h)), align, str(s))


def rect(p, x, y, w, h, fill, r=7):
    p.setPen(NONE)
    p.setBrush(C(fill))
    p.drawRoundedRect(QRectF(x, y, w, h), r, r)


def line(p, x1, y1, x2, y2, color=LINE, width=1):
    p.setPen(QPen(C(color), width))
    p.drawLine(QPointF(x1, y1), QPointF(x2, y2))


def carrot_icon():
    im = QPixmap(128, 128)
    im.fill(Qt.GlobalColor.transparent)
    p = QPainter(im)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    rect(p, 0, 0, 128, 128, "#1C2D39", 30)
    p.translate(64, 64)
    p.rotate(28)
    for a in (-37, 0, 37):
        p.save()
        p.translate(0, -20)
        p.rotate(a)
        rect(p, -6, -33, 12, 35, TEAL, 6)
        p.restore()
    path = QPainterPath(QPointF(-26, -10))
    path.cubicTo(-26, -25, 26, -25, 26, -10)
    path.cubicTo(25, 10, 8, 51, 0, 51)
    path.cubicTo(-8, 51, -25, 10, -26, -10)
    p.fillPath(path, C(ORANGE))
    rect(p, -28, -3, 20, 4, "#B95629", 2)
    rect(p, 6, 11, 17, 4, "#B95629", 2)
    p.end()
    return QIcon(im)


def fmt(value, places=1, suffix=""):
    return "—" if value is None else f"{value:z.{places}f}"+suffix


def clock(seconds):
    m, s = divmod(round(seconds*10), 600)
    return f"{m:02d}:{s//10:02d}.{s%10}"


def time_label(t):
    return f"{int(t)//60:02d}:{int(t)%60:02d}"


def begin(widget):
    p = QPainter(widget)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    return p


class Camera(QWidget):
    def __init__(self):
        super().__init__()
        self.frame = {}
        self.image = QImage()
        self.actual = False
        self.loading = True
        self.boxes, self.overlays = [], []
        self.setMinimumSize(350, 210)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def show_frame(self, f, sample, overlay):
        self.frame = f
        self.actual = "boxes" in sample
        self.image = QImage.fromData(f["jpeg"]) if f else QImage()
        w, h = self.image.width(), self.image.height()
        self.boxes = drive.boxes(sample["boxes"], w, h) if self.actual else f.get("boxes", [])
        self.overlays = []
        masks = sample.get("masks", []) if self.actual else f.get("masks", [])
        if overlay and masks:
            for raw, col, alpha in zip(masks, (TEAL, "#FFE085"), (60, 190)):
                if self.actual:
                    raw = base64.b64decode(raw)
                img = QImage.fromData(raw).convertToFormat(QImage.Format.Format_Grayscale8)
                if img.isNull():
                    continue
                img.reinterpretAsFormat(QImage.Format.Format_Indexed8)
                img.setColorTable([C(col).rgba() & 0xFFFFFF | (alpha if i >= 100 else 0) << 24 for i in range(256)])
                self.overlays.append(img)
        if not overlay:
            self.boxes = []
        self.update()

    def paintEvent(self, event):
        p = begin(self)
        w, h = self.width(), self.height()
        rect(p, 0, 0, w, h, "#080F16", 13)
        if self.image.isNull():
            title = "영상과 차량 기록을 맞추는 중…" if self.loading else "주행 기록을 선택하세요"
            text(p, 0, h/2-35, w, 32, title, 20, WHITE, True, CENTER)
            text(p, 0, h/2+4, w, 32, "qcamera.ts  +  rlog.zst     /     젯슨 이벤트 ZIP", 14, MUTED, False, CENTER)
            p.end()
            return
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(0, 0, w, h), 13, 13)
        p.setClipPath(clip)
        scale = min(w/self.image.width(), h/self.image.height())
        iw, ih = self.image.width()*scale, self.image.height()*scale
        x, y = (w-iw)/2, (h-ih)/2
        dest = QRectF(x, y, iw, ih)
        p.drawImage(dest, self.image)
        for img in self.overlays:
            p.drawImage(dest, img)
        for box in self.boxes:
            x1, y1, x2, y2 = box["box"]
            color = ORANGE if box["label"] == "person" else TEAL
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(C(color), 1.8))
            px, py = x+x1*scale, y+y1*scale
            p.drawRoundedRect(QRectF(px, py, (x2-x1)*scale, (y2-y1)*scale), 3, 3)
            if (x2-x1)*scale > 35:
                rect(p, px, max(0, py-19), 43, 18, color, 3)
                text(p, px, max(0, py-19), 43, 18, f"{box['confidence']*100:.0f}%", 11, DARK, True, CENTER)
        shade = QLinearGradient(0, h-88, 0, h)
        shade.setColorAt(0, C("#0007111A"))
        shade.setColorAt(1, C("#E607111A"))
        p.fillRect(QRectF(0, h-88, w, 88), shade)
        rect(p, 15, 15, 131, 29, "#DC101B28", 6)
        text(p, 15, 15, 131, 29, "가상 주행   /   예제" if self.frame.get("demo") else "가상 주행   /   녹화", 12, WHITE, True, CENTER)
        if self.actual or "boxes" in self.frame:
            rect(p, w-145, 15, 130, 29, "#DC101B28", 6)
            text(p, w-145, 15, 130, 29, "젯슨 재추론" if self.actual else "저장된 인식 결과", 12, TEAL, True, CENTER)
        a = self.frame.get("car", {})
        speed = a.get("speed")
        text(p, 19, h-67, 108, 60, fmt(speed*3.6 if speed is not None else None, 0), 43, WHITE, True, LEFT, "Segoe UI")
        text(p, 107 if speed is not None and speed*3.6 >= 99.5 else 81, h-44, 45, 24, "km/h", 14, WHITE)
        for i, key in enumerate(("left", "right")):
            if a.get(key):
                text(p, w/2-68+i*98, h-58, 35, 44, ("◀", "▶")[i], 22, TEAL, True, CENTER)
        state = "브레이크" if a.get("brake") else "가속 페달" if a.get("gas") else "제동등" if a.get("lights") else ""
        text(p, w-178, h-55, 158, 22, state, 14, ORANGE, True, RIGHT)
        text(p, w-178, h-34, 158, 21, f"F {self.frame['fid']}", 13, WHITE, True, RIGHT, "Consolas")
        p.end()


def vehicle(p, x, y, w, h, body, ego=False):
    rect(p, x-w*.5, y-h*.5, w, h, body, min(w*.25, 6))
    rect(p, x-w*.36, y-h*.26, w*.72, h*.24, "#203849", 2)
    rect(p, x-w*.34, y+h*.16, w*.68, h*.14, "#234255", 2)
    if ego:
        for d in (-1, 1):
            rect(p, x+d*w*.33-2, y+h*.36, 4, 2, "#FFF0CE", 1)


class Radar(QWidget):
    def __init__(self):
        super().__init__()
        self.f = {}
        self.setMinimumSize(263, 190)

    def paintEvent(self, event):
        p = begin(self)
        w, h = self.width(), self.height()
        rect(p, 0, 0, w, h, DARK, 13)
        f = self.f
        lead = f.get("radar", {}).get("lead")
        rows = f.get("tracks", f.get("radar", {}).get("neighbors", []))
        text(p, 17, 10, w-40, 26, "주변 차량", 15, WHITE, True)
        text(p, 12, 10, w-28, 26, "기록 기준", 12, MUTED, False, RIGHT)
        line(p, 0, 45, w, 45)
        left, top, bottom = 43, 56, h-34
        cx = left+(w-left-15)/2
        sx = min((w-left-15)/12.5, 32)
        # Reserve room around the ego marker at parking speeds.
        clearance = min(43, (bottom-top)*.24)
        sy = (bottom-top-clearance)/74

        def pt(dist, lateral):
            y = bottom-dist*sy-clearance*min(1.,max(0.,dist/6))
            return QPointF(cx-lateral*sx, y)

        p.save()
        p.setClipRect(QRectF(left, top-6, w-left-4, bottom-top+34))
        for x in (-5.4, -1.8, 1.8, 5.4):
            pen = QPen(C("#2D4353"), 1.1, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawLine(pt(0, x), pt(74, x))
        for d in (10, 30, 50, 70):
            line(p, left, pt(d, 0).y(), w-12, pt(d, 0).y(), "#233745")
        for ln in f.get("lines", []):
            for a, b in zip(ln, ln[1:]):
                p.setPen(QPen(C("#536E83"), 2))
                p.drawLine(pt(a[0], -a[1]), pt(b[0], -b[1]))
        curve = f.get("path", [])
        if len(curve) >= 2:
            route = QPainterPath(pt(curve[0][0], -curve[0][1]))
            for dist, y in curve[1:]:
                route.lineTo(pt(dist, -y))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(C("#446BD2C0"), sx*1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            p.drawPath(route)
        for a in reversed(rows):
            if not 1 < a["d"] <= 74 or abs(a["y"]) > 6:
                continue
            if lead and abs(a["d"]-lead["d"]) < 2 and abs(a["y"]-lead["y"]) < 1:
                continue
            pos = pt(a["d"], a["y"])
            vehicle(p, pos.x(), min(pos.y(), bottom-29) if abs(a["y"]) < 1.1 else pos.y(), 13, max(12, min(21, sy*5.6)), "#89A6C0" if a["radar"] else "#546D84")
        if lead and 0 < lead["d"] <= 74:
            pos = pt(lead["d"], lead["y"])
            pos.setY(min(pos.y(), bottom-33))
            vehicle(p, pos.x(), pos.y(), 18, max(15, min(26, sy*6)), TEAL)
            tx = min(w-70, max(left, pos.x()-31))
            ty = max(top-3, pos.y()-39)
            rect(p, tx, ty, 62, 21, "#D6091F25", 6)
            text(p, tx, ty, 62, 21, f"{lead['d']:.1f} m", 12, TEAL, True, CENTER)
        vehicle(p, cx, bottom, 22, 34, ORANGE, True)
        p.restore()
        for d in (10, 30, 50, 70):
            text(p, 7, pt(d, 0).y()-9, 31, 18, str(d)+"m", 11, MUTED, False, RIGHT, "Segoe UI")
        if not ("tracks" in f or "radar" in f):
            text(p, 0, h/2-20, w, 40, "레이더 기록 없음", 13, MUTED, False, CENTER)
        p.end()


class Graph(QWidget):
    seek = Signal(float)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(68)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.drive, self.i = None, 0
        self.setToolTip("속도 그래프를 클릭하거나 드래그하면 해당 시점으로 이동합니다.")

    def mousePressEvent(self, event):
        if self.drive:
            self.seek.emit(max(0., min(1., (event.position().x()-9)/max(1, self.width()-18))))

    mouseMoveEvent = mousePressEvent

    def paintEvent(self, event):
        p = begin(self)
        w, h = self.width(), self.height()
        rect(p, 0, 0, w, h, "#0E1923", 9)
        d = self.drive
        if not d:
            p.end()
            return
        def x(t):
            return 9+(w-18)*t/d.duration
        speeds = [f.get("car", {}).get("speed") for f in d.frames]
        maximum = max([s for s in speeds if s is not None]+[8])*1.1
        for n in range(7):
            t = n*d.duration/6
            line(p, x(t), 8, x(t), 48, "#233442")
            text(p, min(w-50, max(0, x(t)-25)), 47, 50, 18, time_label(round(t)) if d.duration>7 else f"{t:.1f}s",
                 11, MUTED, False, CENTER, "Segoe UI")
        items = QPainterPath()
        prev = False
        for t, s in zip(d.times, speeds):
            if s is not None:
                (items.lineTo if prev else items.moveTo)(x(t), 44-34*max(0, s)/maximum)
            prev = s is not None
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(C(TEAL), 1.8))
        p.drawPath(items)
        for j, label in d.events:
            c = RED if label in ("브레이크", "감속") else BLUE if label=="방향지시등" else ORANGE
            rect(p, x(d.times[j])-1.5, 6, 3, 7, c, 1.5)
        px = x(d.times[self.i])
        line(p, px, 4, px, 46, ORANGE, 2)
        rect(p, px-4, 39, 8, 8, ORANGE, 4)
        p.end()
