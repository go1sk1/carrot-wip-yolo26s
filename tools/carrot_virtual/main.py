"""Carrot Virtual Drive for Windows. Default mode is entirely local."""
from __future__ import annotations

from pathlib import Path
from queue import Empty, Queue
import argparse
import os
import sys
import threading
import time

from PySide6.QtCore import Qt, QThread, QTimer, Signal, QSize
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout,
    QFrame, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox, QPushButton, QSizePolicy,
    QSlider, QVBoxLayout, QWidget)
import demo
import bridge
import drive
import replay
from panels import (Camera, Graph, Radar, carrot_icon, fmt, clock, ORANGE, WHITE, MUTED, TEAL, BLUE, RED)

VERSION = "1.0.0"
STYLE = """
* {font-family:'Malgun Gothic'; color:#EDF4FA; font-size:13px; }
QWidget#window, QDialog, QMessageBox {background:#09111A}
QToolTip { background:#20313F; color:#F2F6FB; border:1px solid #457072; padding:6px; }
QLabel {background:transparent}
QFrame#card {background:#111C27; border:1px solid #243340; border-radius:12px;}
QPushButton, QComboBox, QLineEdit {
 background:#162432; border:1px solid #2C3D4A; border-radius:7px; padding:0 12px; min-height:32px;
}
QPushButton { font-weight:bold; }
QPushButton:hover, QComboBox:hover {background:#203645; border-color:#526676;}
QPushButton:pressed {background:#294459;}
QPushButton:disabled, QComboBox:disabled {color:#728492; background:#15202A;}
QPushButton#primary {background:#FF9C4A; color:#1F2020; border:1px solid #FF9C4A}
QPushButton#primary:hover {background:#FFAE6B;}
QPushButton#primary:disabled {color:#9DADBF; background:#243545; border-color:#243545}
QPushButton#on {border-color:#3D937F; color:#61E6C6; background:#122E2D;}
QComboBox {padding-right:22px;}
QComboBox::drop-down {border:0; width:20px;}
QComboBox QAbstractItemView {background:#172634; selection-background-color:#254B55; color:#E6F0F5; padding:3px;}
QSlider::groove:horizontal {height:4px; background:#394858; border-radius:2px;}
QSlider::sub-page:horizontal {background:#FF9C4A;}
QSlider::handle:horizontal {width:14px; background:#FF9C4A; border-radius:7px; margin:-5px 0;}
QCheckBox {spacing:6px; color:#D1E0EA;}
QCheckBox::indicator {width:15px; height:15px;}
"""


def label(s="", color=WHITE, size=13, bold=False):
    lab = QLabel(s)
    lab.setTextFormat(Qt.TextFormat.PlainText)
    lab.setStyleSheet(f"color:{color}; font-size:{size}px; font-weight:{'bold' if bold else 'normal'}")
    return lab


def button(s, handler, name="", tip=""):
    b = QPushButton(s)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    if name:
        b.setObjectName(name)
    b.clicked.connect(lambda checked=False: handler())
    if tip:
        b.setToolTip(tip)
    return b


def row(gap=8):
    lay = QHBoxLayout()
    lay.setSpacing(gap)
    lay.setContentsMargins(0,0,0,0)
    return lay


def card(horizontal=True, margins=(14, 11, 14, 11)):
    c = QFrame()
    c.setObjectName("card")
    lay = QHBoxLayout(c) if horizontal else QVBoxLayout(c)
    lay.setSpacing(7)
    lay.setContentsMargins(*margins)
    return c, lay


def expand(widget):
    widget.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return widget


def primary_folders():
    old = Path.home()/"Desktop"/"코덱스코딩관련"/"주행로그시뮬레이터"
    local = Path(os.environ.get("LOCALAPPDATA", Path.home()))/"CarrotCastReplay"
    return [old/"private-cache", old/"verification-private", local/"private-cache"]


def library():
    result = []
    seen = set()
    for root in primary_folders():
        if not root.exists():
            continue
        for p in drive.find_drives(root):
            k = (drive.digest(p), drive.digest(drive.log_for(p)))
            if k not in seen:
                seen.add(k)
                result.append(p)
    return result


class ConnectBox(QDialog):
    def __init__(self, parent, last):
        super().__init__(parent)
        self.setWindowTitle("시험 장비 연결")
        self.setMinimumWidth(545)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(25,22,25,20)
        lay.setSpacing(14)
        lay.addWidget(label("젯슨과 콤마 연결", WHITE, 20, True))
        lay.addWidget(label("PC  →  젯슨 (같은 네트워크)  →  콤마 (USB)", TEAL, 14, True))
        lay.addWidget(label("차량과 분리한 두 기기에 전원을 연결하세요. 두 기기 모두 소유자의\nSSH 키가 등록되어 있어야 합니다. 키 파일은 PC에서만 사용합니다.", MUTED))
        form = QFormLayout()
        form.setSpacing(11)
        lay.addLayout(form)
        self.host = QLineEdit(last.get("host", ""))
        self.host.setPlaceholderText("젯슨의 IPv4 주소")
        form.addRow("젯슨 주소", self.host)
        self.port = QComboBox()
        self.port.addItems(["22", "8022"])
        self.port.setCurrentText(str(last.get("port", 22)))
        form.addRow("콤마 SSH 포트", self.port)
        self.keys = {}
        for name, title, filename in (("jetkey","젯슨 키","carrot_jetson"), ("comkey","콤마 키","comma_c3x_log_research")):
            edit = QLineEdit(last.get(name, str(Path.home()/".ssh"/filename)))
            self.keys[name] = edit
            part = row()
            part.addWidget(edit)
            part.addWidget(button("찾기", lambda e=edit: self.pick(e)))
            form.addRow(title, part)
        self.mode = QComboBox()
        for title, value in (("USB 통신만", "link"), ("USB + YOLO26s · YOLOP", "yolo"), ("USB + YOLO + N16 부하 시험", "n16")):
            self.mode.addItem(title, value)
        self.mode.setCurrentIndex(max(0,self.mode.findData(last.get("mode"))))
        form.addRow("시험 항목", self.mode)
        lay.addWidget(label("오프로드 상태에서만 선택한 녹화 프레임을 전송합니다. 주행 서비스와 분리됩니다.\nYOLOP는 검증된 엔진이 있을 때만 실행됩니다. N16에는 단일 전방 영상을\n양쪽 입력에 복제합니다. N16 결과는 부하 측정에만 사용합니다.", MUTED, 12))
        self.agree = QCheckBox("차량 하네스 분리와 시험용 전원을 확인했습니다.")
        lay.addWidget(self.agree)
        btns = row()
        btns.addStretch()
        btns.addWidget(button("취소", self.reject))
        start = button("시험 연결", self.accept, "primary")
        start.setEnabled(False)
        self.agree.toggled.connect(start.setEnabled)
        btns.addWidget(start)
        lay.addLayout(btns)

    def pick(self, edit):
        path, _ = QFileDialog.getOpenFileName(self, "SSH 키 파일 선택", str(Path.home()/".ssh"))
        if path:
            edit.setText(path)

    def values(self):
        return dict(host=self.host.text().strip(), port=int(self.port.currentText()), mode=self.mode.currentData(),
                    **{k:v.text() for k,v in self.keys.items()})


class Loader(QThread):
    done = Signal(object, object)
    failure = Signal(str)
    catalog = Signal(object)

    def __init__(self, path, parent):
        super().__init__(parent)
        self.path = path

    def run(self):
        try:
            path = self.path
            if path is None or (isinstance(path, Path) and path.is_dir()):
                items = library() if path is None else drive.find_drives(path)
                self.catalog.emit(items)
                if not items and path is not None:
                    self.failure.emit("폴더에서 영상과 로그 쌍을 찾지 못했습니다. ZIP은 파일 열기로 선택하세요.")
                    return
                if not items:
                    path = "demo"
                else:
                    path = items[0]
            result = demo.demo() if path == "demo" else drive.load(path)
            replay.observations(result)
            self.done.emit(path, result)
        except Exception as exc:
            self.failure.emit("열기 실패  ·  "+(str(exc)[:110] if isinstance(exc, ValueError) else type(exc).__name__))


class Bench(QThread):
    status = Signal(str)
    verify = Signal(str, str, str)
    connected = Signal(str)
    reply = Signal(int, int, object)
    fail = Signal(str)

    def __init__(self, opt, parent):
        super().__init__(parent)
        self.opt = opt
        self.stop = threading.Event()
        self.approved = threading.Event()
        self.jobs = Queue(1)

    def confirm(self, user, host, fingerprint):
        self.approved.clear()
        self.verify.emit(user, host, fingerprint)
        for _ in range(600):
            if self.stop.is_set():
                return False
            if self.approved.wait(.1):
                return True
        return False

    def run(self):
        session = bridge.Connection(self.stop)
        try:
            what = session.connect(self.opt, self.confirm, self.status.emit)
            self.connected.emit(what)
            while not self.stop.is_set():
                session.check()
                try:
                    epoch, i, frame = self.jobs.get(timeout=.25)
                except Empty:
                    continue
                self.reply.emit(epoch, i, session.sample(frame))
        except Exception as exc:
            if not self.stop.is_set():
                self.fail.emit(bridge.reason(exc))
        finally:
            session.close()


class Window(QMainWindow):
    def __init__(self, path=None):
        super().__init__()
        self.setWindowTitle("캐롯 가상 주행   ·   "+VERSION)
        self.setWindowIcon(carrot_icon())
        self.setAcceptDrops(True)
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1336, screen.width()-24), min(862, screen.height()-48))
        self.setMinimumSize(985, 665)
        self.drive = self.sim = self.loader = self.bench = None
        self.playing = self.busy = self.linked = self.pending = self.closing = False
        self.epoch = 0
        self.i = 0
        self.last_opt, self.samples = {}, {}
        self.last_index = None
        self.bench_mode = ""
        self.last_time = 0.
        self.rate = 1.
        self.catalog = {}
        self.build()
        self.add_item("demo")
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.setInterval(15)
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        for key, fn in (("Space", self.toggle), ("Left", lambda:self.step(-1)), ("Right", lambda:self.step(1)),
                        ("Ctrl+O", self.open_file), ("Ctrl+S", self.export), ("Home", lambda:self.seek(0))):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(fn)
        self.load(path)

    def build(self):
        root = QWidget()
        root.setObjectName("window")
        self.setCentralWidget(root)
        v = QVBoxLayout(root)
        v.setContentsMargins(20, 12, 20, 12)
        v.setSpacing(10)
        head = row(10)
        icon = QLabel()
        icon.setPixmap(self.windowIcon().pixmap(QSize(39, 39)))
        head.addWidget(icon)
        head.addWidget(label("캐롯 가상 주행", WHITE, 21, True))
        self.offline = label("●  PC 모의", TEAL, 12, True)
        head.addWidget(self.offline)
        head.addStretch(1)
        self.files = QComboBox()
        self.files.setMinimumWidth(172)
        self.files.setMaximumWidth(265)
        self.files.setPlaceholderText("주행 구간 선택")
        self.files.activated.connect(self.pick_item)
        head.addWidget(self.files, 3)
        self.open_btn = button("파일 열기", self.open_file, tip="녹화 영상 또는 젯슨 이벤트 ZIP  ·  Ctrl+O")
        self.dir_btn = button("폴더", self.open_dir, tip="영상과 차량 로그가 들어 있는 폴더")
        self.export_btn = button("CSV 저장", self.export, tip="현재 조건의 전체 구간과 수신한 실측만 저장  ·  Ctrl+S")
        self.link_btn = button("기기 연결", self.connect_box, "on")
        for b in (self.open_btn, self.dir_btn, self.export_btn, self.link_btn):
            head.addWidget(b)
        v.addLayout(head)
        stage = row(12)
        self.video, self.radar = Camera(), Radar()
        stage.addWidget(self.video, 68)
        stage.addWidget(self.radar, 32)
        v.addLayout(stage, 5)
        bar, stats = card(margins=(16,8,16,9))
        self.stats = []
        for title in ("조향각", "실제 가속도", "앞차 거리", "상대 속도", "기록 조향 토크", "기록 목표 가속도"):
            block = QVBoxLayout()
            block.setSpacing(1)
            block.addWidget(label(title, MUTED, 12))
            value = label("—", WHITE, 17, True)
            self.stats.append(value)
            block.addWidget(value)
            stats.addLayout(block, 1)
        v.addWidget(bar)
        bench = row(12)
        profile, col = card(False)
        controls = row()
        controls.addWidget(label("모의 왕복 지연", WHITE, 13, True))
        self.ms = label("80 ms", ORANGE, 14, True)
        self.ms.setFixedWidth(61)
        controls.addWidget(self.ms)
        self.delay = QSlider(Qt.Orientation.Horizontal)
        self.delay.setRange(0, 350)
        self.delay.setValue(80)
        self.delay.setSingleStep(5)
        self.delay.valueChanged.connect(self.reset_profile)
        controls.addWidget(self.delay, 1)
        self.loss = QComboBox()
        for k, name in ((0,"누락 없음"),(20,"5% 누락"),(10,"10% 누락"),(5,"20% 누락")):
            self.loss.addItem(name,k)
        self.loss.setToolTip("매 N번째 프레임을 제외해 같은 조건을 반복합니다.")
        self.loss.currentIndexChanged.connect(self.reset_profile)
        controls.addWidget(self.loss)
        col.addLayout(controls)
        self.simstate = expand(label("응답 대기", TEAL, 14, True))
        self.siminfo = expand(label("유효 시간 200 ms 미만", MUTED, 12))
        self.siminfo.setToolTip("200ms가 지난 응답은 만료됩니다. 도착 건수와 누락 건수는 현재 시각까지의 누계입니다.")
        col.addWidget(self.simstate)
        col.addWidget(self.siminfo)
        bench.addWidget(profile, 52)
        metrics, m = card(False)
        mtop = row()
        self.measure = expand(label("기기 실측", WHITE, 14, True))
        mtop.addWidget(self.measure, 1)
        self.overlay = QCheckBox("인식 표시")
        self.overlay.setChecked(True)
        self.overlay.toggled.connect(self.refresh)
        mtop.addWidget(self.overlay)
        m.addLayout(mtop)
        self.health = [expand(label("", MUTED, 12)) for _ in range(3)]
        for item in self.health:
            m.addWidget(item)
        self.reset_health()
        bench.addWidget(metrics, 48)
        v.addLayout(bench)
        self.graph = Graph()
        self.graph.seek.connect(self.seek)
        v.addWidget(self.graph)
        transport = row(7)
        self.play_btn = button("▶  재생", self.toggle, "primary", "재생 또는 일시 정지  ·  Space")
        self.play_btn.setFixedWidth(108)
        transport.addWidget(self.play_btn)
        self.backward = button("‹", lambda:self.step(-1),tip="이전 프레임  ·  ←")
        self.forward = button("›", lambda:self.step(1),tip="다음 프레임  ·  →")
        for b in (self.backward, self.forward):
            b.setStyleSheet("font-size:19px;padding:0;")
            b.setFixedWidth(36)
            transport.addWidget(b)
        self.position = label("00:00.0    /    00:00.0", WHITE, 14, True)
        self.position.setMinimumWidth(150)
        transport.addWidget(self.position)
        self.speed = QComboBox()
        for rate in (.25, .5, 1., 1.5, 2.):
            self.speed.addItem(f"{rate:g}×",rate)
        self.speed.setCurrentIndex(2)
        self.speed.currentIndexChanged.connect(self.change_rate)
        transport.addWidget(self.speed)
        self.loop = QCheckBox("반복")
        transport.addWidget(self.loop)
        transport.addStretch()
        self.events = QComboBox()
        self.events.setMinimumWidth(165)
        self.events.setMaximumWidth(218)
        self.events.setPlaceholderText("주요 장면")
        self.events.activated.connect(self.jump_event)
        transport.addWidget(self.events, 2)
        self.next_event = button("다음 장면", self.next_marker)
        transport.addWidget(self.next_event)
        v.addLayout(transport)
        foot = row(14)
        self.msg = expand(label("", MUTED, 12))
        foot.addWidget(self.msg, 1)
        foot.addWidget(label("● 속도", TEAL, 11))
        foot.addWidget(label("● 방향지시등", BLUE, 11))
        foot.addWidget(label("● 제동·감속", RED, 11))
        foot.addWidget(label("차량 제어 꺼짐", ORANGE, 12, True))
        v.addLayout(foot)


    def set_status(self, value):
        self.msg.setText(value)
        self.msg.setToolTip(value)

    def enabled(self):
        use = bool(self.drive) and not self.busy
        for w in (self.play_btn, self.backward, self.forward, self.export_btn):
            w.setEnabled(use)
        for w in (self.files, self.open_btn, self.dir_btn):
            w.setEnabled(not self.busy and not self.bench)
        self.link_btn.setEnabled(use)
        self.next_event.setEnabled(use and bool(self.drive.events))
        self.events.setEnabled(use and bool(self.drive.events))

    def add_item(self, path):
        if path == "demo" and path not in self.catalog:
            self.catalog[path] = self.files.count()
            self.files.addItem("가상 예제   ·   우측 진입", "demo")
        if path not in self.catalog:
            title = "젯슨 이벤트" if path.suffix.lower() == ".zip" else "콤마"
            name = path.stem[-7:] if title != "콤마" else path.parent.name[-10:]
            if path.parent.name == "private-cache":
                name = "기본 영상"
            n = self.files.count()
            self.catalog[path] = n
            self.files.addItem(f"{n+1:02d}   {title}  ·  {name}", path)
            self.files.setItemData(n, str(path), Qt.ItemDataRole.ToolTipRole)
        return self.catalog[path]

    def pick_item(self, n):
        if n >= 0:
            self.load(self.files.itemData(n))

    def open_file(self):
        if self.busy or self.bench:
            return
        self.pause()
        base = Path("E:/젯슨주행데이터")
        path, _ = QFileDialog.getOpenFileName(self, "영상 또는 젯슨 이벤트", str(base if base.is_dir() else Path.home()),
                                          "주행 자료 (qcamera.ts qcamera.mp4 fcamera.hevc *.zip)")
        if path:
            self.load(Path(path))

    def open_dir(self):
        self.pause()
        folder = QFileDialog.getExistingDirectory(self, "주행 로그 폴더 선택", str(Path.home()))
        if folder:
            self.load(Path(folder))

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if not self.bench and not self.busy and len(urls) == 1 and urls[0].isLocalFile():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.load(Path(event.mimeData().urls()[0].toLocalFile()))

    def load(self, path):
        if self.busy or self.bench:
            return
        self.pause()
        self.busy = True
        self.video.loading = True
        self.video.update()
        self.enabled()
        self.set_status("주행 기록을 읽고 영상과 차량 시각을 대조하고 있습니다…")
        if self.loader is not None:
            if self.loader.isRunning():
                self.loader.finished.connect(self.loader.deleteLater)
            else:
                self.loader.deleteLater()
        self.loader = Loader(path, self)
        self.loader.catalog.connect(self.populate)
        self.loader.done.connect(self.loaded)
        self.loader.failure.connect(self.load_error)
        self.loader.start()

    def populate(self, files):
        for f in files:
            self.add_item(f)

    def load_error(self, error):
        self.busy = False
        self.video.loading = False
        self.video.update()
        self.set_status(error)
        if self.drive:
            self.files.setCurrentIndex(self.catalog[self.path])
        else:
            self.files.setCurrentIndex(-1)
        self.enabled()

    def loaded(self, path, result):
        self.files.setCurrentIndex(self.add_item(path))
        self.path, self.drive = path, result
        self.busy = False
        self.video.loading = False
        self.epoch += 1
        self.i = 0
        self.graph.drive = result
        self.events.clear()
        for i, title in result.events:
            self.events.addItem(clock(result.times[i])+"   "+title, i)
        self.events.setCurrentIndex(-1)
        self.events.setPlaceholderText(f"주요 장면  ·  {len(result.events)}개")
        self.set_status(f"{result.kind}    /    {len(result.frames):,}장    /    {result.timing}    /    {result.fingerprint[:12]}")
        self.reset_health()
        self.i = next((i for i,f in enumerate(result.frames[:6]) if f.get("car",{}).get("speed") is not None), 0)
        self.reset_profile()
        self.enabled()
        self.refresh()

    def reset_profile(self, *_):
        self.ms.setText(f"{self.delay.value()} ms")
        if self.drive:
            self.sim = replay.Simulation(self.drive, self.delay.value(), self.loss.currentData())
            self.sim_labels()

    def sim_labels(self, now=None):
        res = self.sim.result(self.i, now)
        j = res["index"]
        src = replay.signal(self.drive.frames[self.i])
        response = replay.signal(self.drive.frames[j]) if j is not None else "결과 없음"
        age = fmt(res["age"], 0, " ms")
        self.simstate.setStyleSheet("font-size:14px;font-weight:bold;color:"+ (TEAL if j is not None else ORANGE))
        self.simstate.setText(f"원본  {src}      →      수신  {response}   ·   {res['state']}")
        recv = self.drive.frames[j].get("ctl", {}) if j is not None else {}
        self.simstate.setToolTip("수신 시점의 과거 기록  ·  조향 토크 "+fmt(recv.get("torque") if recv.get("lateral") else None,3)
            +"   목표 가속도 "+fmt(recv.get("accel") if recv.get("longitudinal") else None,2," m/s²"))
        self.siminfo.setText(f"경과 {age}  /  200 ms 미만    ·    도착 {res['arrived']}    유효 도착 {res['accepted']}    누락 {res['dropped']}")

    def reset_health(self):
        self.samples, self.last_index, self.bench_mode = {}, None, ""
        self.measure.setText("기기 실측")
        self.health[0].setText("두 기기 없이 PC에서 바로 재생할 수 있습니다.")
        self.health[1].setText("USB 지연과 기기별 부하는 연결 후 실측합니다.")
        self.health[2].setText("모의 지연 설정은 실측값에 영향을 주지 않습니다.")

    def refresh(self, *_):
        if not self.drive:
            return
        f = self.drive.frames[self.i]
        self.radar.f = f
        self.radar.update()
        self.video.show_frame(f, self.samples.get(self.i, {}), self.overlay.isChecked())
        self.position.setText(clock(f["t"])+"   /   "+clock(self.drive.duration))
        self.graph.i = self.i
        self.graph.update()
        lead = f.get("radar", {}).get("lead") or {}
        ctl = f.get("ctl", {})
        a = f.get("car", {})
        stat = [fmt(a.get("angle"),1,"°"), fmt(a.get("accel"),2," m/s²"), fmt(lead.get("d"),1," m"),
                fmt(lead.get("dv"),1," m/s"), fmt(ctl.get("torque") if ctl.get("lateral") else None,3),
                fmt(ctl.get("accel") if ctl.get("longitudinal") else None,2," m/s²")]
        for value, field in zip(stat, self.stats):
            field.setText(value)
        self.sim_labels()
        if self.linked and not self.pending and self.last_index != self.i:
            self.bench.jobs.put_nowait((self.epoch, self.i, f))
            self.last_index = self.i
            self.pending = True

    def pause(self):
        self.playing = False
        self.play_btn.setText("▶  재생")
        if self.sim:
            self.sim_labels()

    def toggle(self):
        if not self.drive or self.busy:
            return
        if self.playing:
            self.pause()
            return
        if self.i == len(self.drive.frames)-1:
            self.goto(0)
        self.playing = True
        self.play_btn.setText("Ⅱ  일시 정지")
        self.anchor()

    def anchor(self):
        self.base_t = self.drive.times[self.i]
        self.last_time = time.perf_counter()

    def change_rate(self, *_):
        self.rate = self.speed.currentData()
        if self.playing:
            self.anchor()

    def tick(self):
        if self.closing:
            if not self.busy and not self.bench:
                self.close()
            return
        if not self.playing:
            return
        at = self.base_t+(time.perf_counter()-self.last_time)*self.rate
        if at >= self.drive.duration:
            if self.loop.isChecked():
                self.goto(0)
                return
            self.pause()
            at = self.drive.duration
        index = self.drive.at(at)
        if index != self.i:
            self.i = index
            self.refresh()
        self.sim_labels(at)

    def goto(self, i):
        if self.busy or not self.drive:
            return
        self.i = max(0, min(i, len(self.drive.frames)-1))
        self.anchor()
        self.refresh()

    def step(self, n):
        self.pause()
        self.goto(self.i+n)

    def seek(self, fraction):
        if self.drive:
            self.goto(self.drive.at(fraction*self.drive.duration))
            self.events.setCurrentIndex(-1)

    def jump_event(self, n):
        if n >= 0:
            self.pause()
            self.events.setCurrentIndex(n)
            self.goto(self.events.itemData(n))

    def next_marker(self):
        self.jump_event(next((j for j, (i, _) in enumerate(self.drive.events) if i > self.i), 0))

    def export(self):
        if self.busy or not self.drive:
            return
        self.pause()
        folder = Path.home()/"Documents"
        path, _ = QFileDialog.getSaveFileName(self, "모의 재생과 실측 결과 내보내기",
                                      str(folder/f"Carrot-{self.drive.fingerprint[:12]}-{self.delay.value()}ms.csv"),
                                      "CSV 문서 (*.csv)")
        if path:
            try:
                if Path(path).suffix.lower() != ".csv":
                    path += ".csv"
                replay.report(path, self.sim, self.samples, self.bench_mode)
                self.set_status("결과 저장 완료  ·  "+path)
            except OSError:
                self.set_status("저장할 수 없습니다. 파일이 열려 있거나 쓰기 권한이 없는지 확인하세요.")

    def connect_box(self):
        self.pause()
        if self.bench:
            self.disconnect()
            return
        dlg = ConnectBox(self, self.last_opt)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self.last_opt = dlg.values()
        self.epoch += 1
        self.bench = Bench(self.last_opt, self)
        self.bench.status.connect(self.set_status)
        self.bench.verify.connect(self.fingerprint)
        self.bench.connected.connect(self.hardware_ready)
        self.bench.fail.connect(self.set_status)
        self.bench.reply.connect(self.measured)
        self.bench.finished.connect(self.disconnected)
        self.link_btn.setText("연결 취소")
        self.enabled()
        self.bench.start()

    def fingerprint(self, user, host, fingerprint):
        worker = self.bench
        if not worker or worker.stop.is_set():
            return
        answer = QMessageBox.question(self, "등록되지 않은 기기 지문",
            f"{user} @ {host}\nSHA256:{fingerprint}\n\n기기의 SSH 호스트 지문과 일치할 때만 이번 연결을 허용하세요.\n이 지문을 확인했습니까?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if worker is self.bench:
            if answer == QMessageBox.StandardButton.Yes:
                worker.approved.set()
            else:
                self.disconnect()

    def hardware_ready(self, mode):
        if not self.bench or self.bench.stop.is_set():
            return
        self.reset_health()
        self.linked, self.bench_mode = True, mode
        self.offline.setText("●  기기 시험")
        self.link_btn.setText("연결 종료")
        self.set_status(mode+"   /   1회 최대 10분 · 미재생 90초 후 종료   /   차량 제어 차단")
        self.measure.setText(mode)
        for s in self.health:
            s.clear()
        self.refresh()

    def measured(self, epoch, index, data):
        if not self.linked or epoch != self.epoch:
            return
        self.pending = False
        self.samples[index] = data
        self.measure.setText(replay.summary(self.samples))
        self.measure.setToolTip(self.bench_mode+" · 콤마에서 잰 처리 포함 왕복 시간 · 프레임별 마지막 측정값")
        def state(info):
            return "   ".join(f"{label} {fmt(info[k],0,unit)}" for k, label, unit in
                (("cpu","CPU","%"),("gpu","GPU","%"),("ram","RAM","%"),("temp","최고","°C")) if k in info)
        self.health[0].setText(f"F {data['fid']}   ·   USB 응답 {data['usb_ms']:.1f} ms    처리 포함 {data['total_ms']:.1f} ms    PC {data['pc_ms']:.1f} ms")
        self.health[1].setText("젯슨    "+state(data["jetson"]))
        self.health[2].setText("콤마    "+state(data["comma"]))
        self.health[0].setToolTip("   ".join(f"{name} {data[k]:.1f} ms" for k, name in
                              (("yolo_ms","YOLO26s"),("road_ms","YOLOP"),("n16_ms","N16 부하")) if k in data))
        self.refresh()

    def disconnect(self):
        if self.bench:
            self.linked = False
            self.bench.stop.set()
            self.link_btn.setEnabled(False)
            self.set_status("시험 연결을 종료합니다.")

    def disconnected(self):
        self.bench.deleteLater()
        self.bench = None
        self.linked = self.pending = False
        self.offline.setText("●  PC 모의")
        self.link_btn.setText("기기 연결")
        if self.msg.text() == "시험 연결을 종료합니다.":
            self.set_status("시험 연결 종료  ·  실측값은 구간 변경 전까지 저장할 수 있습니다.")
        if self.samples:
            self.measure.setText("종료  ·  "+replay.summary(self.samples))
        self.enabled()

    def closeEvent(self, event):
        if self.bench or self.busy or (self.loader and self.loader.isRunning()):
            self.closing = True
            self.pause()
            self.disconnect()
            event.ignore()
            return
        super().closeEvent(event)


def application():
    app = QApplication.instance() or QApplication(sys.argv[:1])
    if app.platformName() == "offscreen" and os.name == "nt":
        from PySide6.QtGui import QFontDatabase
        for fname in ("malgun.ttf","malgunbd.ttf","segoeui.ttf","segoeuib.ttf","seguisym.ttf","consola.ttf"):
            QFontDatabase.addApplicationFont(str(Path(os.environ["WINDIR"])/"Fonts"/fname))
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    app.setApplicationName("캐롯 가상 주행")
    drive.init_schema()
    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("path", type=Path, nargs="?")
    parser.add_argument("--check", type=Path, help="Write local, anonymous replay smoke-test results to a new folder.")
    args = parser.parse_args()
    app = application()
    win = Window("demo" if args.demo else args.path.resolve() if args.path else None)
    if args.check:
        from verify_ui import verify
        verify(app, win, args.check)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
