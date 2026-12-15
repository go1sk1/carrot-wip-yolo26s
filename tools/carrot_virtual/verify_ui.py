"""Opt-in local validation. No network, no writes to a replay source."""
import csv
import json
from pathlib import Path
import traceback

from PySide6.QtCore import QTimer
import replay


def verify(app, win, folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=False)
    records = {"control":False}
    timers = []

    def fail():
        (folder/"failure.txt").write_text(traceback.format_exc(), "utf8")
        app.exit(2)

    def later(ms, fn):
        def guarded():
            try:
                fn()
            except Exception:
                fail()
        timers.append(guarded)
        QTimer.singleShot(ms, guarded)

    def require(ok, what):
        if not ok:
            raise AssertionError(what)
        records[what] = True

    def loaded():
        if win.busy:
            later(150, loaded)
            return
        require(win.drive is not None, win.msg.text() if not win.drive else "loaded")
        import paramiko
        import device
        from main import ConnectBox
        box = ConnectBox(win,{})
        require(box.values()["mode"] == "link" and not box.agree.isChecked(), "link_opt_in")
        box.deleteLater()
        require(Path(device.__file__).with_name("device.py").is_file(), "worker_available")
        require(hasattr(paramiko, "SSHClient"), "ssh_client")
        require(win.files.currentData() == win.path, "selected_file")
        records.update(frames=len(win.drive.frames), duration=win.drive.duration,
                       kind=win.drive.kind, choices=win.files.count(), events=win.events.count())
        require(not win.video.image.isNull(), "decoded")
        win.play_btn.click()
        later(350, progress)

    def progress():
        win.play_btn.click()
        require(win.i > 0 and not win.playing, "played_and_paused")
        win.seek(.5)
        idx = win.i
        win.backward.click()
        require(win.i == idx-1, "previous")
        win.forward.click()
        require(win.i == idx, "next")
        if win.events.count():
            win.next_event.click()
            require(win.i == win.events.currentData(), "event_jump")
        win.seek(.42)
        win.delay.setValue(200)
        require(win.sim.result(win.i)["index"] is None, "expired")
        win.delay.setValue(80)
        win.loss.setCurrentIndex(3)
        require(win.sim.result(win.i)["dropped"] == (win.i+1)//5, "drop")
        win.overlay.click()
        win.overlay.click()
        win.resize(1280, 820)
        later(100, grab)

    def grab():
        require(win.grab().save(str(folder/"screen.png")), "screen")
        win.resize(1000, 675)
        later(90, small)

    def small():
        win.grab().save(str(folder/"small.png"))
        win.loop.setChecked(True)
        win.goto(len(win.drive.frames)-2)
        win.toggle()
        win.last_time -= win.drive.duration+1
        win.tick()
        require(win.i == 0 and win.playing, "loop")
        win.pause()
        win.seek(.5)
        replay.report(folder/"result.csv", win.sim, {}, "")
        with (folder/"result.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        require(len(rows) == len(win.drive.frames)+1 and all(len(r) == len(rows[0]) for r in rows), "csv")
        require(win.bench is None, "no_device")
        (folder/"check.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), "utf8")
        app.exit(0)
    later(130, loaded)
