"""Public tests use generated data only."""
import csv
import io
from pathlib import Path
import json
import tempfile
import unittest
import zipfile

import bridge
import demo
import drive
import replay


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.drive = demo.demo()
        replay.observations(cls.drive)

    def test_synthetic_route(self):
        d = self.drive
        self.assertEqual(d.at(1.5),30)
        self.assertEqual(d.at(500),319)
        self.assertEqual(d.at(-2),0)
        self.assertEqual(replay.signal(d.frames[100]), "진입 후보")
        self.assertEqual([title for _,title in d.events].count("진입 후보"),1)
        self.assertEqual(len(d.frames),320)
        self.assertIn("감속", [name for _,name in d.events])

    def test_strict_freshness(self):
        sim = replay.Simulation(self.drive, 200)
        self.assertEqual(sim.result(3)["state"],"대기")
        self.assertEqual(sim.result(4)["state"],"만료")
        self.assertIsNone(sim.result(4)["index"])
        self.assertEqual(sim.result(4)["accepted"],0)
        sim = replay.Simulation(self.drive,199)
        self.assertEqual(sim.result(3,.199)["index"],0)
        self.assertEqual(sim.result(4)["state"],"만료")
        self.assertEqual(sim.result(5,.2499999)["index"],1)

    def test_zero_delay_and_backward_seek(self):
        sim = replay.Simulation(self.drive,0)
        for i in (100,299,5,0,319,0,100):
            self.assertEqual(sim.result(i)["index"], i)
            self.assertEqual(sim.result(i)["accepted"], i+1)

    def test_drops_are_reproducible(self):
        sim = replay.Simulation(self.drive,0,10)
        self.assertEqual(sim.result(9)["index"],8)
        self.assertEqual(sim.result(99)["dropped"],10)
        self.assertEqual(sim.result(99)["accepted"],90)
        self.assertEqual(sim.result(10)["index"],10)
        with self.assertRaises(ValueError):
            replay.Simulation(self.drive,-10,0)

    def test_no_future_or_invalid_car(self):
        t = 1_000_000_000
        ix = [(i,t+i*50_000_000,i) for i in range(6)]
        frames = drive.synchronize(ix, dict(carState=[(t+1, {"car":{"speed": 11}}),
                      (t+100_000_000,{}),(t+150_000_000, {"car":{"speed": 15}})]))
        self.assertNotIn("car",frames[0])
        self.assertEqual(frames[1]["car"]["speed"],11)
        self.assertNotIn("car",frames[2])
        self.assertEqual(frames[3]["car"]["speed"],15)
        self.assertNotIn("car",frames[5])

    def test_irregular_timeline(self):
        d=drive.Drive("event",[dict(t=t,fid=i) for i,t in enumerate((0,.24,.37,.56))],"x","EOF")
        sim=replay.Simulation(d,80,0)
        self.assertEqual(sim.result(1)["state"],"만료")
        self.assertEqual(sim.result(1,.33)["index"],1)
        self.assertEqual(sim.result(2)["index"],1)
        self.assertEqual(sim.result(3)["index"],2)

    def test_valid_timestamp_and_box(self):
        with self.assertRaises(ValueError):
            drive.Drive("a",[dict(t=0),dict(t=0)],"x","t")
        self.assertIsNone(drive.number(float("nan")))
        self.assertIsNone(drive.number(True))
        for bad in ((-1,0,20,30), (1,2,90,50), (10,0,5,30), (1,1,10,float("nan"))):
            self.assertFalse(drive.boxes([dict(box=list(bad),confidence=.5)],50,50))

    def test_local_network_only(self):
        self.assertEqual(bridge.trusted_address(" 192.168.1.20 "), "192.168.1.20")
        for bad in ("8.8.8.8", "127.0.0.1", "host", "::1", "192.168.1.1 -p 22"):
            with self.assertRaises(ValueError):
                bridge.trusted_address(bad)

    def test_csv_private_and_sparse(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"result.csv"
            m = dict(usb_ms=12.5, total_ms=28., jetson={"cpu":50}, comma={}, secret="redacted", boxes=[])
            replay.report(path,replay.Simulation(self.drive,80),{1:m},"link")
            with path.open(encoding="utf-8-sig",newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),320)
            self.assertEqual(rows[0]["usb_ms"],"")
            self.assertEqual(rows[1]["usb_ms"],"12.5")
            self.assertEqual(rows[1]["jet_cpu_pct"],"50")
            self.assertEqual(rows[1]["bench_boxes"],"0")
            self.assertNotIn("redacted",path.read_text("utf8"))
            self.assertFalse(any(None in r for r in rows))

    def test_zip_in_memory_no_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"event.zip"
            rows = []
            with zipfile.ZipFile(path, "w") as z:
                for i in range(4):
                    name = f"images/{i}.jpg"
                    z.writestr(name,self.drive.frames[i]["jpeg"])
                    rows.append(json.dumps(dict(width=800,height=448,source_timestamp_eof_ns=500_000_000+i*50_000_000,
                        received_elapsed_s=1.,image=name,source_frame_id=i,context={
                            "carState":dict(received_age_ms=300,value={"vEgo":12})})))
                z.writestr("observations.jsonl","\n".join(rows))
                z.writestr("../outside","bad")
            d = drive.event_zip(path)
            self.assertEqual(d.times,[0,.05,.1,.15])
            self.assertNotIn("car",d.frames[0])
            self.assertEqual(list(Path(tmp).iterdir()),[path])

    def test_zip_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"empty.zip"
            with zipfile.ZipFile(p,"w") as z:
                z.writestr("not-a-replay","")
            with self.assertRaises(ValueError):
                drive.event_zip(p)

    def test_radar_candidate_requires_evidence(self):
        a = dict(d=23, y=-2.2, radar=True, id=4)
        b = {**a,"y":-1.65}
        self.assertTrue(replay.crossing(a,b))
        for change in (dict(id=6),dict(radar=False),dict(y=1),dict(d=19,y=-2.2),dict(d=90)):
            self.assertFalse(replay.crossing(a,{**b,**change}))

    def test_latency_percentile(self):
        data = {n:dict(total_ms=n) for n in range(1,101)}
        self.assertIn("95.0 ms",replay.summary(data))
        self.assertIn("50.5 ms",replay.summary(data))


if __name__ == "__main__":
    unittest.main()
