from pathlib import Path
import gzip
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch

from . import drive_recording as rec
from .wire import dumps


def link(gear='drive', **extra):
  return dict(connected=True, updated=10., session='a'*32, roundtrip_ms=2.,
              application={'vehicle': {'fresh': True, 'age_ms': 2., 'gear': gear, 'speed_kph': 30., 'aEgo': -.2}}, **extra)


class RecordingTest(unittest.TestCase):
  def setUp(self):
    work = tempfile.TemporaryDirectory()
    self.addCleanup(work.cleanup)
    self.root = Path(work.name)
    self.runtime = self.root / 'runtime'
    self.runtime.mkdir()
    self.recorder = rec.Recorder(self.root / 'records', self.runtime)

  def timing(self):
    video = {'session': 'a' * 32, 'received': 9.972, 'sent': 87.029, 'reply_ns': 87_031_000_000,
                 'frame': {'frame': 80, 'capture_ns': 87_000_000_000, 'jpeg': 'not-saved'}}
    road = {'session': 'a' * 32, 'received': 9.984, 'reply_ns': 87_040_000_000,
                'road_video': {'frame': 80, 'capture_ns': 87_000_001_000, 'jpeg': 'not-saved'}}
    page = {'session': 'a' * 32, 'updated': 9.93, 'values': [int('aaaaaaaa', 16), 30, 3150,
                [79, 3110, 61, 2, 152], [78, 3050, 60, 2, 152], None, None]}
    for name, data in (('video', video), ('road-video', road), ('screen-timing', page)):
      (self.runtime / (name + '.json')).write_bytes(dumps(data))
    return video, road, page

  def test_local_camera_sample_does_not_copy_pixels_or_mix_clocks(self):
    video, road, page = self.timing()
    current = {'frame': 80, 'source_ns': 87_000_000_000, 'road_view': {'frame': 80, 'capture_ns': 87_000_001_000}}
    observer = {'state': 'observing', 'updated': 10., 'current': current}
    active = link(reconnects=7, wide_video={'frames': 71, 'gaps_90ms': 2, 'invalid_field': 'not-saved'})
    self.recorder.tick(active, observer, 10.01)
    raw = self.recorder.active.read_bytes()
    row = json.loads(raw)
    self.assertNotIn(b'not-saved', raw)
    self.assertNotIn(b'aaaaaaaa', raw)
    meta = row['camera_timing']
    self.assertEqual(meta['wide'], {'frame': 80, 'capture_ns': 87_000_000_000, 'sent': 87.029, 'reply_ns': 87_031_000_000, 'received': 9.972, 'result_at': 10.})
    self.assertEqual(meta['road']['result_at'], 10.)
    self.assertNotIn('sent', meta['road'])
    self.assertEqual(meta['page']['wide'][0], 79)
    self.assertEqual(meta['wide_video'], {'frames': 71, 'gaps_90ms': 2})
    self.assertEqual(meta['reconnects'], 7)
    current['road_view']['capture_ns'] += 1
    self.assertNotIn('result_at', rec.camera_timing(active, observer, 10.01, video, road, page)['road'])
    current['frame'] -= 1
    self.assertNotIn('result_at', rec.camera_timing(active, observer, 10.01, video, road, page)['wide'])
    self.assertIsNone(rec.camera_timing(dict(active, session='b' * 32), observer, 10.01, video, road, page))
    self.assertIsNone(rec.camera_timing(dict(active, updated=11.), observer, 11.01, video, road, page))

  def test_camera_timing_error_does_not_remove_a_drive_row(self):
    with patch.object(rec, 'camera_timing', side_effect=ValueError()):
      self.recorder.tick(link(), {}, 10.01)
    row = json.loads(self.recorder.active.read_bytes())
    self.assertNotIn('camera_timing', row)
    self.assertEqual(row['gear'], 'drive')

  def test_drive_then_real_p_saves_verified_record_and_progress(self):
    recorder = self.recorder
    recorder.tick(link(), {}, 10.01)
    self.assertTrue(recorder.active.is_file())
    self.assertFalse(list(recorder.root.glob('drive-*')))
    frozen = recorder.tick(link('park'), {}, 10.01)
    self.assertIsNotNone(frozen)
    states = []
    report = recorder.report
    def capture(state, percent=0, **extra):
      states.append((state, int(percent)))
      report(state, percent, **extra)
    with patch.object(recorder, 'report', side_effect=capture):
      info = recorder.finalize(frozen)
    saved = gzip.decompress((recorder.root / info['file']).read_bytes())
    self.assertEqual(hashlib.sha256(saved).hexdigest(), info['sha256'])
    rows = [json.loads(row) for row in saved.splitlines()]
    self.assertEqual([row['gear'] for row in rows], ['drive'])
    self.assertEqual(info['samples'], 1)
    self.assertFalse(frozen.exists())
    self.assertEqual(states[0], ('saving', 0))
    self.assertIn(('saving', 100), states)
    self.assertEqual(states[-1], ('complete', 100))
    self.assertEqual([s[1] for s in states], sorted(s[1] for s in states))
    self.assertIsNone(recorder.tick(link('park'), {}, 10.01))

  def test_stale_disconnected_or_offroad_boolean_never_means_p(self):
    self.recorder.tick(link(), {}, 10.01)
    for value in [link('park'), dict(link('park'), connected=False),
                  {'parked': True, 'connected': True, 'updated': 10.}]:
      now = 11. if value == link('park') else 10.01
      self.assertIsNone(self.recorder.tick(value, {}, now))
    self.assertTrue(self.recorder.active.exists())
    self.assertFalse(list(self.recorder.root.glob('pending-*')))

  def test_preview_and_wrong_session_detection_are_not_driving_samples(self):
    observer = {'state': 'observing', 'updated': 10., 'current': {'source_ns': 100, 'tracks': [{'id': 1}]}}
    self.assertIsNone(rec.snapshot(link(), observer, 10.01, {'session': 'b'*32})['detection'])
    self.assertIsNotNone(rec.snapshot(link(), observer, 10.01, {'session': 'a'*32})['detection'])
    observer['state'] = 'preview_observing'
    self.assertIsNone(rec.snapshot(link(), observer, 10.01, {'session': 'a'*32})['detection'])

  def test_lane_hold_records_separate_fresh_views_only(self):
    value = link(driving_model='model')
    image = dict(session=value['session'], driving_model='model', received=9.97, elapsed_ms=7., frame=15, detections=[{'kind': 2}])
    wide = dict(image, display_only=True, source_ns=10000, n16_ms=41., display=[{'estimated': True}])
    road = dict(image, frame=13, capture_ns=8000)
    cpu = dict(road, frame=14, capture_ns=9000, cpu=True)
    observer = dict(state='lane_unavailable', wide_display=wide, road_display=road, updated=9.99)
    row = rec.snapshot(value, observer, 10.01, cpu=cpu)
    self.assertIsNone(row['detection'])
    self.assertEqual(row['wide_display']['frame'], 15)
    self.assertNotIn('display', row['wide_display'])
    self.assertEqual(row['road_display']['frame'], 14)
    self.assertEqual(rec.snapshot(value, observer, 10.01)['road_display']['frame'], 13)
    for item in (dict(observer, state='n16_timing'), dict(observer, wide_display=dict(wide, session='b')),
                 dict(observer, wide_display=dict(wide, driving_model='wrong')), dict(observer, wide_display=dict(wide, received=9.8))):
      self.assertNotIn('wide_display', rec.snapshot(value, item, 10.01))

  def test_fresh_recovery_totals_are_diagnostics_only(self):
    counts = dict(n16_recovery=9, recovery_after_camera_stale=7, recovery_after_mailbox_seq_gap=2)
    observer = dict(state='n16_recovery', updated=10., started_at=1.,
                    counts=dict(counts, recovery_after_bad=-1, arbitrary=4, n16_gap=True))
    self.recorder.tick(link(), observer, 10.01)
    row = json.loads(self.recorder.active.read_bytes())
    self.assertEqual(row['recovery_totals'], dict(updated=10., started_at=1., counts=counts))
    self.assertIsNone(row['detection'])
    for fields in (dict(updated=9.), dict(started_at=10.1), dict(counts=None)):
      self.assertIsNone(rec.snapshot(link(), dict(observer, **fields), 10.01)['recovery_totals'])

  def test_large_existing_sample_is_preserved_over_optional_counters(self):
    observer = dict(state='n16_recovery', updated=10., started_at=1.,
                    counts={'recovery_after_hold_' + str(i): 1000 for i in range(40)})
    value = link()
    self.timing()
    value['application']['vehicle']['padding'] = 'x' * 64600
    self.recorder.tick(value, observer, 10.01)
    row = json.loads(self.recorder.active.read_bytes())
    self.assertNotIn('camera_timing', row)
    self.assertNotIn('recovery_totals', row)
    self.assertEqual(row['vehicle'], value['application']['vehicle'])

  def test_save_failure_keeps_original_and_cleans_own_partial(self):
    self.recorder.tick(link(), {}, 10.01)
    pending = self.recorder.tick(link('park'), {}, 10.01)
    original = pending.read_bytes()
    with patch.object(rec.gzip, 'open', side_effect=OSError('injected read failure')):
      with self.assertRaises(OSError):
        self.recorder.finalize(pending)
    self.assertEqual(pending.read_bytes(), original)
    self.assertFalse(list(self.recorder.root.glob('.saving-*')))
    self.assertEqual(rec.read(self.runtime / 'recording.json')['state'], 'error')
    self.recorder.finalize(pending)

  def test_pending_survives_new_boot_and_next_drive_during_save(self):
    self.recorder.tick(link(), {}, 10.01)
    pending = self.recorder.tick(link('park'), {}, 10.01)
    resumed = rec.Recorder(self.recorder.root, self.runtime)
    resumed.tick(link(), {}, 10.01)
    resumed.finalize(pending)
    self.assertTrue(resumed.active.exists())
    self.assertEqual(len(list(resumed.root.glob('drive-*.jsonl.gz'))), 1)

  def test_incomplete_tail_preserves_every_complete_sample(self):
    self.recorder.tick(link(), {}, 10.01)
    original = self.recorder.active.read_bytes()
    with self.recorder.active.open('ab') as f:
      f.write(b'{"partial":')
    resumed = rec.Recorder(self.recorder.root, self.runtime)
    self.assertEqual(resumed.active.read_bytes(), original)

  def test_full_disk_keeps_user_records_and_p_can_still_seal_pending(self):
    self.recorder.tick(link(), {}, 10.01)
    with patch.object(rec.shutil, 'disk_usage', return_value=type('Disk', (), {'free': 1})()):
      self.assertIsNone(self.recorder.tick(link(), {}, 10.01))
      self.assertEqual(rec.read(self.runtime / 'recording.json')['state'], 'error')
      self.assertIsNotNone(self.recorder.tick(link('park'), {}, 10.01))


if __name__ == '__main__':
  unittest.main()
