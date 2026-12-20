import json
from pathlib import Path
import tempfile
import unittest

from tools.n16_cutin import update


class TestUpdateDiagnostics(unittest.TestCase):
  def setUp(self):
    work = tempfile.TemporaryDirectory()
    self.addCleanup(work.cleanup)
    self.root = Path(work.name)
    self.links = self.root / 'links'
    self.links.mkdir()

  def write(self, filename, value, where=None):
    ((where or self.root) / filename).write_text(json.dumps(value), encoding='utf-8')

  def snapshot(self):
    return update.diagnostic_snapshot(self.root, self.links, lambda: 10.0)

  def test_missing_and_stale_link_are_not_admitted(self):
    self.assertEqual(self.snapshot()['gate'], 'link_unavailable')
    self.write('link.json', {'connected': True, 'updated': 9.0, 'parked': True}, self.links)
    self.assertEqual(self.snapshot()['gate'], 'link_unavailable')
    with self.assertRaises(ValueError):
      update.parked(self.links, lambda: 10.0)

  def test_fresh_rejection_then_admission(self):
    link = {'connected': True, 'updated': 9.9, 'parked': False, 'application': {'vehicle': {'gear': 'drive', 'speed_kph': 0}}}
    self.write('link.json', link, self.links)
    self.assertEqual(self.snapshot()['gate'], 'not_confirmed')
    with self.assertRaises(ValueError):
      update.parked(self.links, lambda: 10.0)
    link['parked'] = True
    self.write('link.json', link, self.links)
    self.assertEqual(self.snapshot()['gate'], 'confirmed')
    update.parked(self.links, lambda: 10.0)

  def test_version_phase_and_privacy(self):
    self.write('install.json', {'component_version': '2026.12.19.02', 'path': '/secret'})
    self.write('update-check.json', {'release': {'version': '2026.12.20.01', 'url': 'private'}, 'error': 'private'})
    self.write('update-job.json', {'state': 'running', 'boot_id': update.boot_id(), 'updated': 9.0, 'error': 'private'})
    self.assertEqual(self.snapshot(), {
      'policy': 'n16_authenticated_offroad', 'gate': 'link_unavailable',
      'installed_version': '2026.12.19.02', 'available_version': '2026.12.20.01',
      'check': 'failed', 'phase': 'running',
    })
    self.write('update-job.json', {'state': 'queued', 'boot_id': 'older', 'updated': 9.0})
    self.assertEqual(self.snapshot()['phase'], 'stale')


if __name__ == '__main__':
  unittest.main()
