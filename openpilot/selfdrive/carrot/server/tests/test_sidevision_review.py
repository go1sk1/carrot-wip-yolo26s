import importlib.util
from pathlib import Path
import unittest
import tempfile
import hashlib
import os

path = Path(__file__).resolve().parents[1] / "features" / "sidevision_review.py"
spec = importlib.util.spec_from_file_location("sidevision_review", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class Params:
  def __init__(self, onroad=True, route=b"00000376--bf2b91c2ac"):
    self.onroad, self.route = onroad, route

  def get_bool(self, key):
    assert key == "IsOnroad"
    return self.onroad

  def get(self, key):
    assert key == "CurrentRoute"
    return self.route


class ReviewStatusTest(unittest.TestCase):
  def test_valid_route(self):
    state = module.build_status(Params())
    self.assertEqual(state["route_id"], "00000376--bf2b91c2ac")
    self.assertFalse(state["control_input_supported"])

  def test_offroad_never_reuses_last_drive(self):
    self.assertIsNone(module.build_status(Params(False))["route_id"])

  def test_absent_and_invalid(self):
    for params in (None, Params(route=None), Params(route=b"../private"), Params(route=b"\xff")):
      self.assertIsNone(module.build_status(params)["route_id"])

  def test_registration_get_only(self):
    calls = []
    class Router:
      def add_get(self, path, handler):
        calls.append(path)
    class App:
      router = Router()
    module.register(App())
    self.assertEqual(calls, ["/api/sidevision/review_status", "/api/sidevision/rlogs"])

  def test_only_finalized_rlogs_and_route_isolation(self):
    name=tempfile.mkdtemp(prefix='comma-rlog-',dir=os.environ.get('SIDEVISION_TEST_ROOT'))
    if name:
      root=Path(name);directory=root/'00000376--bf2b91c2ac--7';directory.mkdir()
      (directory/'rlog.zst').write_bytes(b'original')
      lock=directory/'rlog.lock';lock.touch()
      self.assertFalse(module.log_catalog(root,'00000376--bf2b91c2ac',7,7)['segments'][0]['closed'])
      lock.unlink()
      item=module.log_catalog(root,'00000376--bf2b91c2ac',7,7)['segments'][0]
      self.assertTrue(item['closed']);self.assertEqual(item['sha256'],hashlib.sha256(b'original').hexdigest())
      self.assertEqual(module.build_status(Params(),root)['active_segment'],7)
      with self.assertRaises(ValueError):module.log_catalog(root,'../private',0,1)
      with self.assertRaises(ValueError):module.log_catalog(root,'valid',0,20)


if __name__ == "__main__":
  unittest.main()
