"""Unit tests for Jetson-only navigation prediction. No camera, GPU or driver controls required."""
from collections import deque
import hashlib
import io
import json
from pathlib import Path
import socket
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.common import big_model_catalog as catalog
from openpilot.selfdrive.modeld.jetlink import link
from openpilot.selfdrive.navigation.map_client import MapInput
from openpilot.selfdrive.navigation.noo import nav_inputs, output_backend
from tools.jetlink.noo_student.comma import snapshot
from tools.jetlink.noo_student.features import FEATURE_COUNT, ODD, Reject, baseline
from tools.jetlink.noo_student.runtime import Observer, DIGEST
from tools.jetlink.noo_student import runtime
from tools.jetlink.noo_student.sample import sample
from tools.jetlink.noo_student.observe import receive

BASE = NS(input_shapes={'img':(1, 12, 128, 256)})
NAV = {'nav_map':(1,1,256,256), 'navigation':(1,47)}


def joined(shapes=NAV, jetson=True):
  return NS(active=True, small=BASE, client=NS(jetson=jetson, spec=NS(input_shapes=shapes)), views=shapes)


@pytest.mark.parametrize('key', sorted(catalog.available()))
def test_current_catalog(key):
  source = joined(catalog.model_spec(key)['input_shapes'])
  if key == 'springbock-noo-v8':
    # The underlying stock graph does not itself imply v8 permission.
    assert output_backend(source) == 'baseOnly'
    source.client.noo_v8 = True
  assert output_backend(source) == ('jetsonNative' if catalog.noo(key) else 'baseOnly')
  source.active = False
  assert output_backend(source) == 'baseOnly'


@pytest.mark.parametrize('peer,authorized', [
  ({'carrot_host':'jetson','backend':'trt'},True), ({'carrot_host':'mac','backend':'ort'},False),
  ({'backend':'trt','device':'Orin'},False), ({'carrot_host':'jetson','backend':'ort'},False), (None,False),
])
def test_peer_on_actual_inference_socket(tmp_path, peer, authorized):
  if not hasattr(socket, 'AF_UNIX'):
    pytest.skip('Unix socket not available')
  name = str(tmp_path/'s')
  with socket.socket(socket.AF_UNIX) as listener:
    listener.bind(name)
    listener.listen(1)
    def handshake():
      with listener.accept()[0] as conn:
        link.send(conn, json.dumps({'spec':link.SPEC.to_dict(), 'peer':peer}).encode())
    thread = threading.Thread(target=handshake)
    thread.start()
    client = link.Client(name, timeout=2.)
    try:
      assert client.jetson is authorized
    finally:
      client.close()
      thread.join(2.)


def test_current_frame_and_local_model_capability():
  assert output_backend(BASE) == 'baseOnly'
  assert output_backend(NS(input_shapes={'new_img':(2,6,128,256)})) == 'baseOnly'
  assert output_backend(NS(input_shapes=NAV)) == 'nativeBlocked'
  assert output_backend(NS()) == 'unknown'
  assert output_backend(joined({'nav_map':(1,1,1,1)})) == 'nativeBlocked'
  source = joined()
  source.client = None
  assert output_backend(source) == 'unknown'
  source.active = False
  assert output_backend(source) == 'baseOnly'


def test_map_and_command_gate_resets_on_unplug():
  source = joined()
  calls = []
  fake = NS(update=lambda model, sm, speed: calls.append(model) or {'navigation':1})
  assert nav_inputs(fake, source, None, 0) == {'navigation':1} and calls == [source]
  tracker = MapInput()
  tracker.image = np.ones((256,256))
  source.set_nav_metadata = calls.append
  source.active = False
  assert nav_inputs(tracker, source, None, 0) == {}
  assert tracker.image is None and calls[-1] is None
  source.active = True
  source.client.jetson = False
  assert nav_inputs(tracker, source, None, 0) == {}
  assert nav_inputs(tracker, NS(input_shapes=NAV,views=NAV), None, 0) == {}


def payload():
  t = 10_000_000_000
  return dict(now=t, cs=[t, True, 8., 0., True, 6., 2., -1], imu=[t,True,-.05],
              history=[t-450000000, True, -.01], pos=[t,True,127.,37.,0.,t,True,'external_navi'],
              session=[t,True,'',t,t,12,30,True,t], points=[[127.,37.],[127.,37.0003],[126.999,37.0003]])


def test_reflection_and_shapes():
  d = payload()
  x = sample(**d)
  d['points'][-1][0] = 127.001
  d['session'][5] = 13
  d['cs'][5:] = [-6., -2., 1]
  d['imu'][2] *= -1
  d['history'][2] *= -1
  y = sample(**d)
  assert x.shape == (FEATURE_COUNT,) and np.isfinite(x).all()
  x[list(ODD)] *= -1
  np.testing.assert_allclose(x, y, atol=1.e-6)
  assert baseline(x).shape == (12,)


@pytest.mark.parametrize('key,index,bad', [
  ('pos',5,0), ('pos',6,False), ('pos',4,float('nan')), ('imu',0,9_000_000_000),
  ('history',0,10_000_000_000), ('session',1,False), ('session',4,7_000_000_000),
  ('session',5,9999), ('session',8,0), ('cs',4,False), ('cs',2,0), ('cs',5,float('nan')),
])
def test_incomplete_input_rejected(key,index,bad):
  d = payload()
  d[key][index] = bad
  with pytest.raises(Reject):
    sample(**d)


@pytest.mark.parametrize('points',[[],[[127.,37.]], [[127.,37.1],[127.,37.2]],
                                   [[127.,37.],[127.,36.999]], [[127.,37.],[127.,float('inf')]]])
def test_bad_route(points):
  d = payload()
  d['points'] = points
  with pytest.raises(Reject):
    sample(**d)


def test_no_desktop_or_environment_fallback(monkeypatch):
  monkeypatch.setenv('JETSON','1')
  monkeypatch.setattr(Path,'read_bytes',lambda self:b'Jetson' if self.name=='model' else b'nvidia,tegra234')
  monkeypatch.setattr(runtime.platform,'machine',lambda:'x86_64')
  with pytest.raises(RuntimeError):
    Observer()


def test_weights_are_pinned_and_pickle_free():
  data = Path(runtime.__file__).with_name('student.npz').read_bytes()
  assert hashlib.sha256(data).hexdigest() == DIGEST
  with np.load(io.BytesIO(data), allow_pickle=False) as f:
    assert f['w0'].shape == (FEATURE_COUNT,64) and f['b2'].shape == (15,)
    assert all(np.isfinite(f[k]).all() for k in f.files)
    assert np.min(f['std']) > 0


@pytest.mark.parametrize('backend', ['unknown','jetsonNative','nativeBlocked'])
def test_no_double_prediction(backend):
  m = NS(meta=NS(nooBackend=backend))
  assert snapshot({'modelV2':m}, deque(), 100) == {}


def test_expired_reply_never_processed():
  with pytest.raises(TimeoutError):
    receive(-1,0)
