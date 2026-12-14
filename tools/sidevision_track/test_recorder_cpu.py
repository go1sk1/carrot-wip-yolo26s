"""The USB listener and the full-fidelity recorder consume different projections."""
import json
import math
import random
import struct

import pytest

from test_deferred_telemetry import feature, reader
from openpilot.selfdrive.modeld.sidevision_track.runtime import SourceCache


def standard(value):
  return json.dumps(value, separators=(',', ':'), allow_nan=False)


def test_full_recording_keeps_all_xyz_samples_presence_and_track_fields():
  api = feature('sidevision_shadow')
  fields = {'x': [0., .123, -31.2], 'y': [], 't': [0., .5], 'xStd': [.33], 'zStd': []}
  model = reader('modelV2', position=fields, velocity={}, orientation={'z': [-0.]},
                 laneLines=[fields, {'y': [-.02]}], roadEdges=[{'x': []}, fields],
                 laneLineProbs=[.77, .92], roadEdgeStds=[.01], leadsV3=[{'prob': .2, 'x': [5., 6.]}],
                 sidevisionTrack={'sessionId': 'test', 'curvatureDelta': .123, 'sourceFrameId': 736})
  result = api.compact('modelV2', model)
  for name in (*api.GROUPS, 'action', 'sidevisionTrack', 'meta'):
    assert standard(result[name]) == standard(getattr(model, name).to_dict())
  for name in ('laneLines', 'roadEdges', 'leadsV3'):
    assert standard(result[name]) == standard([line.to_dict() for line in getattr(model, name)])
  assert 'z' not in result['position'] and result['position']['y'] == []
  assert result['laneLineProbs'] == list(model.laneLineProbs)
  assert result['roadEdgeStds'] == list(model.roadEdgeStds)
  assert result['sidevisionTrack']['sourceFrameId'] == 736


def test_diagnostic_subset_matches_full_decision_and_supply_counters():
  api = feature('sidevision_track')
  complete, subset = SourceCache(), SourceCache()
  for i, fields in enumerate([
    {}, {'sessionId': 'a', 'reason': 'observing', 'lateralReason': 'native_turn_lane_assist'},
    {'sessionId': 'a', 'lateralActive': True}, {'sessionId': 'a', 'longitudinalActive': True},
    {'sessionId': 'a', 'lateralActive': True, 'longitudinalActive': True},
    {'sessionId': 'a', 'reason': 'stale_or_future_observation', 'validUntilNs': 1},
    {'sessionId': 'a', 'reason': 'observation_unavailable'}, {'sessionId': 'a', 'reason': 'observing'},
    {'sessionId': 'a', 'reason': 'invalid'}, {}, {'sessionId': 'b'}, {'sessionId': 'b', 'decisionMonoTime': 2},
  ]):
    track = reader('modelV2', sidevisionTrack={'decisionMonoTime': i+1, 'curvatureDelta': 1., **fields}).sidevisionTrack
    trimmed = api.decision_fields(track)
    assert 'curvatureDelta' not in trimmed
    for cache, sample in ((complete, track.to_dict()), (subset, trimmed)):
      cache.add('modelV2', i+1, fields.get('reason') != 'invalid', {'frameId': i, 'track': sample})
    for session in ('a', 'b'):
      assert complete.decision_summary(session) == subset.decision_summary(session)
    assert complete.supply == subset.supply
    assert complete.last_decision_ns == subset.last_decision_ns


def test_fast_json_is_byte_identical_for_numbers_text_and_nested_values():
  encoder = pytest.importorskip('openpilot.selfdrive.carrot.realtime.shadow_json_pyx').encode_finite
  if encoder(1.) is None:
    pytest.skip('floating-point to_chars unavailable')
  rng = random.Random(31)
  numbers = [0., -0., 1., -1., 5e-324, 1.7976931348623157e308]
  for x in (1e-4, 1e16, 1e-250, 1e-10, 1e15):
    for y in (x, math.nextafter(x, 0.), math.nextafter(x, math.inf)):
      numbers.extend([y, -y])
  for fmt in ('<f', '<d'):
    numbers.extend(x for x, in struct.iter_unpack(fmt, rng.randbytes(32768)) if math.isfinite(x))
  sample = {'available': True, 'timestamp': 2**64-1, 'data': [False, None, -3, [], {}, numbers],
            '한글': ['😀', '"\\\n\r\t\x00', '\ud800', 'NaN']}
  assert encoder(sample) == standard(sample)
  for unsupported in ((1.,), {1: 3}, float('nan'), float('inf'), -float('inf')):
    assert encoder({'data': [unsupported]}) is None
  cycle = []
  cycle.append(cycle)
  assert encoder(cycle) is None


def test_optional_encoder_never_changes_freshness_or_nonfinite_handling(monkeypatch):
  api = feature('sidevision_shadow')
  sample = {'available': True, 'state': {'car': {'vEgo': 1.}, 'model': {'x': [1., 2.]}}, 'native_telemetry': {}}
  called = []
  monkeypatch.setattr(api, 'encode_finite', lambda item: called.append(item))
  missing = {'available': False, 'reason': 'stale_or_future_frame'}
  assert api.encode_context(missing) == standard(missing) and not called
  assert api.encode_context(sample) == standard(sample) and called == [sample]
  monkeypatch.setattr(api, 'encode_finite', None)
  assert api.encode_context(sample) == standard(sample)
  sample['state']['model']['x'].append(float('nan'))
  assert json.loads(api.encode_context(sample))['state']['model']['x'][-1] is None
  sample['state']['car']['vEgo'] = float('inf')
  with pytest.raises(ValueError):
    api.encode_context(sample)
