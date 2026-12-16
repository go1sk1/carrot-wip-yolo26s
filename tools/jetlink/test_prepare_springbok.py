import hashlib
import json

import numpy as np
import pytest

from jetlink.spec import ModelSpec
from openpilot.common import big_model_catalog as catalog
from openpilot.selfdrive.modeld.jetlink.contracts import parse_outputs, validate_model_spec
from openpilot.selfdrive.modeld.parse_model_outputs import Parser
from tools.jetlink import prepare_springbok as prepare  # noqa: TID251


def test_signed_springbok_contract_and_policy_actions():
  manifest, spec = prepare.read_catalog()
  assert manifest['source_commit'] == prepare.HOST and spec['sha256'] == prepare.MODEL
  assert spec == catalog.model_spec('springbock')
  assert not catalog.noo('springbock') and catalog.noo('n16')
  model = validate_model_spec(ModelSpec.from_dict(spec))
  assert model.packed_nelem == 12 and model.output_nelem == 18452
  assert model.output_slices['action'] == slice(2062, 2066)
  raw = np.zeros(model.output_nelem, np.float32)
  raw[2062:2066] = [0.5, -0.25, 0.1, 0.2]
  result = parse_outputs(Parser(), model, raw)
  assert result['plan'].shape == (1, 33, 15)
  np.testing.assert_array_equal(result['action'][0, :2], [0.5, -0.25])


def test_reject_unverified_source_or_release(tmp_path):
  for name in ('springbock-release.json', 'springbock.json'):
    (tmp_path / name).write_bytes((prepare.CATALOG / name).read_bytes())
  path = tmp_path / 'springbock-release.json'
  data = json.loads(path.read_bytes())
  data['model']['size'] -= 1
  path.write_text(json.dumps(data))
  with pytest.raises(ValueError):
    prepare.read_catalog(tmp_path)
  source = tmp_path / 'input'
  source.write_bytes(b'abc')
  item = {'size': 3, 'sha256': hashlib.sha256(b'abc').hexdigest()}
  prepare.copy_verified(source, tmp_path / 'verified', item)
  assert (tmp_path / 'verified').read_bytes() == b'abc'
  for body in (b'ab', b'xyz'):
    source.write_bytes(body)
    with pytest.raises(ValueError):
      prepare.copy_verified(source, tmp_path / 'invalid', item)


def test_refuse_existing_output(tmp_path):
  (tmp_path / 'last-loaded.json').write_bytes(b'untouched')
  with pytest.raises(FileExistsError):
    prepare.prepare(None, None, tmp_path)
  assert (tmp_path / 'last-loaded.json').read_bytes() == b'untouched'
