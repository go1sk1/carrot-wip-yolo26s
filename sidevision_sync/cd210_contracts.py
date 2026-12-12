"""Native CD210 compatibility checks; no hardware, downloads or model execution."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pytest

ROOT = Path(os.environ['SIDEVISION_TARGET_ROOT'])
BASE = '0c8d77d8f23a95750c3063e2db14c6e9ec237c09'
MODEL_SHA = '9fcb367ed46e9da9fb73dfbd6c9ebf73a7fc6457dd5bafcb15b5fd96e816bbcc'
REVIEWED_MODELS = {
    'cd210-research': MODEL_SHA,
    'n16': '01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a',
    'flip-flop': '35976b11be3904eb78e32f7dc55a6abf8e9433ac5aa391a1998f1e9ce001b199',
    'light-speed': '6274eb4a3f3eb7ad1ab341d222bbba2ba709b06645dbbd15ac4971d6cb22ab21',
    'light-speed-2': '909a140019050a9d7f00db22dd4f4085928d2af9474a82244672ddab964f95a8',
}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def before(path):
    return subprocess.run(['git','-C',str(ROOT),'show',BASE+':'+path],
                          check=True,capture_output=True,text=True).stdout


@pytest.fixture
def catalogs(tmp_path, monkeypatch):
    monkeypatch.setenv('CARROT_BIG_MODEL_DIR',str(tmp_path))
    relative = 'openpilot/common/big_model_catalog.py'
    original = types.ModuleType('original_catalog')
    original.__file__ = str(ROOT/relative)
    exec(compile(before(relative),relative,'exec'),original.__dict__)
    original_data = json.loads(before('openpilot/selfdrive/modeld/model_catalog/catalog.json'))
    original.catalog = lambda: original_data
    research = load(ROOT/relative,'cd210_catalog')
    original.DIRECTORY = research.DIRECTORY = ROOT/'openpilot/selfdrive/modeld/model_catalog'
    clock = ['one']
    original.boot_id = research.boot_id = lambda: clock[0]
    return original,research,tmp_path,clock


def test_original_research_roundtrip_preserves_original_preferences(catalogs):
    original,research,store,clock = catalogs
    original.select('n16');original.freeze_boot()
    saved = {n:(store/n).read_bytes() for n in ('selection.json','boot-selection.json')}
    assert research.freeze_boot() == 'cd210-research'
    research.select('cd210-research')
    assert {n:(store/n).read_bytes() for n in saved} == saved
    clock[0]='two';assert original.freeze_boot() == 'n16'
    clock[0]='three';assert research.freeze_boot() == 'cd210-research'


def test_original_and_old_research_choices_are_not_inherited(catalogs):
    original,research,store,_ = catalogs
    original.select('light-speed')
    (store/'sidevision-selection.json').write_text(json.dumps({'selected':'n16'}))
    old = {p.name:p.read_bytes() for p in store.iterdir() if p.is_file()}
    assert research.freeze_boot() == 'cd210-research'
    assert {n:(store/n).read_bytes() for n in old} == old


def test_original_changes_do_not_replace_cd210(catalogs):
    original,research,_,clock = catalogs
    research.select('cd210-research');research.freeze_boot()
    original.select('light-speed');original.freeze_boot()
    clock[0]='two'
    assert research.freeze_boot() == 'cd210-research'
    assert original.preferences()['selected'] == 'light-speed'


def test_corrupt_research_choice_defaults_to_cd210(catalogs):
    _,research,store,_ = catalogs
    (store/research.PREFERENCE_FILE).write_text('{broken')
    assert research.freeze_boot() == 'cd210-research'


def test_retired_choices_are_rejected_including_boot_state(catalogs):
    _,research,store,clock = catalogs
    for key in ('md-v3','missing','../n16'):
        with pytest.raises(ValueError):research.select(key)
        (store/research.BOOT_SELECTION_FILE).write_text(json.dumps({'boot':clock[0],'selected':key}))
        assert research.effective_id() == 'cd210-research'
        assert research.freeze_boot() == 'cd210-research'


def test_only_reviewed_models_are_selectable_and_cd210_remains_default(catalogs):
    _,research,_,_ = catalogs
    assert set(research.available()) == set(REVIEWED_MODELS)
    assert {key:research.model_spec(key)['sha256'] for key in research.available()} == REVIEWED_MODELS
    assert all(v['research_excluded'] or v.get('retired') for k,v in research.catalog().items() if k not in REVIEWED_MODELS)
    assert research.DEFAULT == research.freeze_boot() == 'cd210-research'
    assert research.selected()['jetson_only'] is True
    assert research.selected()['egpu'] is None


@pytest.mark.parametrize('key', REVIEWED_MODELS)
def test_selection_does_not_replace_frozen_boot_and_applies_on_next_boot(catalogs,key):
    original,research,store,clock = catalogs
    original.select('n16');original.freeze_boot()
    rollback = {name:(store/name).read_bytes() for name in ('selection.json','boot-selection.json')}
    research.freeze_boot();old=(store/research.BOOT_SELECTION_FILE).read_bytes()
    research.select(key)
    assert (store/research.BOOT_SELECTION_FILE).read_bytes() == old
    assert research.freeze_boot() == research.effective_id() == 'cd210-research'
    assert research.preferences()['selected'] == key
    clock[0] = 'next'
    assert research.freeze_boot() == research.effective_id() == key
    assert {name:(store/name).read_bytes() for name in rollback} == rollback


@pytest.fixture
def library(catalogs,monkeypatch):
    _,research,_,_ = catalogs
    pkg=types.ModuleType('openpilot');common=types.ModuleType('openpilot.common')
    common.big_model_catalog=research
    monkeypatch.setitem(sys.modules,'openpilot',pkg)
    monkeypatch.setitem(sys.modules,'openpilot.common',common)
    return load(ROOT/'openpilot/selfdrive/modeld/model_library.py','cd210_library')


def forbidden(*args,**kwargs):
    raise AssertionError('Original model files must not be deleted')


def test_boot_pending_and_excluded_models_protected_before_file_operations(library,catalogs,monkeypatch):
    _,research,_,_ = catalogs
    research.freeze_boot()
    research.select('n16')
    protected=library.protected_ids()
    monkeypatch.setattr(library,'paths',forbidden)
    expected = {'cd210-research','n16'} | {k for k,v in research.catalog().items() if v.get('research_excluded')}
    assert protected == expected
    for key in expected:
        assert key in protected
        with pytest.raises(ValueError,match='protected'):library._remove_cache(key)


def test_retirement_does_not_delete_original_models(library,monkeypatch):
    monkeypatch.setattr(library,'_remove_cache',forbidden)
    assert library.reconcile_retired(types.SimpleNamespace(get_bool=lambda n:n=='IsOffroad')) == []


def test_original_deletion_queue_is_preserved(library,catalogs):
    _,research,store,_ = catalogs
    old=store/'jetson-delete.json';old.write_text(json.dumps({'models':['md-v3','n16']}))
    initial=old.read_bytes()
    assert research.DELETE_QUEUE_FILE != old.name
    assert research.HOST_INVENTORY_FILE != 'jetson-library.json'
    research.freeze_boot()
    library.reconcile_retired(types.SimpleNamespace(get_bool=lambda n:n=='IsOffroad'))
    assert old.read_bytes() == initial


def test_native_model_contract(catalogs):
    _,research,_,_ = catalogs
    spec=research.model_spec('cd210-research')
    assert spec['sha256'] == MODEL_SHA
    assert spec['input_shapes']['features_buffer'] == [1,24,512]
    assert spec['input_shapes']['img'] == [1,12,128,256]
    assert spec['output_shapes'] == {'outputs':[1,31742]}
    assert spec['output_slices']['hidden_state'] == [1064,1576]


@pytest.mark.parametrize('dtype',[np.float32,np.float16])
def test_native_queue_history_preserves_engine_precision_and_reset(catalogs,dtype):
    from jetlink.spec import ModelSpec
    from jetlink.queues import make_queues
    _,research,_,_ = catalogs
    spec=ModelSpec.from_dict(research.model_spec('cd210-research'))
    inputs={name:np.zeros(shape,dtype=dtype) for name,shape in spec.input_shapes.items()}
    q=make_queues(spec,inputs)
    images=np.zeros(spec.img_buf_shape,dtype=dtype)
    big=np.zeros_like(images)
    features=np.zeros(spec.feat_q_shape,dtype=dtype)
    desires=np.zeros(spec.desire_q_shape,dtype=dtype)
    # More frames than the complete feature/desire history, with values that
    # expose accidental FP16 rounding when an FP32 engine was requested.
    for frame in range(145):
        warped=np.full(spec.warped_shape,frame%256,dtype=np.uint8)
        warped[1].fill((frame+17)%256)
        packed=np.linspace(.00013,1.00037,spec.packed_nelem,dtype=np.float32)+frame*.000019
        q.step_into(warped,packed,inputs)
        images[:-1]=images[1:];images[-1]=warped[0]
        big[:-1]=big[1:];big[-1]=warped[1]
        features[:-1]=features[1:];features[-1]=packed[-spec.feat_dim:]
        desires[:-1]=desires[1:];desires[-1]=packed[:8]
        np.testing.assert_array_equal(inputs['img'],images[::4].reshape(inputs['img'].shape))
        np.testing.assert_array_equal(inputs['big_img'],big[::4].reshape(inputs['big_img'].shape))
        np.testing.assert_array_equal(inputs['features_buffer'],features[::4].reshape(inputs['features_buffer'].shape))
        np.testing.assert_array_equal(inputs['desire_pulse'],desires.reshape(25,4,1,8).max(1).reshape(1,25,8))
    q.reset()
    q.step_into(np.zeros(spec.warped_shape,dtype=np.uint8),np.zeros(spec.packed_nelem,dtype=np.float32),inputs)
    assert all(not np.any(value) for value in inputs.values())
