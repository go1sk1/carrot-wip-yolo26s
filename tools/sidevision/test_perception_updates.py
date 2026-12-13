"""Signed model data, rule inheritance, transaction failures and recovery."""
import base64
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization
from . import perception_updates as models, mobile_manager as manager


class PerceptionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = self.root/'app-updater'; self.base.mkdir()
        current = self.root/'models'; current.mkdir()
        (current/models.ENGINE).write_bytes(b'original-engine')
        (current/'yolop-fp16.plan').write_bytes(b'original-road-engine')
        models.durable(current/'model-meta.json', {'model_sha256':'a'*64})
        self.profile = {'schema':'sidevision-profile-v1', 'revision':1, 'active_model':None,
            'rules':{'vehicle_duplicate_filter':True,'vehicle_duplicate_iou':.8}, 'history':[]}
        models.durable(current/'profile.json', self.profile)
        models.durable(self.base/'selection.json', {'active':'v1'})
        self.cooperative = {'schema':1, 'enabled':True, 'control_enabled':False,
            'sources':{'fixture':'b'*64}, 'models':{models.ENGINE:models.sha(current/models.ENGINE),
            'yolop-fp16.plan':models.sha(current/'yolop-fp16.plan')}}
        self.cooperative['identity'] = hashlib.sha256(json.dumps({'sources':self.cooperative['sources'],
            'models':self.cooperative['models']},sort_keys=True).encode()).hexdigest()
        models.durable(self.root/'cooperative-config.json', self.cooperative)
        self.spec = {'schema':models.SCHEMA, 'version':'learn-1', 'sequence':1, 'kind':'rules',
            'profile':copy.deepcopy(self.profile), 'validation':{'passed':True,'report_sha256':'c'*64,'scope':'Fixture review'}}
        self.spec['profile']['revision'] = 2
        self.spec['profile']['rules']['vehicle_duplicate_iou'] = .85
        self.original = models.tree_hashes(current)

    def stage(self, spec=None):
        disk = type('Disk', (), {'free':10 << 30})()
        with patch.object(models.shutil, 'disk_usage', return_value=disk):
            return models.stage(self.root, self.root, spec or self.spec, manager.checked_url, lambda:None)

    def detector_spec(self):
        spec = copy.deepcopy(self.spec); spec['kind'] = 'detector'
        spec['artifact'] = {'url':manager.BASE_URL+'updates/models/x.onnx','bytes':4,
                            'sha256':hashlib.sha256(b'onnx').hexdigest()}
        names = {str(i):'class'+str(i) for i in range(80)}
        for i,n in [(0,'person'),(1,'bicycle'),(2,'car'),(3,'motorcycle'),(5,'bus'),(7,'truck')]: names[str(i)] = n
        spec['metadata'] = {'names':names,'imgsz':640,'end2end':True,'classes':[0,1,2,3,5,7],
            'conf':.25,'opset':17,'model_sha256':'d'*64,'onnx_sha256':spec['artifact']['sha256']}
        return spec

    def test_learned_tie_keeps_original_box_score_and_other_classes(self):
        from .profile import filter_detections, validate_car_truck_tie
        tie = dict(min_width=144, min_aspect=1.15, max_aspect=1.45, min_car_score=.42, max_gap=.08)
        self.spec['profile']['rules']['car_truck_tie'] = tie
        rules = self.spec['profile']['rules']
        models.validate_spec(self.spec, manager.checked_url)
        for malformed in (dict(tie, max_gap=float('nan')),dict(tie, min_width=1),
                          dict(tie, min_aspect=1.4, max_aspect=1.3),dict(tie, extra=True)):
            with self.assertRaises(ValueError): validate_car_truck_tie(malformed)
            rules['car_truck_tie'] = malformed
            with self.assertRaises(ValueError): models.validate_spec(self.spec, manager.checked_url)
        rules['car_truck_tie'] = tie
        truck = dict(box=[20,20,180,140], class_id=7, confidence=.5)
        car = dict(truck, class_id=2, confidence=.45)
        person = dict(truck, class_id=0)
        bus = dict(truck, class_id=5, box=[200,20,360,140])
        chosen = filter_detections([truck,car,person,bus], rules)
        self.assertEqual(chosen,[car,person,bus])
        self.assertIs(chosen[0], car)
        for keep,other in [(truck,dict(car,confidence=.4)),(truck,dict(car,box=[21,20,181,140])),
                           (dict(truck,confidence=.61),dict(car,confidence=.56)),(truck,dict(car,class_id=5))]:
            self.assertEqual(filter_detections([keep,other],rules),[keep])
        nearby = dict(car,box=[80,20,240,140])
        self.assertEqual(filter_detections([truck,car,nearby],rules),[truck,nearby])

    def test_cumulative_review_fit_refuses_reuse_and_flags_lost_truck(self):
        from .fit_vehicle_rules import fit
        box = [20,20,180,140]
        rows = []
        for i in range(4):
            label = (2,7)[i % 2]
            rows.append(dict(sha='%064x'%i, split='fit' if i<2 else 'check', route=str(i//2), reviewed=True,
                label=label,box=box,det=[dict(class_id=7,confidence=.5 if label==2 else .9,box=box),
                                         dict(class_id=2,confidence=.46,box=box)]))
        baseline = self.profile['rules']
        self.assertTrue(fit(rows,baseline)['passed'])
        rows[-1]['det'][0]['confidence'] = .5
        self.assertFalse(fit(rows,baseline)['passed'])
        with self.assertRaises(ValueError):fit(rows+rows[:1], baseline)
        rows[-1]['route']='0'
        with self.assertRaises(ValueError):fit(rows,baseline)

    def test_refinement_only_searches_bounded_changes_from_previous_rules(self):
        from .fit_vehicle_rules import fit, refinement_grid
        prior = dict(min_width=144, min_aspect=1.15, max_aspect=1.45, min_car_score=.42, max_gap=.08)
        rules = dict(self.profile['rules'], car_truck_tie=prior)
        with self.assertRaises(ValueError):
            list(refinement_grid(self.profile['rules']))
        grid = list(refinement_grid(rules))
        self.assertEqual(len(grid), 6)
        self.assertEqual(grid[-1], dict(prior, min_width=128, max_gap=.09))
        limit = dict(rules, car_truck_tie=dict(prior, min_width=64, max_gap=.1))
        self.assertEqual(list(refinement_grid(limit)), [limit['car_truck_tie']])
        rows = []
        for i, (width, label) in enumerate([(140, 2), (129, 7), (141, 2), (132, 7)]):
            box = [10, 10, 10 + width, 120]
            rows.append(dict(sha='%064x' % i, route=str(i // 2), split='fit' if i < 2 else 'check',
                             label=label, reviewed=True, box=box,
                             det=[dict(class_id=7, confidence=.535, box=box),
                                  dict(class_id=2, confidence=.45, box=box)]))
        result = fit(rows, rules, refine=True)
        self.assertTrue(result['passed'])
        self.assertEqual(result['rules']['car_truck_tie'], dict(prior, min_width=136, max_gap=.09))
        self.assertEqual(prior['min_width'], 144)
        rows[-1]['box'][2] = 148
        self.assertFalse(fit(rows, rules, refine=True)['passed'])

    def test_rule_stage_preserves_original_cooperative_bytes(self):
        config = self.root/'cooperative-config.json'
        raw = json.dumps(self.cooperative, indent=4).encode()
        config.write_bytes(raw)
        with patch.object(models.shutil,'disk_usage',return_value=SimpleNamespace(free=4<<30)):
            stage = models.stage(self.root, self.root, self.spec, manager.checked_url, lambda:None)
        models.swap(self.root, stage, 'v1', 'v2')
        self.assertEqual(config.read_bytes(),raw)
        models.settle(self.root,False)
        self.assertEqual(config.read_bytes(),raw)

    def test_rules_only_retains_both_engines_and_all_other_assets(self):
        staged = self.stage()
        self.assertEqual(models.tree_hashes(self.root/'models'), self.original)
        for name in (models.ENGINE,'yolop-fp16.plan','model-meta.json'):
            self.assertEqual((staged/'models'/name).read_bytes(), (self.root/'models'/name).read_bytes())
        self.assertEqual(models.read(staged/'models/profile.json')['rules']['vehicle_duplicate_iou'], .85)

    def test_cumulative_update_and_explicit_rollback(self):
        staged = self.stage(); models.swap(self.root, staged, 'v1','v2')
        models.durable(self.base/'selection.json', {'active':'v2'}); models.settle(self.root, True)
        second = copy.deepcopy(self.spec); second.update(version='learn-2', sequence=2)
        second['profile']['rules']['vehicle_duplicate_iou'] = .9
        staged = self.stage(second); models.swap(self.root, staged, 'v2','v3')
        models.durable(self.base/'selection.json', {'active':'v3'}); models.settle(self.root, True)
        previous = models.rollback_stage(self.root, 'v2')
        models.swap(self.root, previous, 'v3','v2'); models.durable(self.base/'selection.json', {'active':'v2'})
        models.settle(self.root, True)
        self.assertEqual(models.read(self.root/'models/profile.json')['rules']['vehicle_duplicate_iou'], .85)
        self.assertEqual(models.status(self.root)['version'], 'learn-1')

    def test_interrupted_app_transaction_restores_models_and_cooperative_pins(self):
        staged = self.stage(); (staged/'models'/models.ENGINE).write_bytes(b'new-engine')
        receipt = models.read(staged/'receipt.json'); receipt['files'] = models.tree_hashes(staged/'models')
        models.durable(staged/'receipt.json',receipt)
        models.swap(self.root, staged,'v1','v2')
        models.durable(self.base/'selection.json',{'active':'v2','transaction':{'before':{'active':'v1'}}})
        self.assertNotEqual(models.read(self.root/'cooperative-config.json')['identity'],self.cooperative['identity'])
        models.recover(self.root)
        self.assertEqual(models.tree_hashes(self.root/'models'),self.original)
        self.assertEqual(models.read(self.root/'cooperative-config.json'),self.cooperative)

    def test_committed_app_survives_crash_before_model_journal_cleanup(self):
        staged = self.stage(); models.swap(self.root, staged,'v1','v2')
        models.durable(self.base/'selection.json',{'active':'v2'})
        models.recover(self.root)
        self.assertEqual(models.status(self.root)['version'],'learn-1')
        self.assertIsNotNone(models.rollback_stage(self.root,'v1'))

    def test_power_loss_between_directory_renames_restores_original(self):
        staged = self.stage(); real = Path.rename
        def interrupted(path,target):
            if path == staged/'models': raise OSError('power failure')
            return real(path,target)
        with patch.object(Path,'rename',interrupted),self.assertRaises(OSError): models.swap(self.root,staged,'v1','v2')
        self.assertFalse((self.root/'models').exists())
        models.recover(self.root)
        self.assertEqual(models.tree_hashes(self.root/'models'),self.original)

    def test_tampered_stage_and_snapshot_do_not_replace_current_models(self):
        staged = self.stage(); (staged/'models'/models.ENGINE).write_bytes(b'bad')
        with self.assertRaises(ValueError): models.swap(self.root,staged,'v1','v2')
        self.assertEqual(models.tree_hashes(self.root/'models'),self.original)

    def test_download_size_and_hash_failure_preserve_installed_model(self):
        spec = self.detector_spec()
        for raw in (b'over-size',b'bad!'):
            response = io.BytesIO(raw); response.url = spec['artifact']['url']
            with patch.object(models.urllib.request,'urlopen',return_value=response),self.assertRaises(ValueError):
                models.downloaded(self.root,spec,manager.checked_url)
        self.assertEqual(models.tree_hashes(self.root/'models'),self.original)

    def test_signed_model_release_and_scope_checks(self):
        key = Ed25519PrivateKey.generate()
        public = key.public_key().public_bytes(serialization.Encoding.Raw,serialization.PublicFormat.Raw).hex()
        needed = ['tools/__init__.py','tools/sidevision/__init__.py','tools/sidevision/device_setup.py',
            'tools/sidevision/live.py','tools/sidevision/wifi_view.py','tools/sidevision/wifi_view.html',
            'tools/sidevision/requirements-live.txt','LICENSE','tools/sidevision/perception_benchmark.py']
        files = {name:b'# fixture\n' for name in needed}
        files['tools/sidevision/perception_updates.py'] = Path(models.__file__).read_bytes()
        body = {'schema':'sidevision-app-release-v1','version':'v2','sequence':2,'platform':manager.PLATFORM,
            'vehicle_control_enabled':False,'changes_models':True,'resident_protocol':'sidevision-resident-v1',
            'completion_policy':manager.COMPLETION_POLICY,'perception':self.detector_spec(),
            'files':{name:{'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'data':base64.b64encode(data).decode()} for name,data in files.items()}}
        def signed(value): return {'body':value,'signature':base64.b64encode(key.sign(manager.canonical(value))).decode()}
        manager.validate_release(signed(body),public)
        for change in ('no-proof','external-url','drive-control','undeclared-model','wrong-class'):
            bad = copy.deepcopy(body)
            if change=='no-proof': bad['perception']['validation']['passed']=False
            elif change=='external-url': bad['perception']['artifact']['url']='https://example.org/model.onnx'
            elif change=='drive-control': bad['vehicle_control_enabled']=True
            elif change=='undeclared-model': bad['changes_models']=False
            elif change=='wrong-class': bad['perception']['metadata']['names']['0']='truck'
            with self.subTest(change=change),self.assertRaises(ValueError): manager.validate_release(signed(bad),public)

    def test_older_perception_sequence_requires_explicit_rollback(self):
        staged = self.stage(); models.swap(self.root,staged,'v1','v2')
        models.durable(self.base/'selection.json',{'active':'v2'});models.settle(self.root,True)
        with self.assertRaises(ValueError):self.stage()
        self.assertTrue(models.installed(self.root,self.spec))
        with self.assertRaises(ValueError):models.installed(self.root,dict(self.spec,version='conflict'))
        (self.root/'models/profile.json').write_bytes(b'{}')
        with self.assertRaises(ValueError):models.installed(self.root,self.spec)

    def test_capable_manager_combines_gateway_and_learning_feeds(self):
        models.durable(self.base/'selection.json',{'active':'v1','highest_sequence':1})
        gateway={'release':{'version':'v2','sequence':2}}
        learning={'release':{'version':'v3','sequence':3}}
        def fetch(url,limit):return json.dumps(gateway if url==manager.CHANNEL_URL else learning).encode()
        with patch.object(manager,'fetch',side_effect=fetch),patch.object(manager,'channel',side_effect=lambda value:value):
            self.assertEqual(manager.check_update(self.root)['release']['version'],'v3')
        def unavailable(url,limit):
            if url==manager.PERCEPTION_CHANNEL_URL:raise OSError('offline')
            return json.dumps(gateway).encode()
        with patch.object(manager,'fetch',side_effect=unavailable),patch.object(manager,'channel',side_effect=lambda value:value):
            self.assertEqual(manager.check_update(self.root)['release']['version'],'v3')

    def test_manager_update_failure_restores_model_before_restarting_old_viewer(self):
        for fail in (False, True):
            with self.subTest(fail=fail):
                models.durable(self.base/'selection.json',{'active':'v1','previous':None,'baseline':'v1','highest_sequence':1})
                for version in ('v1','v2'): (self.base/'releases'/version).mkdir(parents=True,exist_ok=True)
                (self.base/'perception_updates.py').write_text('# installed helper fixture')
                body={'version':'v2','sequence':2,'changes_models':True,'perception':self.spec,
                      'resident_protocol':'sidevision-resident-v1'}
                def protected(root):return {'primary':'unchanged','mounts':{'/':'ro'},
                    'settings':{'cooperative-config.json':manager.digest((self.root/'cooperative-config.json').read_bytes())}}
                read_text = Path.read_text
                def text(path,*args,**kwargs):
                    return '# R36 (release), REVISION: 4.7' if str(path)=='/etc/nv_tegra_release' else read_text(path,*args,**kwargs)
                calls=[]
                def restart(*args,**kwargs):
                    selected=manager.state(self.root)['active']
                    calls.append((selected,models.read(self.root/'models/profile.json')['rules']['vehicle_duplicate_iou']))
                    if fail and len(calls)==1:raise RuntimeError('health failed')
                with patch.object(manager,'prepare_update',return_value={}),patch.object(manager,'validate_release',return_value=(body,{})),\
                     patch.object(manager,'stage',return_value=body),patch.object(manager,'perception_helper',return_value=models),\
                     patch.object(manager,'protected_state',side_effect=protected),patch.object(manager,'MaintenanceGate',return_value=lambda:'offroad'),\
                     patch.object(manager,'restart_check',side_effect=restart),patch.object(manager.os,'uname',return_value=SimpleNamespace(machine='aarch64')),\
                     patch.object(manager.os,'geteuid',return_value=0),\
                     patch.object(Path,'read_text',text),patch.object(manager.subprocess,'run',return_value=SimpleNamespace(returncode=0)),\
                     patch.object(models.shutil,'disk_usage',return_value=SimpleNamespace(free=10<<30)):
                    if fail:
                        with self.assertRaises(RuntimeError):manager.apply(self.root,'v2')
                        self.assertEqual(manager.state(self.root)['active'],'v1')
                        self.assertTrue(all(threshold==.8 for version,threshold in calls if version=='v1'))
                    else:
                        self.assertEqual(manager.apply(self.root,'v2')['active'],'v2')
                        self.assertEqual(models.status(self.root)['version'],'learn-1')
                        # Restore fixture for the failure subcase through the real rollback transaction.
                        staged=models.rollback_stage(self.root,'v1');models.swap(self.root,staged,'v2','v1')
                        models.durable(self.base/'selection.json',{'active':'v1'});models.settle(self.root,True)
                        data=self.base/'releases/v2/sidevision-data'
                        if data.exists(): data.rename(self.base/'releases/v1/sidevision-data')


if __name__=='__main__': unittest.main()
