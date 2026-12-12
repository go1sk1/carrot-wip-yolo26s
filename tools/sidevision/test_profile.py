import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from .core import sha256
from .profile import (defaults, load_profile, write_profile, resolve_model, activate,
                      adoption_decision, filter_detections, export_bundle, set_duplicate_filter)


class ProfileTest(unittest.TestCase):
    def setUp(self):
        # Retained under the caller's registered disposable root for audited cleanup.
        self.root = Path(tempfile.mkdtemp(prefix='profile-', dir=os.environ.get('SIDEVISION_TEST_ROOT')))
        self.path = self.root/'profile.json'
        self.model = self.root/'candidate.pt'
        self.model.write_bytes(b'fake-model-for-manifest-tests-only')
        self.result = {'model':str(self.model), 'sha256':sha256(self.model),
                       'metrics':{'metrics/mAP50-95(B)':.6},
                       'previous_metrics':{'metrics/mAP50-95(B)':.5}}

    def test_vehicle_duplicates_keep_highest_confidence_without_erasing_trucks(self):
        car = {'class_id':2, 'confidence':.9, 'box':[0,0,100,100]}
        truck = {'class_id':7, 'confidence':.7, 'box':[1,1,101,101]}
        separate = {**truck, 'box':[150,0,250,100]}
        person = {**car, 'class_id':0}
        rules = defaults()['rules']
        self.assertEqual(filter_detections([truck, car, separate, person],rules), [car,separate,person])
        stronger_truck = {**truck,'confidence':.99}
        self.assertEqual(filter_detections([car,stronger_truck],rules),[stronger_truck])
        self.assertEqual(filter_detections([car,truck],{**rules,'vehicle_duplicate_filter':False}),[car,truck])

    def test_activation_and_hash_enforcement(self):
        self.assertTrue(activate(self.result,self.path)['applied'])
        self.assertEqual(resolve_model('auto',self.path)[0],str(self.model.resolve()))
        self.model.write_bytes(b'changed')
        with self.assertRaises(ValueError): resolve_model('auto',self.path)

    def test_failed_metrics_and_regression_preserve_active_model(self):
        activate(self.result,self.path)
        before = self.path.read_bytes()
        for score in [.4,0,float('nan')]:
            result = {**self.result, 'metrics':{'metrics/mAP50-95(B)':score}}
            self.assertFalse(activate(result,self.path,self.result['sha256'])['applied'])
            self.assertEqual(self.path.read_bytes(),before)
        self.assertFalse(adoption_decision({})[0])

    def test_concurrent_model_change_rejects_stale_activation(self):
        activate(self.result,self.path)
        self.assertFalse(activate(self.result,self.path,expected_active_sha=None)['applied'])

    def test_rules_accumulate_and_validate(self):
        activate(self.result,self.path)
        set_duplicate_filter(False,self.path)
        data = load_profile(self.path)
        self.assertFalse(data['rules']['vehicle_duplicate_filter'])
        self.assertEqual(len(data['history']),2)
        data['rules']['unknown_rule']=True
        write_profile(data,self.path)
        with self.assertRaises(ValueError): load_profile(self.path)

    def test_portable_bundle_keeps_rules_model_and_code(self):
        activate(self.result,self.path)
        set_duplicate_filter(False,self.path)
        target = export_bundle(self.root/'bundle.zip',self.path)
        with zipfile.ZipFile(target) as archive:
            profile = json.loads(archive.read('profile.json'))
            self.assertEqual(profile['active_model']['path'],'model.pt')
            self.assertFalse(profile['rules']['vehicle_duplicate_filter'])
            self.assertEqual(archive.read('model.pt'),self.model.read_bytes())
            self.assertIn('tools/sidevision/profile.py',archive.namelist())
            self.assertFalse(json.loads(archive.read('manifest.json'))['contains_training_corpus'])
        with self.assertRaises(FileExistsError): export_bundle(target,self.path)

    def test_training_completion_activates_then_rejects_regression(self):
        from .training import train_model
        activate(self.result,self.path)
        image, label = self.root/'image.png', self.root/'label.txt'
        image.write_bytes(b'test-image'); label.write_text('0 .5 .5 .1 .1')
        dataset = {'pairs':[(image,label)], 'source_hashes':{'test'},
                   'document':{'frames':[{'annotation_origin':'user_edited'}]}}
        score = [.7]
        from .dataset import CLASSES
        class FakeYOLO:
            names = dict(enumerate(name for key,name in CLASSES.items() if key != 80))
            def __init__(self,path): self.path = Path(path)
            def add_callback(self,*args): pass
            def train(self,**kwargs):
                best = Path(kwargs['project'])/'fit/weights/best.pt'
                best.parent.mkdir(parents=True); best.write_bytes(b'new-model'+str(score[0]).encode())
                self.trainer = SimpleNamespace(best=best)
            def val(self,**kwargs):
                value = score[0] if kwargs['name']=='validation' else .6
                return SimpleNamespace(results_dict={'metrics/mAP50-95(B)':value})
        config = {'epochs':1,'batch':1,'imgsz':64,'device':'cpu','separate_drive_confirmed':True,
                  'cumulative':False,'train_dataset':'train','validation_dataset':'val',
                  'model':str(self.model),'profile_path':str(self.path)}
        with patch('tools.sidevision.training.inspect_dataset',return_value=dataset), \
             patch('tools.sidevision.training.check_separation'), \
             patch.dict('sys.modules',{'ultralytics':SimpleNamespace(YOLO=FakeYOLO)}):
            first = train_model({**config,'output':str(self.root/'accepted')})
            self.assertTrue(first['activation']['applied'])
            applied = load_profile(self.path)['active_model']
            self.assertEqual(applied['sha256'],first['sha256'])
            score[0] = .4
            second = train_model({**config,'output':str(self.root/'regressed')})
            self.assertFalse(second['activation']['applied'])
            self.assertEqual(load_profile(self.path)['active_model'],applied)


if __name__ == '__main__':
    unittest.main()
