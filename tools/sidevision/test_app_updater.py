"""Synthetic signed release and transaction tests; no services, GPU or network."""
import base64
import copy
import json
import gzip
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization
from . import app_updater as app


class UpdateTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix='app-update-'))
        self.home = self.root/'app-updater'; (self.home/'releases').mkdir(parents=True)
        (self.root/'tools/sidevision').mkdir(parents=True)
        (self.root/'tools/sidevision/requirements-live.txt').write_bytes(b'fixed-dependencies\n')
        self.key = Ed25519PrivateKey.generate()
        self.public = self.key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
        self.original = {'active':'baseline-installed','baseline':'baseline-installed','previous':None,'highest_sequence':0}
        app.durable(self.home/'selection.json',self.original)
        names = ['tools/__init__.py','tools/sidevision/__init__.py','tools/sidevision/device_setup.py',
                 'tools/sidevision/live.py','tools/sidevision/wifi_view.py','tools/sidevision/wifi_view.html',
                 'tools/sidevision/requirements-live.txt','LICENSE']
        self.files = {n:(b'fixed-dependencies\n' if n.endswith('requirements-live.txt') else b'# source\n') for n in names}

    def envelope(self, files=None, version='2026.12.03.1', sequence=1):
        files = self.files if files is None else files
        body={'schema':'sidevision-app-release-v1','version':version,'sequence':sequence,'platform':app.PLATFORM,
              'vehicle_control_enabled':False,'changes_models':False,
              'files':{n:{'data':base64.b64encode(b).decode(),'bytes':len(b),'sha256':app.digest(b)} for n,b in files.items()}}
        return self.sign(body)

    def sign(self,body):return {'body':body,'signature':base64.b64encode(self.key.sign(app.canonical(body))).decode()}

    def release_history(self):
        from . import mobile_manager as manager
        envelope = None
        for n in (1,2,3):
            envelope = self.envelope(version=f'v{n}',sequence=n)
            manager.stage(self.root,envelope,key=self.public,files_only=True)
        self.cache = self.home/'pending-release.json.gz'
        self.cache.write_bytes(gzip.compress(app.canonical(envelope)))
        self.folders = self.home/'releases'
        self.select = {**self.original,'active':'v3','previous':'v2','highest_sequence':3,
                       'completion':{'stage':'complete','completed_boot_id':'new','version':'v3'}}
        manager.durable(self.home/'selection.json',self.select)
        guard = patch.object(manager,'maintenance_sample',return_value='offroad')
        self.mode = guard.start();self.addCleanup(guard.stop)
        return manager

    def test_prune_success_keeps_active_previous_factory_and_learning_data(self):
        manager = self.release_history()
        baseline = self.folders/self.select['baseline'];baseline.mkdir()
        data = self.folders/'v3/sidevision-data';data.mkdir()
        (data/'corrections').write_bytes(b'keep')
        result = manager.prune_releases(self.root,self.public)
        self.assertEqual(result['removed'],1)
        self.assertTrue(result['complete'])
        self.assertEqual({f.name for f in self.folders.iterdir()},{'v2','v3',baseline.name})
        self.assertFalse(self.cache.exists())
        self.assertIsNone(manager.prune_releases(self.root,self.public))
        manager.verified_folder(self.root,'v2',self.public)
        manager.activate(self.root,'v2',2,lambda:None,check=lambda:None)
        self.assertEqual(manager.state(self.root)['previous'],'v3')
        self.assertEqual((self.folders/'v2/sidevision-data/corrections').read_bytes(),b'keep')

    def test_prune_waits_for_health_park_transaction_and_pending_download(self):
        manager = self.release_history()
        for fields in ({'completion':{'stage':'verifying_boot'}},{'transaction':{'before':self.original}},
                       {'completion':{'stage':'verification_failed'}},{'previous':None}):
            manager.durable(self.home/'selection.json',{**self.select,**fields})
            self.assertIsNone(manager.prune_releases(self.root,self.public))
        manager.durable(self.home/'selection.json',self.select)
        self.mode.return_value = 'stationary_speed'
        self.assertIsNone(manager.prune_releases(self.root,self.public))
        self.mode.return_value = 'offroad'
        manager.durable(self.home/'queued-install.json',{'version':'v4'})
        self.assertIsNone(manager.prune_releases(self.root,self.public))
        self.assertTrue(self.cache.exists())
        self.assertTrue((self.folders/'v1').exists())
        manager.durable(self.home/'queued-install.json',{})
        next_download = gzip.compress(app.canonical(self.envelope(version='v4',sequence=4)))
        self.cache.write_bytes(next_download)
        manager.prune_releases(self.root,self.public)
        self.assertEqual(self.cache.read_bytes(),next_download)

    def test_prune_refuses_unverified_rollback_copy(self):
        manager = self.release_history()
        (self.folders/'v2/LICENSE').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            manager.prune_releases(self.root,self.public)
        self.assertTrue(self.cache.exists())
        self.assertTrue((self.folders/'v1').exists())

    def test_prune_does_not_follow_links_or_delete_local_files(self):
        manager = self.release_history()
        old=self.folders/'v1'
        for i in range(4,8):
            manager.stage(self.root,self.envelope(version=f'v{i}',sequence=1),key=self.public,files_only=True)
        extra=old/'sidevision-data';extra.mkdir()
        (extra/'learning').write_bytes(b'keep')
        (self.folders/'v4/LICENSE').write_bytes(b'changed')
        (self.folders/'v5/other').write_bytes(b'untracked')
        (self.folders/'v6/LICENSE').unlink()
        (self.folders/'v6/LICENSE').symlink_to(self.folders/'v3/LICENSE')
        (self.folders/'v7/release.json').write_text('{}')
        (self.folders/'outside').symlink_to(self.folders/'v2',target_is_directory=True)
        result=manager.prune_releases(self.root,self.public)
        self.assertEqual(result['removed'],0)
        self.assertEqual(result['preserved'],6)
        self.assertEqual((extra/'learning').read_bytes(),b'keep')
        self.assertEqual((self.folders/'v4/LICENSE').read_bytes(),b'changed')
        self.assertTrue((self.folders/'outside').is_symlink())
        self.assertTrue((self.folders/'v6/LICENSE').is_symlink())
        self.assertTrue((self.folders/'v5/other').exists())

    def test_prune_retries_in_use_and_resumes_interrupted_delete(self):
        manager = self.release_history()
        with (self.folders/'v1/LICENSE').open('rb'):
            first=manager.prune_releases(self.root,self.public)
        self.assertFalse(first['complete'])
        self.assertTrue((self.folders/'v1/LICENSE').exists())
        interrupted=self.folders/'.retiring-v1'
        (self.folders/'v1').rename(interrupted)
        (interrupted/'LICENSE').unlink()
        second=manager.prune_releases(self.root,self.public)
        self.assertTrue(second['complete'])
        self.assertEqual(second['removed'],1)
        self.assertFalse(interrupted.exists())

    def test_automatic_cleanup_failure_cannot_block_updates(self):
        manager=self.release_history()
        with patch.object(manager,'automatic_enabled',return_value=False), \
             patch.object(manager,'prune_releases',side_effect=OSError('busy')) as prune:
            self.assertEqual(manager.auto_tick(self.root)['phase'],'disabled')
            prune.assert_called_once_with(self.root)

    def test_valid_release_and_tampered_signature(self):
        envelope=self.envelope();body,files=app.validate_release(envelope,self.public)
        self.assertEqual(files,self.files)
        envelope['body']['version']='tampered'
        with self.assertRaises(Exception):app.validate_release(envelope,self.public)

    def test_bounded_compressed_release(self):
        raw=app.canonical(self.envelope())
        self.assertEqual(app.decode_release(gzip.compress(raw)),json.loads(raw))
        with patch.object(app,'MAX_BYTES',100):
            with self.assertRaises(ValueError):app.decode_release(gzip.compress(b' '*101))

    def test_published_resident_release_retains_all_paired_contracts(self):
        from . import publish_app, mobile_manager
        source=self.root/'source'
        inputs=dict(self.files)
        for name in ('resident_inference.py','track_bridge.py','model_switch.py','mobile_manager.py',
                     'perception_updates.py','perception_benchmark.py'):
            inputs['tools/sidevision/'+name]=Path(__file__).with_name(name).read_bytes()
        for name,data in inputs.items():
            p=source/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
        key=self.root/'test.pem'
        key.write_bytes(self.key.private_bytes(serialization.Encoding.PEM,serialization.PrivateFormat.PKCS8,serialization.NoEncryption()))
        validation=dict(tests_passed=True,files={k:app.digest(v) for k,v in inputs.items()},native_commit='a'*40)
        with patch.object(app,'PUBLIC_KEY',self.public):
            publish_app.build(source,'2026.12.13.4',73,'test',validation,key,self.root)
        envelope=app.decode_release((self.root/'updates/releases/2026.12.13.4.json.gz').read_bytes())
        body,_=mobile_manager.validate_release(envelope,key=self.public)
        self.assertEqual(body['resident_protocol'],'sidevision-resident-v1')
        self.assertEqual(body['completion_policy'],mobile_manager.COMPLETION_POLICY)
        self.assertEqual(body['track_session_protocol'],'sidevision-track-session-v2')
        self.assertEqual(body['related_native_update']['commit'],'a'*40)
        self.assertEqual(body['related_native_update']['branch'],'carrot-wip-hybrid')
        self.assertFalse(body['vehicle_control_enabled'])
        report = self.root/'test-report.json'
        report.write_bytes(app.canonical({'passed':True}))
        spec = dict(schema='sidevision-perception-release-v1',version='learn-1',sequence=1,kind='rules',
                    profile=dict(schema='sidevision-profile-v1',revision=2,active_model=None,history=[],
                                 rules=dict(vehicle_duplicate_filter=True, vehicle_duplicate_iou=.8)),
                    validation=dict(passed=True,report_sha256=app.digest(report.read_bytes()),scope='Fixture'))
        with patch.object(app,'PUBLIC_KEY',self.public):
            publish_app.build(source,'2026.12.13.5',74,'test',validation,key,self.root,perception=spec,report=report)
            paired = app.decode_release((self.root/'updates/releases/2026.12.13.5.json.gz').read_bytes())
            self.assertEqual(paired['body']['related_native_update']['branch'],'carrot-wip-hybrid')
            report.write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError,'report'):
                publish_app.build(source,'2026.12.13.6',75,'test',validation,key,self.root,perception=spec,report=report)
        for channel,seq in [('channel.json',73),('perception-channel.json',74)]:
            entry = json.loads((self.root/'updates'/channel).read_bytes())
            self.assertEqual(mobile_manager.channel(entry,key=self.public)['release']['sequence'],seq)
        learned=app.decode_release((self.root/'updates/releases/2026.12.13.5.json.gz').read_bytes())
        with self.assertRaises(ValueError):app.validate_release(learned,key=self.public)
        self.assertEqual(mobile_manager.validate_release(learned,key=self.public)[0]['perception'],spec)
        del inputs['tools/sidevision/resident_inference.py']
        with self.assertRaisesRegex(ValueError,'resident_protocol'):
            publish_app.compatibility(inputs,validation)

    def test_rejects_unsafe_or_non_application_files(self):
        for name in ['../outside.py','/absolute.py','tools/sidevision/../boot.py','tools/jetlink/server.py',
                     'tools/sidevision/settings.json','tools/sidevision/model.onnx','tools/sidevision//a.py']:
            with self.subTest(name=name),self.assertRaises(ValueError):app.validate_release(self.envelope({**self.files,name:b'x'}),self.public)

    def test_file_checksum_and_size(self):
        for field,value in [('sha256','0'*64),('bytes',100)]:
            body=self.envelope()['body'];body['files']['LICENSE'][field]=value
            with self.assertRaises(ValueError):app.validate_release(self.sign(body),self.public)

    def test_platform_and_control_scope(self):
        for field,value in [('platform',{}),('vehicle_control_enabled',True),('changes_models',True),('sequence',0)]:
            body=self.envelope()['body'];body[field]=value
            with self.assertRaises(ValueError):app.validate_release(self.sign(body),self.public)

    def test_channel_trust_and_location(self):
        body={'schema':'sidevision-app-channel-v1','release':{'version':'v1','sequence':1,'bytes':10,
              'sha256':'a'*64,'url':app.BASE_URL+'updates/releases/v1.json'}}
        self.assertEqual(app.channel(self.sign(body),self.public),body)
        for url in ['http://example.com/x',app.BASE_URL+'../x',app.BASE_URL+'%2e%2e/x','https://raw.githubusercontent.com/other/repo/a']:
            bad=copy.deepcopy(body);bad['release']['url']=url
            with self.assertRaises(ValueError):app.channel(self.sign(bad),self.public)

    def test_stage_and_changed_content_rejected(self):
        with patch.object(app.subprocess,'run'):
            body=app.stage(self.root,self.envelope(),self.public)
        target=app.folder(self.root,body['version'])
        self.assertTrue((target/'tools/sidevision/live.py').exists())
        app.verified_folder(self.root,body['version'],self.public)
        (target/'LICENSE').write_bytes(b'changed')
        with self.assertRaises(ValueError):app.verified_folder(self.root,body['version'],self.public)

    def test_dependency_change_rejected_before_staging(self):
        files={**self.files,'tools/sidevision/requirements-live.txt':b'new-library'}
        with self.assertRaises(ValueError):app.stage(self.root,self.envelope(files),self.public)
        self.assertEqual(list((self.home/'releases').iterdir()),[])

    def test_dependency_line_endings_and_comments_are_compatible(self):
        (self.root/'tools/sidevision/requirements-live.txt').write_bytes(b'# local format\r\nfixed-dependencies\r\n')
        with patch.object(app.subprocess,'run'):
            result=app.stage(self.root,self.envelope(),self.public)
        self.assertEqual(result['version'],'2026.12.03.1')

    def test_successful_activation_retains_previous(self):
        for name in ('baseline-installed','v1'):(self.home/'releases'/name).mkdir()
        calls=[]
        with app.update_lock(self.root):
            result=app.activate(self.root,'v1',1,lambda:calls.append('restart'),check=lambda:None,clock=lambda:'boot')
        self.assertEqual(result['active'],'v1');self.assertEqual(result['previous'],'baseline-installed')
        self.assertEqual(calls,['restart']);self.assertNotIn('transaction',app.state(self.root))

    def test_health_failure_rolls_back_and_restarts_previous(self):
        for name in ('baseline-installed','v1'):(self.home/'releases'/name).mkdir()
        calls=[]
        def restart():
            calls.append(app.state(self.root)['active'])
            if len(calls)==1:raise RuntimeError('health failed')
        with app.update_lock(self.root),self.assertRaises(RuntimeError):
            app.activate(self.root,'v1',1,restart,check=lambda:None,clock=lambda:'boot')
        self.assertEqual(app.state(self.root),self.original)
        self.assertEqual(calls,['v1','baseline-installed'])

    def test_onroad_before_activation_changes_nothing(self):
        calls=[]
        def onroad():raise RuntimeError('onroad')
        with self.assertRaises(RuntimeError):app.activate(self.root,'v1',1,lambda:calls.append(1),check=onroad)
        self.assertEqual(app.state(self.root),self.original);self.assertEqual(calls,[])

    def test_onroad_transition_restores_pointer_without_restart(self):
        for name in ('baseline-installed','v1'):(self.home/'releases'/name).mkdir()
        checks=[];restarts=[]
        def check():
            checks.append(1)
            if len(checks)>1:raise RuntimeError('onroad')
        with self.assertRaises(RuntimeError):app.activate(self.root,'v1',1,lambda:restarts.append(1),check=check,clock=lambda:'boot')
        self.assertEqual(app.state(self.root),self.original);self.assertEqual(restarts,[])

    def test_interrupted_or_rebooted_transaction_uses_previous(self):
        app.durable(self.home/'selection.json',{**self.original,'active':'v1','transaction':{'before':self.original,'boot_id':'boot'}})
        self.assertEqual(app.selected(self.root,current_boot='boot',running=True),'v1')
        self.assertEqual(app.selected(self.root,current_boot='boot',running=False),'baseline-installed')
        self.assertEqual(app.selected(self.root,current_boot='new-boot',running=True),'baseline-installed')

    def test_rejects_links_before_read(self):
        target=self.root/'original';target.write_text('preserve')
        link=self.root/'linked';link.symlink_to(target)
        with self.assertRaises(ValueError):app.read_json(link)
        self.assertEqual(target.read_text(),'preserve')


if __name__=='__main__':unittest.main()
