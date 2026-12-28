"""No driving or network required. Use a synthetic validator for isolated storage tests."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from openpilot.selfdrive.turnlab import (assist_contract, configure, configure_assist, inference, profile_inbox as inbox,
                                         profile_api as api, profile_history as history, runtime)


@unittest.skipUnless(os.name=='posix','owner-only device storage')
class HistoryTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name).resolve()
        self.root = self.work/'models'
        def validator(root,digest):
            data = inference._private(root/(digest+'.npz'),1024)
            if hashlib.sha256(data).hexdigest()!=digest or not data.startswith(b'mock-'):
                raise ValueError('incompatible')
            return {}
        patched = patch.object(inference,'load_model',validator)
        patched.start()
        self.addCleanup(patched.stop)
        self.a = self.add('A')
        configure_assist.configure(self.root,enabled=True,left=45,right=30)
        # Migrate a device that predates the history feature.
        (self.root/history.HISTORY).unlink()

    def add(self,name,approve=False):
        file = self.work/'net'
        file.write_bytes(('mock-'+name).encode())
        file.chmod(0o600)
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
        configure.configure(self.root,weights=file,digest=digest,left=52,right=32)
        if approve:
            configure_assist.configure(self.root,enabled=True,left=45,right=30)
        return digest

    def call(self,action,**data):
        return api.reply(dict(action=action,**data),self.root,lambda:lambda:None)

    def prepare(self,target):
        return self.call('prepare',revision=self.call('list')['revision'],target=target)

    def confirm(self,req):
        code = json.loads((self.root/api.CHALLENGE).read_text())['code']
        return self.call('confirm',ticket=req['ticket'],code=code)

    def packet(self,data=b'mock-new',ms=1798445593673):
        info = dict(format=5,ms=ms,id=hashlib.sha256(data).hexdigest(),bytes=len(data),
                    drives=3,turns=15,paired=546,courses=1200,
                    comparison=dict(previous=self.a,before=1.53,after=1.48))
        return runtime.encode(info)+data

    def test_pc_offer_is_separate_until_owner_review_and_round_trip(self):
        packet = self.packet()
        old = self.call('list')
        # Receiving a file cannot take the observer lock or change the live model.
        with runtime.exclusive(self.root):
            self.assertEqual(inbox.receive(self.root,packet),'ready')
        self.assertEqual(inbox.receive(self.root,packet),'ready')
        snapshot = self.call('list')
        target = snapshot['pc']['id']
        self.assertEqual(snapshot['models'],old['models'])
        self.assertEqual(snapshot['latest'],self.a)
        self.assertFalse((self.root/(target+'.npz')).exists())
        self.assertEqual(assist_contract.profile(self.root)['sha256'],self.a)
        req = self.prepare(target)
        code = json.loads((self.root/api.CHALLENGE).read_text())['code']
        self.assertEqual(self.call('confirm',ticket=req['ticket'],code=str((int(code)+1)%1000000).zfill(6))['error'],'wrong_code')
        self.assertEqual(self.call('list'),snapshot)
        updated = self.confirm(self.prepare(target))
        self.assertIsNone(updated['pc'])
        self.assertFalse((self.root/inbox.PENDING).exists())
        self.assertEqual(updated['current'],target)
        self.assertEqual(updated['latest'],target)
        self.assertEqual(assist_contract.profile(self.root)['left_kph'],45)
        self.assertEqual(inference.settings(self.root)['left_kph'],52)
        self.assertEqual(inbox.receive(self.root,packet),'current')
        self.assertEqual(self.confirm(self.prepare(self.a))['current'],self.a)
        self.assertEqual(inbox.receive(self.root,packet),'registered')
        self.assertIsNone(self.call('list')['pc'])
        self.assertEqual(self.confirm(self.prepare(target))['current'],target)

    def test_description_survives_restore_and_bad_metadata_cannot_disable_rollback(self):
        info,raw = inbox.unpack(self.packet())
        info.update(commit='c'*40,training=dict(frames=319619,holdout=144,wheel1=[16.2,15.8]))
        self.assertEqual(inbox.receive(self.root,runtime.encode(info)+raw),'ready')
        first = self.confirm(self.prepare(info['id']))
        self.assertEqual(first['models'][0]['details'],info)
        self.assertFalse((self.root/inbox.PENDING).exists())
        for digest in (self.a,info['id']):
            state = self.confirm(self.prepare(digest))
            self.assertEqual(state['models'][0]['details'],info)
            self.assertEqual(state['models'][0]['bytes'],len(raw))
        path = self.root/(info['id']+'.training.json')
        path.write_bytes(runtime.encode(dict(info,training={'frames':-1})))
        self.assertNotIn('details',self.call('list')['models'][0])
        self.assertEqual(self.confirm(self.prepare(self.a))['current'],self.a)
        inbox.restore_info(self.root,info)
        self.assertEqual(self.call('list')['models'][0]['details'],info)
        self.assertEqual(self.call('list')['current'],self.a)

    def test_cli_does_not_lose_pairing_errors_to_a_second_module_import(self):
        # python -m loads profile_api as __main__, distinct from an import by name.
        import importlib.util
        spec = importlib.util.spec_from_file_location(api.__package__+'.cli_entry',api.__file__)
        entry = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(entry)
        request = dict(action='authorize',key='a'*64,revision='b'*64,target='c'*64)
        self.assertEqual(entry.reply(request,self.root,lambda:lambda:None)['error'],'pair_required')
        request = dict(action='signed',ticket='a'*32,signature='',packet='')
        self.assertEqual(entry.reply(request,self.root,lambda:lambda:None)['error'],'expired')

    def test_paired_offline_model_signature_replay_and_older_first_import(self):
        from cryptography.hazmat.primitives import hashes,serialization as ser
        from cryptography.hazmat.primitives.asymmetric import ec,padding,rsa
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from openpilot.selfdrive.turnlab import paired_models as mobile
        phone = rsa.generate_private_key(public_exponent=65537,key_size=2048)
        pc = ec.generate_private_key(ec.SECP256R1())
        def public(key):
            return mobile.b64(key.public_key().public_bytes(ser.Encoding.DER,ser.PublicFormat.SubjectPublicKeyInfo))
        aes = AESGCM.generate_key(256)
        trust = dict(reader='test',repo='test',aes=mobile.b64(aes),verify=public(pc))
        runtime.replace(self.root/mobile.TRUST,trust)
        first = self.call('bind',key=public(phone))
        self.assertNotIn('code',first)
        code = json.loads((self.root/api.CHALLENGE).read_bytes())['code']
        result = self.call('bindconfirm',ticket=first['ticket'],code=code)
        key = phone.decrypt(mobile.binary(result['wrapped']),padding.OAEP(
            mgf=padding.MGF1(hashes.SHA1()),algorithm=hashes.SHA256(),label=None))
        sealed = mobile.binary(result['sealed'])
        reader = json.loads(AESGCM(key).decrypt(sealed[:12],sealed[12:],result['binding'].encode()))
        self.assertEqual(reader,{k:trust[k] for k in ('reader','repo','verify')})
        self.assertEqual(self.prepare(self.a)['error'],'pair_required')
        def select(digest, packet=b''):
            rev = self.call('list')['revision']
            ticket = self.call('authorize',revision=rev,target=digest,key=result['binding'])['ticket']
            challenge = '\n'.join(('carrot-select-v1',ticket,rev,digest,mobile.sha(packet))).encode()
            sig = phone.sign(challenge,padding.PKCS1v15(),hashes.SHA256())
            return dict(ticket=ticket,signature=mobile.b64(sig),packet=mobile.b64(packet))
        def offer(data,ms):
            header,raw = self.packet(data,ms).split(b'\n',1)
            nonce = os.urandom(12)
            content = header+b'\n'+nonce+AESGCM(aes).encrypt(nonce,raw,header)
            signature = pc.sign(mobile.CONTEXT+content,ec.ECDSA(hashes.SHA256()))
            return mobile.sha(raw), b'c'*40+b'\n'+mobile.b64(signature).encode()+b'\n'+content
        newest, packet = offer(b'mock-cloud',1798445593673)
        broken = packet[:-1]+bytes([packet[-1]^1])
        self.assertEqual(self.call('signed',**select(newest,broken))['error'],'invalid')
        request = select(newest,packet)
        self.assertEqual(self.call('signed',**dict(request,packet=mobile.b64(broken)))['error'],'invalid')
        self.assertEqual(self.call('list')['current'],self.a)
        state = self.call('signed',**request)
        self.assertEqual(state['current'],newest)
        self.assertEqual(state['models'][0]['details']['commit'],'c'*40)
        self.assertEqual(self.call('signed',**request)['error'],'expired')
        older, packet = offer(b'mock-older',1798445593672)
        rolled = self.call('signed',**select(older,packet))
        self.assertEqual(rolled['latest'],newest)
        self.assertEqual(rolled['current'],older)
        latest = self.call('signed',**select(newest))
        self.assertEqual(latest['current'],newest)
        self.assertEqual(latest['models'][0],state['models'][0])

    def test_pc_verification_and_newer_result_expire_old_approval(self):
        first = self.packet()
        inbox.receive(self.root,first)
        original = self.call('list')
        req = self.prepare(original['pc']['id'])
        for wrong in [first[:-1], self.packet(b'not-v5',1798445593674), b'{}\nraw', first.replace(b'"format":5',b'"format":4')]:
            with self.assertRaises(ValueError):
                inbox.receive(self.root,wrong)
        self.assertEqual(self.call('list'),original)
        self.assertEqual(inbox.receive(self.root,self.packet(b'mock-other',1798445593674)),'ready')
        self.assertEqual(inbox.receive(self.root,first),'older')
        self.assertEqual(self.confirm(req)['error'],'outdated')
        self.assertEqual(self.call('list')['current'],self.a)
        (self.root/inbox.PENDING).write_bytes(b'corrupt')
        self.assertTrue(self.call('list')['pc_error'])
        self.assertIsNone(self.call('list')['pc'])
        self.assertEqual(inbox.receive(self.root,first),'ready')

    def test_pc_preserves_observation_only_and_refuses_linked_or_busy_storage(self):
        configure_assist.configure(self.root,enabled=False)
        with inbox.exclusive(self.root):
            with self.assertRaises(BlockingIOError):
                inbox.receive(self.root,self.packet())
            self.assertEqual(self.call('list')['error'],'busy')
        link = self.root/inbox.PENDING
        link.symlink_to(self.root/'observer.json')
        with self.assertRaises(OSError):
            inbox.receive(self.root,self.packet())
        link.unlink()
        inbox.receive(self.root,self.packet())
        result = self.confirm(self.prepare(self.call('list')['pc']['id']))
        self.assertFalse(result['assisted'])
        self.assertFalse(result['models'][0]['approved'])
        self.assertFalse((self.root/'assist.json').exists())

    def test_pc_confirm_during_change_recovers_original_settings(self):
        inbox.receive(self.root,self.packet())
        snapshot = self.call('list')
        req = self.prepare(snapshot['pc']['id'])
        entry = json.loads((self.root/api.CHALLENGE).read_text())
        def stopped():
            raise api.Refused('offroad')
        result = api.reply(dict(action='confirm',ticket=req['ticket'],code=entry['code']),self.root,lambda:stopped)
        self.assertEqual(result['error'],'offroad')
        self.assertEqual(self.call('list'),snapshot)
        self.assertEqual(assist_contract.profile(self.root)['sha256'],self.a)
        self.assertEqual(self.confirm(self.prepare(snapshot['pc']['id']))['current'],snapshot['pc']['id'])

    def test_migration_back_and_latest_preserve_limits_and_registration_order(self):
        legacy = self.call('list')
        self.assertTrue(legacy['models'][0]['legacy'])
        b = self.add('B',True)
        c = self.add('C',True)
        original = self.call('list')
        self.assertEqual([m['id'] for m in original['models']],[c,b,self.a])
        for target in [self.a,b,c]:
            req = self.prepare(target)
            self.assertNotIn('code',req)
            self.assertEqual(self.prepare(target)['error'],'pending')
            result = self.confirm(req)
            self.assertEqual(result['current'],target)
            self.assertEqual(result['latest'],c)
            self.assertEqual(result['models'],original['models'])
            self.assertEqual(assist_contract.profile(self.root)['sha256'],target)
            self.assertEqual(assist_contract.profile(self.root)['left_kph'],45)
            self.assertEqual(inference.settings(self.root)['right_kph'],32)
            self.assertEqual(self.call('confirm',ticket=req['ticket'],code='000000')['error'],'expired')
        self.add('B',True)
        self.assertEqual(self.call('list')['models'],original['models'])
        self.assertEqual(len(list(self.root.glob('*.npz'))),3)

    def test_owner_approval_is_separate_and_disabled_stays_disabled(self):
        b = self.add('B')
        self.assertEqual(self.call('list')['error'],'approval')
        self.add('C',True)
        self.assertEqual(self.prepare(b)['error'],'invalid')
        configure_assist.configure(self.root,enabled=False)
        self.assertEqual(self.confirm(self.prepare(b))['current'],b)
        self.assertFalse((self.root/'assist.json').exists())

    def test_no_unregistered_or_corrupted_target_and_no_live_change(self):
        self.add('B',True)
        with runtime.exclusive(self.root):
            self.assertEqual(self.call('list')['error'],'busy')
        self.assertEqual(self.prepare('../model')['error'],'invalid')
        self.assertEqual(self.prepare('c'*64)['error'],'invalid')
        req = self.prepare(self.a)
        path = self.root/(self.a+'.npz')
        path.write_bytes(b'changed')
        # Size is now part of the visible snapshot. A size change invalidates
        # the approval before loading, same-size corruption fails validation.
        self.assertEqual(self.confirm(req)['error'],'outdated')
        path.write_bytes(b'mock-A')
        req = self.prepare(self.a)
        path.write_bytes(b'mock-X')
        self.assertEqual(self.confirm(req)['error'],'invalid')
        path.unlink()
        path.symlink_to(self.work/'net')
        self.assertFalse(self.call('list')['models'][-1]['available'])
        self.assertEqual(self.prepare(self.a)['error'],'invalid')

    def test_wrong_code_cancel_stale_revision_timeout_and_boot(self):
        b = self.add('B',True)
        req = self.prepare(self.a)
        code = json.loads((self.root/api.CHALLENGE).read_text())['code']
        bad = str((int(code)+1)%1000000).zfill(6)
        self.assertEqual(self.call('confirm',ticket=req['ticket'],code=bad)['error'],'wrong_code')
        self.assertFalse((self.root/api.CHALLENGE).exists())
        req = self.prepare(self.a)
        self.assertTrue(self.call('cancel',ticket=req['ticket'])['cancelled'])
        req = self.prepare(self.a)
        configure.configure(self.root,left=51)
        self.assertEqual(self.confirm(req)['error'],'outdated')
        req = self.prepare(self.a)
        self.assertIsNone(api.pending(self.root,'different-boot'))
        with patch.object(api,'clock',return_value=api.clock()+61*10**9):
            self.assertEqual(self.confirm(req)['error'],'expired')
        self.assertEqual(self.call('list')['current'],b)

    def test_interruption_and_ignition_race_rollback(self):
        b = self.add('B',True)
        original = self.call('list')
        checks = []
        def check():
            checks.append(True)
            if len(checks)==2:
                raise api.Refused('offroad')
        with runtime.exclusive(self.root):
            with self.assertRaises(api.Refused):
                history.activate(self.root,original['revision'],self.a,check)
        self.assertEqual(self.call('list'),original)
        self.assertEqual(assist_contract.profile(self.root)['sha256'],b)
        old = inference.settings(self.root)
        runtime.replace(self.root/history.JOURNAL,{'observer.json':old})
        runtime.replace(self.root/'observer.json',dict(old,sha256=self.a))
        with self.assertRaises(ValueError):
            assist_contract.profile(self.root)
        self.assertEqual(self.call('list'),original)
        self.assertFalse((self.root/history.JOURNAL).exists())


class GateTest(unittest.TestCase):
    def test_requires_fresh_ignition_and_stopped_controls(self):
        now = 20_000_000_000
        class Signals(dict):
            valid = {k:True for k in ('deviceState','managerState','pandaStates')}
            logMonoTime = dict(deviceState=now,managerState=now,pandaStates=now,carControl=0,selfdriveState=0)
        board = NS(pandaType='tres',ignitionLine=False,ignitionCan=False,controlsAllowed=False)
        procs = [NS(name=k,running=False,shouldBeRunning=False) for k in api.STOPPED]
        signals = Signals(deviceState=NS(started=False),pandaStates=[board],managerState=NS(processes=procs))
        params = NS(get_bool=lambda k:k=='IsOffroad')
        api.require_parked(signals,params,now)
        for obj,attr in [(board,'ignitionCan'),(board,'ignitionLine'),(board,'controlsAllowed'),
                         (signals['deviceState'],'started'),(procs[0],'running'),(procs[1],'shouldBeRunning')]:
            with patch.object(obj,attr,True),self.assertRaises(api.Refused):
                api.require_parked(signals,params,now)
        for topic in signals.logMonoTime:
            with patch.dict(signals.logMonoTime,{topic:0 if topic in signals.valid else now}),self.assertRaises(api.Refused):
                api.require_parked(signals,params,now)
        signals['pandaStates'] = []
        with self.assertRaises(api.Refused):
            api.require_parked(signals,params,now)
