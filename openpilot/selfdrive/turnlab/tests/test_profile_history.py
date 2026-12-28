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

from openpilot.selfdrive.turnlab import (assist_contract, configure, configure_assist, inference,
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
