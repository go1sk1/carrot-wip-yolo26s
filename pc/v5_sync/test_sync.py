"""Synthetic training folders and mock transports. No vehicle or credentials needed."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import sync


class PCTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.store = self.home/'자동수집'
        self.state = self.home/'status.json'
        self.session = '20261227-213251-955148'
        self.data = b'private weights'
        self.parent = sync.sha(b'base')
        self.model = sync.sha(self.data)
        self.folder = self.store/'경로재학습'/self.session/self.parent
        self.folder.mkdir(parents=True)
        self.pointer = self.folder/'current-v5.json'
        self.file = self.folder/f'fusion_path_{self.model}.npz'
        self.file.write_bytes(self.data)
        self.rec = dict(format=5, result=self.session, parent_sha256=self.parent, sha256=self.model,
                        created='2026-12-28T17:13:13.673210', bytes=len(self.data), drives=3,
                        turns=15, manual=70, paired=65)
        self.pointer.write_bytes(sync.encode(self.rec))
        self.source = self.store/'학습결과'/self.session
        self.source.mkdir(parents=True)
        (self.source/'fusion.npz').write_bytes(b'base')
        summary = dict(manual=True, automatic=True, assist=0, records=[], folds=3, routes=3, samples=70, turns=15,
                       models={'결합':dict(file='fusion.npz', sha256=self.parent)})
        (self.source/'summary.json').write_bytes(sync.encode(summary))
        self.cfg = dict(store=str(self.store), pin_alias='192.168.1.2', ssh_host='paired',
                        ssh_config=str(self.home/'자동수집.json'), direct=['unit.local'], relay='192.168.1.7')
        (self.home/'자동수집.json').write_bytes(sync.encode(self.cfg))
        self.sent = []

    def deliver(self, cfg, data):
        self.sent.append(data)
        return 'ready'

    def run_job(self, **kwargs):
        return sync.run(self.home, self.state, deliver=self.deliver, **kwargs)

    def test_new_v5_minimal_private_packet_and_duplicate_suppression(self):
        result = self.run_job()
        self.assertEqual(result['status'], 'ready')
        header, data = self.sent[0].split(b'\n', 1)
        self.assertEqual(data, self.data)
        self.assertNotIn(self.session.encode(), header)
        self.assertNotIn(b'ssh', header)
        self.assertEqual(json.loads(header)['ms'], 1798445593673)
        sync.write_status(self.state, result)
        self.assertEqual(self.run_job(), result)
        self.assertEqual(len(self.sent), 1)
        self.run_job(force=True)
        self.assertEqual(len(self.sent), 2)

    def test_waits_for_final_job_and_ignores_unselected_output(self):
        job = self.home/'가상비교상태.json'
        info = dict(result=self.session, action='run', state='running', motion=self.model, parent=self.parent)
        for phase in ('running', 'cancelled', 'error'):
            job.write_bytes(sync.encode(dict(info, state=phase)))
            self.assertEqual(self.run_job()['status'], 'waiting')
        job.write_bytes(sync.encode(dict(info, state='done', motion='a'*64)))
        self.assertEqual(self.run_job()['status'], 'waiting')
        job.write_bytes(sync.encode(dict(info, state='done')))
        self.assertEqual(self.run_job(inspect=True)['id'], self.model)
        self.pointer.rename(self.folder/'current.json')
        self.assertEqual(self.run_job()['status'], 'waiting')
        self.assertEqual(self.sent, [])

    def test_cloud_precedes_offline_device_and_propagates_commit(self):
        (self.home/'publisher.dpapi').touch()
        with patch('publisher.publish',return_value='f'*40) as publish:
            def offline(cfg, raw):
                publish.assert_called_once()
                self.assertEqual(json.loads(raw.split(b'\n',1)[0])['commit'],'f'*40)
                raise ConnectionError()
            result = sync.run(self.home,self.state,deliver=offline)
            self.assertEqual(result['status'],'github_ready')
            self.assertEqual(result['commit'],'f'*40)

    def test_sealed_model_roundtrip_and_tamper_rejection(self):
        import publisher
        from cryptography.exceptions import InvalidSignature
        config = dict(aes=publisher.b64(os.urandom(32)))
        key = publisher.ec.generate_private_key(publisher.ec.SECP256R1())
        raw = sync.packet(self.store,next(sync.offers(self.store)))
        packet = publisher.seal(config,key,raw)
        self.assertNotIn(self.data,packet)
        self.assertEqual(publisher.open_packet(config,key,packet),raw)
        with self.assertRaises(InvalidSignature):
            publisher.open_packet(config,key,packet+b'x')

    def test_no_partial_damaged_wrong_version_or_path_input(self):
        for change in (dict(format=4), dict(sha256='../oops'), dict(result='other'), dict(paired=0),
                       dict(bytes=100), dict(balance={'format':'bad'})):
            self.pointer.write_bytes(sync.encode(dict(self.rec, **change)))
            with self.assertRaises(ValueError):
                self.run_job()
        self.pointer.write_bytes(sync.encode(self.rec))
        self.file.write_bytes(b'wrong')
        with self.assertRaises(ValueError):
            self.run_job()
        self.assertEqual(self.sent, [])

    def test_no_source_changes_while_packaging(self):
        offer = next(sync.offers(self.store))
        self.pointer.write_bytes(sync.encode(dict(self.rec, drives=8)))
        with self.assertRaisesRegex(ValueError, 'changed'):
            sync.packet(self.store, offer)

    def make_balanced(self, versioned=False):
        tag = dict(format='v5-balance-1', courses=1200, previous='d'*64)
        source = sync.sha((self.source/'summary.json').read_bytes())
        meta = dict(source=source, session=self.session)
        out = self.store/'실측가상비교'/self.session/self.model
        splits = self.folder/'분리검증'/self.model
        score = {'previous': {'position3': 1.5}, 'merged': {'position3': 1.4}}
        report = dict(meta, previous=tag['previous'], merged=self.model, bytes=len(self.data), parent=self.parent,
                      recorded={'scores': {'joint': {'all': {'values': score}}}})
        if versioned:
            tag.update(layout='folds-2', basis='metadrive-19-v1')
            report['fold_basis'] = dict(method=tag['basis'])
            out = out/'folds-2'
            splits = splits/'folds-2'
            score['merged']['position3'] = 1.2
        out.mkdir(parents=True)
        tag['files'] = {}
        for name in ['평가.json', '회전별비교.csv', 'v5균형학습.html']:
            body = sync.encode(report) if name == '평가.json' else b'record'
            (out/name).write_bytes(body)
            tag['files'][name] = sync.sha(body)
        splits.mkdir(parents=True)
        folds = {}
        for i in range(1,4):
            (splits/f'group-{i}.npz').write_bytes(b'fold')
            folds[str(i)] = dict(train=[f'other-{i}'], excluded=[str(i)], sha256=sync.sha(b'fold'))
        manifest = sync.encode(dict(meta, model=self.model, base=self.parent, folds=folds))
        (splits/'목록.json').write_bytes(manifest)
        tag['validation'] = sync.sha(manifest)
        self.pointer.write_bytes(sync.encode(dict(self.rec, balance=tag)))
        return out, splits, tag

    def test_balanced_model_requires_intact_cross_validation_reports(self):
        _, splits, _ = self.make_balanced()
        self.assertEqual(self.run_job(inspect=True)['comparison']['after'], 1.4)
        (splits/'group-2.npz').write_bytes(b'damaged')
        with self.assertRaises(ValueError):
            self.run_job()
        self.assertFalse(self.sent)

    def test_rechecked_folds_choose_only_the_declared_evidence(self):
        self.make_balanced()
        out, splits, tag = self.make_balanced(True)
        self.assertEqual(self.run_job(inspect=True)['comparison']['after'], 1.2)
        for change in (dict(layout='../folds-2'), dict(layout=None), dict(basis='wrong')):
            self.pointer.write_bytes(sync.encode(dict(self.rec, balance=dict(tag, **change))))
            with self.assertRaises(ValueError):
                self.run_job(inspect=True)
        self.pointer.write_bytes(sync.encode(dict(self.rec, balance=tag)))
        # Legacy and versioned copies of these files initially have identical hashes.
        for file in (out/'회전별비교.csv', splits/'group-2.npz', splits/'목록.json'):
            original = file.read_bytes()
            file.write_bytes(b'damaged')
            with self.assertRaisesRegex(ValueError, 'hash'):
                self.run_job()
            file.write_bytes(original)
        self.assertFalse(self.sent)

    def test_newer_private_release_blocks_stale_direct_delivery(self):
        (self.home/'publisher.dpapi').touch()
        with patch('publisher.publish', return_value='older') as publish:
            result = self.run_job()
            self.assertEqual(result['status'], 'older')
            self.assertNotIn('sent', result)
            self.state.write_bytes(sync.encode(result))
            self.assertEqual(self.run_job(), result)
            publish.assert_called_once()
        self.assertFalse(self.sent)

    def test_older_tag_does_not_override_newer_signed_head(self):
        import publisher
        config = dict(aes=publisher.b64(os.urandom(32)), git='mock', repo_id=1)
        key = publisher.ec.generate_private_key(publisher.ec.SECP256R1())
        raw = sync.packet(self.store, next(sync.offers(self.store)))
        info = json.loads(raw.split(b'\n', 1)[0])
        data = b'newer weights'
        new = sync.encode(dict(info, ms=info['ms']+1, id=sync.sha(data), bytes=len(data)))+data
        sealed = publisher.seal(config, key, new)
        with patch('publisher.keys', return_value=(config, key)), patch('publisher.Github') as client:
            api = client.return_value.api
            api.side_effect = [{'object': {'sha': 'a'*40}}, {'object': {'sha': 'b'*40}}, sealed]
            self.assertEqual(publisher.publish(self.home/'publisher.dpapi', raw), 'older')
            api.assert_called_with('/contents/packet.v5?ref='+'b'*40, raw=True)
            self.assertTrue(all(len(c.args) == 1 for c in api.call_args_list))
            self.assertFalse((self.home/'published.json').exists())

    def test_pinned_transport_fallback_receipt_and_offline_retry(self):
        packet = sync.packet(self.store, next(sync.offers(self.store)))
        accepted = NS(returncode=0, stdout=sync.encode(dict(protocol=sync.PROTOCOL, result='ready', packet=sync.sha(packet))))
        offline = NS(returncode=255, stdout=b'')
        with patch.dict(os.environ, SystemRoot=str(self.home)), patch.object(subprocess, 'run') as run:
            run.side_effect = [offline, accepted]
            self.assertEqual(sync.send(self.cfg,packet), 'ready')
            direct, relay = [call.args[0] for call in run.call_args_list]
            self.assertIn('ProxyJump=none',direct)
            self.assertNotIn('ProxyJump=none',relay)
            self.assertIn('StrictHostKeyChecking=yes',relay)
            self.assertEqual(direct[-1],sync.REMOTE)
            run.side_effect = [offline, offline]
            with self.assertRaises(ConnectionError):
                sync.send(self.cfg, packet)
            run.side_effect = [accepted]
            with self.assertRaisesRegex(ValueError, 'receipt'):
                sync.send(self.cfg, packet+b'changed')
            for addr in ['8.8.8.8', '127.0.0.1', '-F', 'example.org']:
                with self.assertRaises(ValueError):
                    sync.command(self.cfg, addr, False)


if __name__ == '__main__':
    unittest.main()
