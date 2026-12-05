import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import bootstrap as b
import merge as m


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        root=os.environ.get('SYNC_FIXTURE_ROOT')
        if root:Path(root).mkdir(parents=True,exist_ok=True)
        self.root=Path(tempfile.mkdtemp(prefix='bootstrap-',dir=root))
        self.owner=self.root/'owner';self.owner.mkdir()
        self.env=patch.dict(os.environ,{
            'GIT_CONFIG_GLOBAL':os.devnull,'GIT_CONFIG_NOSYSTEM':'1',
            'GIT_AUTHOR_NAME':'Import test','GIT_COMMITTER_NAME':'Import test',
            'GIT_AUTHOR_EMAIL':'test@example.invalid','GIT_COMMITTER_EMAIL':'test@example.invalid'})
        self.env.start();self.addCleanup(self.env.stop)
        m.git(self.owner,'init','-q','-b','sidevision-review')
        (self.owner/'catalog.py').write_text('original = True\n')
        m.git(self.owner,'add','catalog.py');m.git(self.owner,'commit','-qm','original')
        base=m.git(self.owner,'rev-parse','HEAD')
        self.remote=self.root/'remote.git'
        m.git(self.owner,'init','--bare','-q',str(self.remote))
        m.git(self.owner,'push',str(self.remote),base+':refs/heads/sidevision-review')
        m.git(self.owner,'checkout','-qb',b.BRANCH)
        data=b'original = True\ncd210 = True\n';(self.owner/'catalog.py').write_bytes(data)
        m.git(self.owner,'add','catalog.py');m.git(self.owner,'commit','-qm','native CD210')
        head=m.git(self.owner,'rev-parse','HEAD')
        self.bundle=self.root/'original.bundle'
        m.git(self.owner,'bundle','create',str(self.bundle),base+'..'+b.BRANCH)
        self.body={'branch':b.BRANCH,'base':base,'head':head,
                   'tree':m.git(self.owner,'rev-parse','HEAD^{tree}'),
                   'maintenance_before':'a'*40,'commits':[head],
                   'bundle_sha256':hashlib.sha256(self.bundle.read_bytes()).hexdigest(),
                   'files':[{'path':'catalog.py','mode':'100644',
                      'before':hashlib.sha256(b'original = True\n').hexdigest(),
                      'sha256':hashlib.sha256(data).hexdigest()}]}
        self.url=patch.object(m,'URL',str(self.remote));self.url.start();self.addCleanup(self.url.stop)
        self.imported=self.root/'imported'

    def import_original(self):
        b.import_bundle(self.imported,self.bundle,self.body)

    def publish(self):
        with patch.dict(os.environ,{'UPSTREAM_SYNC_TOKEN':'unused-local-fixture-token'}):
            return b.publish_original(self.imported,self.body,Path('askpass.sh'))

    def test_original_commit_and_parent_are_preserved_exactly(self):
        self.import_original();result=self.publish()
        self.assertEqual(result['state'],'imported')
        self.assertEqual(m.tip(self.owner,str(self.remote),b.BRANCH),self.body['head'])
        self.assertEqual(m.git(self.imported,'show','-s','--format=%P',self.body['head']),self.body['base'])
        self.assertEqual(m.tip(self.owner,str(self.remote),'sidevision-review'),self.body['base'])

    def test_repeated_import_does_not_rewrite_published_history(self):
        self.import_original();self.publish()
        with patch.object(m,'git',wraps=m.git) as run:
            self.assertEqual(self.publish()['state'],'already_imported')
        self.assertFalse(any(c.args[1]=='push' for c in run.call_args_list))

    def test_an_advanced_branch_is_not_reset(self):
        self.import_original();self.publish()
        (self.owner/'new.py').write_text('upstream = 2\n')
        m.git(self.owner,'add','new.py');m.git(self.owner,'commit','-qm','later change')
        head=m.git(self.owner,'rev-parse','HEAD')
        m.git(self.owner,'push',str(self.remote),head+':refs/heads/'+b.BRANCH)
        self.assertEqual(self.publish(),{'state':'already_advanced','head':head})
        self.assertEqual(m.tip(self.owner,str(self.remote),b.BRANCH),head)

    def test_existing_unrelated_branch_is_preserved(self):
        self.import_original()
        m.git(self.owner,'push',str(self.remote),self.body['base']+':refs/heads/'+b.BRANCH)
        with self.assertRaisesRegex(m.Held,'unrelated'):self.publish()
        self.assertEqual(m.tip(self.owner,str(self.remote),b.BRANCH),self.body['base'])

    def test_modified_bundle_fails_before_creating_repository(self):
        self.bundle.write_bytes(self.bundle.read_bytes()+b'wrong')
        with self.assertRaisesRegex(m.Held,'checksum'):self.import_original()
        self.assertFalse(self.imported.exists())

    def test_file_or_history_mismatch_cannot_pass_validation(self):
        self.import_original()
        for field in ('sha256','before'):
            changed=copy.deepcopy(self.body);changed['files'][0][field]='0'*64
            with self.subTest(field=field),self.assertRaises(m.Held):b.validate_files(self.imported,changed)
        changed=copy.deepcopy(self.body);changed['files']=[]
        with self.assertRaisesRegex(m.Held,'paths'):b.validate_files(self.imported,changed)
        changed=copy.deepcopy(self.body);changed['commits'].append(self.body['base'])
        with self.assertRaisesRegex(m.Held,'commit set'):b.validate_files(self.imported,changed)

    def test_manifest_cannot_target_another_branch_or_path(self):
        for field,value in (('branch','sidevision-review'),('path','../private'),('path','/etc/file')):
            changed=copy.deepcopy(self.body)
            if field=='branch':changed[field]=value
            else:changed['files'][0][field]=value
            path=self.root/'manifest.json';path.write_text(json.dumps(changed))
            with self.subTest(value=value),self.assertRaises(m.Held):b.read_manifest(path)


if __name__=='__main__':unittest.main()
