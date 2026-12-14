import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import merge as m


class MergeTests(unittest.TestCase):
    def setUp(self):
        root = os.environ.get('SYNC_FIXTURE_ROOT')
        if root: Path(root).mkdir(parents=True, exist_ok=True)
        self.repo = Path(tempfile.mkdtemp(prefix='merge-', dir=root))
        self.env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM='1',
                        GIT_AUTHOR_NAME='Sync contract test', GIT_AUTHOR_EMAIL='test@example.invalid',
                        GIT_COMMITTER_NAME='Sync contract test', GIT_COMMITTER_EMAIL='test@example.invalid')
        self.git('init', '-q', '-b', 'source')
        self.write('shared.py', 'upstream = 1\n\n\n\n\n\n\ncommon = 1\n')
        self.base = self.commit('base')
        self.git('checkout','-qb','custom')
        self.write('sidevision.py','jetson = True\nrecognition = True\n')
        self.write('shared.py','upstream = 1\n\n\n\n\n\n\ncommon = 1\nsidevision = True\n')
        self.target = self.commit('custom')
        self.git('checkout','source')

    def git(self, *args):
        return m.git(self.repo,*args,env=self.env)

    def write(self,path,text):
        (self.repo/path).write_text(text,encoding='utf-8')

    def commit(self,message):
        self.git('add','-A');self.git('commit','-qm',message)
        return self.git('rev-parse','HEAD')

    def candidate(self):
        return m.merge_candidate(self.repo,self.git('rev-parse','HEAD'),self.target,enforce_baseline=False)

    def test_clean_shared_edit_preserves_both_features_and_two_parents(self):
        self.write('shared.py','upstream = 2\n\n\n\n\n\n\ncommon = 1\n')
        source=self.commit('upstream update'); result=self.candidate()
        self.assertEqual(result['state'],'candidate')
        self.assertIn('sidevision.py',result['preservation']['custom_files_exact'])
        self.assertIn('shared.py',result['preservation']['overlap_deltas_retained'])
        text=self.git('show',result['tree']+':shared.py')
        self.assertIn('upstream = 2',text);self.assertIn('sidevision = True',text)
        commit=m.make_commit(self.repo,result)
        self.assertEqual(self.git('show','-s','--format=%P',commit).split(),[self.target,source])

    def test_conflict_leaves_all_branch_tips_unchanged(self):
        self.write('shared.py','other conflicting contents\n');self.commit('conflict')
        before=self.git('show-ref')
        with self.assertRaisesRegex(m.Held,'Merge conflict'):self.candidate()
        self.assertEqual(self.git('show-ref'),before)

    def test_already_merged_never_creates_a_commit(self):
        result=self.candidate()
        self.assertEqual(result['state'],'unchanged')
        self.assertEqual(m.make_commit(self.repo,result),self.target)

    def test_removed_custom_file_fails_preservation(self):
        with self.assertRaisesRegex(m.Held,'Custom feature changed'):
            m.preservation(self.repo,self.base,self.base,self.target,self.base)

    def test_removed_custom_hook_fails_preservation(self):
        self.write('shared.py','upstream = 2\n\n\n\n\n\n\ncommon = 1\n')
        source=self.commit('upstream update')
        with self.assertRaises(m.Held):m.preservation(self.repo,self.base,source,self.target,source)

    def test_reset_branch_cannot_pass_baseline(self):
        with self.assertRaises(m.Held):m.merge_candidate(self.repo,self.base,self.target)

    def test_unrelated_upstream_file_is_exact(self):
        self.write('new.py','new = 5\n');source=self.commit('new file')
        result=self.candidate()
        self.assertEqual(m.entry(self.repo,source,'new.py'),m.entry(self.repo,result['tree'],'new.py'))

    def test_publish_refuses_different_source_target_or_tree(self):
        original=dict(source='a'*40,target='b'*40,tree='c'*40,state='candidate',branch=m.TARGET)
        for field in ('source','target','tree','state'):
            with self.subTest(field=field):
                changed=dict(original);changed[field]='d'*40 if field!='state' else 'unchanged'
                with self.assertRaises(m.Held):m.verify_contract(changed,original)

    def test_invalid_hash_or_injected_output_is_rejected(self):
        for value in ('','-x','a'*40+'\nx=anything','../main',None):
            with self.subTest(value=value), self.assertRaises(m.Held):m.sha(value)

    def test_normal_push_is_rejected_after_concurrent_writer(self):
        # Real git server fast-forward enforcement; no API mock.
        remote=self.repo/'.git/remote-fixture.git'
        subprocess.run(['git','init','--bare','-q',str(remote)],check=True,env=self.env)
        self.git('push',str(remote),self.target+':refs/heads/carrot-wip-hybrid')
        self.git('checkout','custom');self.write('user.txt','user work\n')
        concurrent=self.commit('another writer')
        self.git('push',str(remote),concurrent+':refs/heads/carrot-wip-hybrid')
        self.git('checkout','source');self.write('new.py','new=1\n');self.commit('new source')
        candidate=m.make_commit(self.repo,self.candidate())
        result=m.git(self.repo,'push',str(remote),candidate+':refs/heads/carrot-wip-hybrid',check=False,env=self.env)
        self.assertNotEqual(result.returncode,0)
        self.assertEqual(m.tip(self.repo,str(remote),'carrot-wip-hybrid'),concurrent)


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.body=dict(source='a'*40,target='b'*40,tree='c'*40,state='candidate',branch=m.TARGET)

    def test_publish_uses_only_normal_push_to_fixed_target(self):
        tips=[self.body['target'],self.body['source'],self.body['source'],'d'*40]
        with patch.object(m,'prepare',return_value=self.body), patch.object(m,'make_commit',return_value='d'*40), \
             patch.object(m,'tip',side_effect=tips), patch.object(m,'git') as run, \
             patch.dict(os.environ,{'UPSTREAM_SYNC_TOKEN':'test-token-never-log'}):
            result=m.publish(Path('.'),self.body,Path('askpass.sh'))
        self.assertEqual(result['published_commit'],'d'*40)
        self.assertEqual(run.call_count,1)
        args=run.call_args.args
        self.assertEqual(args[1:],('push','--porcelain',m.URL,'d'*40+':refs/heads/carrot-wip-hybrid'))
        self.assertNotIn('test-token',str(args))

    def test_current_tree_confirmation_does_not_make_a_new_commit(self):
        expected=dict(self.body,state='unchanged')
        with patch.object(m,'prepare',return_value=expected), \
             patch.object(m,'tip',side_effect=['b'*40,'a'*40,'a'*40,'b'*40]), \
             patch.object(m,'git') as run,patch.dict(os.environ,{'UPSTREAM_SYNC_TOKEN':'test'}):
            result=m.publish(Path('.'),expected,Path('askpass.sh'))
        self.assertEqual(run.call_count,1)
        self.assertEqual(run.call_args.args[-1],'b'*40+':refs/heads/carrot-wip-hybrid')
        self.assertEqual(result['publication'],'already_current_verified')

    def test_permission_denial_does_not_retry_or_use_fallback(self):
        with patch.object(m,'prepare',return_value=self.body),patch.object(m,'make_commit',return_value='d'*40), \
             patch.object(m,'tip',side_effect=['b'*40,'a'*40,'a'*40]), \
             patch.object(m,'git',side_effect=m.Held('HTTP 403')) as run, \
             patch.dict(os.environ,{'UPSTREAM_SYNC_TOKEN':'test'}):
            with self.assertRaisesRegex(m.Held,'403'):m.publish(Path('.'),self.body,Path('askpass.sh'))
            self.assertEqual(run.call_count,1)

    def test_source_or_target_change_prevents_any_write(self):
        for tips in (['e'*40],['b'*40,'e'*40],['b'*40,'a'*40,'e'*40]):
            with self.subTest(tips=tips),patch.object(m,'prepare',return_value=self.body), \
                 patch.object(m,'make_commit',return_value='d'*40),patch.object(m,'tip',side_effect=tips),patch.object(m,'git') as run:
                with self.assertRaises(m.Held):m.publish(Path('.'),self.body,Path('askpass.sh'))
                run.assert_not_called()

    def test_failed_validation_cannot_publish_another_tree(self):
        with patch.object(m,'prepare',return_value=self.body),patch.object(m,'git') as run:
            with self.assertRaises(m.Held):m.publish(Path('.'),dict(self.body,tree='e'*40),Path('askpass.sh'))
            run.assert_not_called()

    def test_hybrid_publication_updates_only_the_validated_branch(self):
        expected=dict(self.body,branch='carrot-wip-hybrid')
        with patch.object(m,'prepare',return_value=expected) as prepare, \
             patch.object(m,'make_commit',return_value='d'*40), \
             patch.object(m,'tip',side_effect=['b'*40,'a'*40,'a'*40,'d'*40]), \
             patch.object(m,'git') as run,patch.dict(os.environ,{'UPSTREAM_SYNC_TOKEN':'test'}):
            result=m.publish(Path('.'),expected,Path('askpass.sh'),branch='carrot-wip-hybrid')
        prepare.assert_called_once_with(Path('.'),checkout=False,branch='carrot-wip-hybrid')
        self.assertEqual(run.call_args.args[-1],'d'*40+':refs/heads/carrot-wip-hybrid')
        self.assertEqual(result['branch'],'carrot-wip-hybrid')

    def test_validation_for_one_branch_cannot_authorize_another(self):
        with patch.object(m,'prepare') as prepare,patch.object(m,'git') as run:
            with self.assertRaises(m.Held):m.publish(Path('.'),dict(self.body,branch='cd210-native-research'),Path('askpass.sh'),branch='carrot-wip-hybrid')
            prepare.assert_not_called();run.assert_not_called()

    def test_unconfigured_branch_is_rejected_before_fetch(self):
        for name in ('main','carrot','carrot-wip','cd210-native-research','sidevision-review','../carrot-wip-hybrid','carrot-wip-hybrid/other'):
            with self.subTest(branch=name),patch.object(m,'fetch_repo') as fetch:
                with self.assertRaises(m.Held):m.prepare(Path('.'),branch=name)
                fetch.assert_not_called()


if __name__=='__main__':unittest.main()
