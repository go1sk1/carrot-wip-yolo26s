"""Copy-only Drive queue using the user's separately authorized rclone remote."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

from .core import immutable_digest as sha256
from .learning_events import read_event, write_json
from .rlog_capture import copying_packages, validate_package
from .spool_lock import transfer_lock

DEFAULT_FOLDER_ID = ''  # User-specific identifiers belong in private config.


class DriveQueue:
    def __init__(self, config):
        self.config=config
        self.exe=config.get('rclone','rclone')
        self.remote=config.get('remote','sidevision-drive')
        self.folder=config.get('folder_id','')
        if not re.fullmatch(r'[A-Za-z0-9_-]+',self.remote) or not re.fullmatch(r'[A-Za-z0-9_-]{10,}',self.folder):
            raise ValueError('Google Drive remote / folder ID 설정이 필요합니다.')
        self.base=[self.exe,'--config',str(Path(config['rclone_config']).expanduser()),
                   '--drive-root-folder-id',self.folder,'--contimeout','10s','--timeout','30s',
                   '--retries','1','--low-level-retries','1','--transfers','1','--checkers','1']

    def call(self,*args):
        p=subprocess.run([*self.base,*args],capture_output=True,text=True,encoding='utf-8',timeout=180)
        if p.returncode:
            # Never persist OAuth tokens, command stderr or private config contents.
            raise RuntimeError(f'Drive 연결 실패 (rclone {p.returncode}). 네트워크/로그인 설정을 확인하세요.')
        return p.stdout

    def upload(self, source):
        source=Path(source);digest=sha256(source)
        target=f'{self.remote}:incoming/{digest}.zip'
        self.call('copyto',str(source),target,'--immutable','--checksum')
        remote=json.loads(self.call('lsjson',target,'--stat','--hash'))
        digest_md5=hashlib.md5()
        with source.open('rb') as stream:
            while chunk:=stream.read(1024*1024):digest_md5.update(chunk)
        md5=digest_md5.hexdigest()
        if remote.get('Size')!=source.stat().st_size or remote.get('Hashes',{}).get('md5')!=md5:
            raise ValueError('Drive 저장 결과 해시 확인 실패')
        return {'sha256':digest,'bytes':source.stat().st_size,'remote':target,'verified_md5':md5,'uploaded_utc_s':time.time()}

    def drain(self, spool):
        with transfer_lock(spool) as locked:
            if not locked:return 0
            return self._drain_locked(spool)

    def _drain_locked(self, spool):
        spool=Path(spool);receipts=spool/'upload-receipts'/self.folder;receipts.mkdir(parents=True,exist_ok=True)
        count=0
        with copying_packages(spool) as sources:
            for source in sources:
                digest=sha256(source);receipt=receipts/(digest+'.json')
                if receipt.is_file(): continue
                validate_package(source)
                result=self.upload(source)
                write_json(receipt,result);count+=1
        return count

    def download(self, inbox):
        inbox=Path(inbox);inbox.mkdir(parents=True,exist_ok=True)
        listing=json.loads(self.call('lsjson',f'{self.remote}:incoming','--files-only','--hash'))
        count=0
        for entry in listing:
            name=entry.get('Path','')
            if not re.fullmatch(r'[a-f0-9]{64}\.zip',name) or not 0<entry.get('Size',0)<=512*1024**2: continue
            final=inbox/name
            if final.is_file() and sha256(final)==name[:-4]: continue
            pending=inbox/(name+'.download')
            self.call('copyto',f'{self.remote}:incoming/{name}',str(pending),'--checksum')
            if sha256(pending)!=name[:-4]: raise ValueError('Downloaded event hash mismatch')
            validate_package(pending);pending.replace(final);count+=1
        return count


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('upload','download'));p.add_argument('--config',type=Path,required=True)
    p.add_argument('--directory',type=Path,required=True);p.add_argument('--watch',action='store_true')
    args=p.parse_args();queue=DriveQueue(json.loads(args.config.read_text(encoding='utf-8')))
    delay=15
    while True:
        try:
            n=queue.drain(args.directory) if args.action=='upload' else queue.download(args.directory)
            write_json(args.directory/'cloud-status.json',{'state':'complete','files':n,'checked_utc_s':time.time()})
            delay=60
        except Exception as e:
            args.directory.mkdir(parents=True,exist_ok=True)
            write_json(args.directory/'cloud-status.json',{'state':'waiting','reason':str(e),'retry_seconds':delay})
            if not args.watch: raise
            delay=min(delay*2,900)
        if not args.watch: break
        time.sleep(delay)


if __name__=='__main__': main()
