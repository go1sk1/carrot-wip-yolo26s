"""One-time private v5 setup. Use the existing pinned SSH connection and Git credentials."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import publisher
import sync


DEVICE = r"""
import json,sys
from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric import rsa
from openpilot.selfdrive.turnlab import inference,runtime,profile_inbox as inbox
cfg=json.loads(sys.stdin.buffer.read(8192))
root=runtime.ROOT
path=root/'pc-cloud.json'
with inbox.exclusive(root):
    if path.is_symlink(): raise ValueError('link')
    if path.exists():
        current=json.loads(inference._private(path,8192))
        if not all(current[k]==v for k,v in cfg.items()): raise RuntimeError('different PC')
        k=ser.load_pem_private_key(current['reader'].encode(),None)
    else:
        k=rsa.generate_private_key(public_exponent=65537,key_size=3072)
        cfg['reader']=k.private_bytes(ser.Encoding.PEM,ser.PrivateFormat.TraditionalOpenSSL,ser.NoEncryption()).decode()
        runtime.replace(path,cfg)
        inbox.sync(root)
    print(k.public_key().public_bytes(ser.Encoding.OpenSSH,ser.PublicFormat.OpenSSH).decode())
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo-id', type=int, required=True)
    parser.add_argument('--home', type=Path, default=Path(r'E:\K5-TurnLab'))
    parser.add_argument('--git', type=Path, default=shutil.which('git'))
    args = parser.parse_args()
    cfg = json.loads(sync.read(args.home/'자동수집.json',64<<10))
    dest = sync.plain(Path(os.environ['LOCALAPPDATA'])/'CarrotV5Sync')/'publisher.dpapi'
    client = publisher.Github(args.git)
    client.check(args.repo_id)
    if dest.is_symlink():
        raise ValueError('linked credentials')
    if not dest.exists():
        if client.api('/git/ref/heads/main',missing=True):
            raise ValueError('existing model repository needs the original PC keys')
        publisher.create(dest,args.git,args.repo_id)
    if publisher.keys(dest)[0]['repo_id'] != args.repo_id:
        raise ValueError('different repository')
    keys = publisher.receiver_config(dest)
    pub = None
    for address,relay in [(v,False) for v in cfg['direct']]+([(cfg['relay'],True)] if cfg.get('relay') else []):
        cmd = sync.command(cfg,address,relay)
        cmd[-1] = ("cd /data/openpilot && OPENBLAS_NUM_THREADS=1 /usr/local/venv/bin/python3 -B -c "
                   "'import sys; exec(compile(sys.stdin.buffer.read(%d),\"v5-provision\",\"exec\"))'" % len(DEVICE.encode()))
        r = subprocess.run(cmd,input=DEVICE.encode()+sync.encode(keys),capture_output=True,timeout=35)
        if r.returncode == 255:
            continue
        publisher.require(r.returncode == 0,'receiver_setup')
        pub = r.stdout.decode().strip()
        break
    publisher.require(pub and pub.startswith('ssh-rsa ') and len(pub.split())==2,'receiver_key')
    label = 'CARROT v5 paired reader'
    entry = next((x for x in client.api('/keys') if x['title']==label),None)
    if not entry:
        entry = client.api('/keys','POST',dict(title=label,key=pub,read_only=True))
    publisher.require(entry['read_only'] and entry['key'].split()[:2]==pub.split()[:2],'different_read_key')
    print('Private repository and read-only receiver verified',entry['id'])


if __name__ == '__main__':
    main()
