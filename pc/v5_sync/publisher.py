"""Publish a single sealed model per private Git commit. No token is stored here."""
from __future__ import annotations

import base64
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import urllib.error
import urllib.request

from cryptography.hazmat.primitives import hashes, serialization as ser
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

REPO = 'go1sk1/CarrotV5-Models'
ROOT = 'https://api.github.com/repos/'+REPO
PREFIX = b'carrot-private-model-v1\n'


def b64(data):
    return base64.b64encode(data).decode('ascii')


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


class Blob(ct.Structure):
    _fields_ = [('size', ct.c_uint32), ('data', ct.c_void_p)]


def protect(data, decrypt=False):
    buffer = ct.create_string_buffer(data)
    source, dest = Blob(len(data),ct.addressof(buffer)), Blob()
    dll = ct.windll.crypt32
    call = dll.CryptUnprotectData if decrypt else dll.CryptProtectData
    if not call(ct.byref(source),None,None,None,None,1,ct.byref(dest)):
        raise ct.WinError()
    try:
        return ct.string_at(dest.data,dest.size)
    finally:
        ct.windll.kernel32.LocalFree(ct.c_void_p(dest.data))


def create(path, git, repo_id):
    signing = ec.generate_private_key(ec.SECP256R1())
    doc = dict(repo=REPO, repo_id=repo_id, git=str(git), aes=b64(AESGCM.generate_key(256)),
               signing=b64(signing.private_bytes(ser.Encoding.DER,ser.PrivateFormat.PKCS8,ser.NoEncryption())))
    with path.open('xb') as stream:
        stream.write(protect(json.dumps(doc).encode()))


def keys(path):
    cfg = json.loads(protect(path.read_bytes(),True))
    require(cfg['repo']==REPO,'repository')
    key = ser.load_der_private_key(base64.b64decode(cfg['signing']),None)
    return cfg, key


def receiver_config(path):
    cfg, key = keys(path)
    public = key.public_key().public_bytes(ser.Encoding.DER,ser.PublicFormat.SubjectPublicKeyInfo)
    return dict(aes=cfg['aes'], verify=b64(public), repo=REPO)


def seal(cfg, key, raw):
    header, body = raw.split(b'\n',1)
    info = json.loads(header)
    require(len(header)<=2048 and info['bytes']==len(body) and 0<len(body)<=8<<20 and
            info['id']==hashlib.sha256(body).hexdigest(), 'content')
    nonce=secrets.token_bytes(12)
    encrypted = AESGCM(base64.b64decode(cfg['aes'])).encrypt(nonce,body,header)
    content = header+b'\n'+nonce+encrypted
    signature = key.sign(PREFIX+content,ec.ECDSA(hashes.SHA256()))
    return base64.b64encode(signature)+b'\n'+content


def open_packet(cfg, key, packet):
    signature, content = packet.split(b'\n',1)
    key.public_key().verify(base64.b64decode(signature,validate=True),PREFIX+content,ec.ECDSA(hashes.SHA256()))
    header, body = content.split(b'\n',1)
    data = AESGCM(base64.b64decode(cfg['aes'])).decrypt(body[:12],body[12:],header)
    return header+b'\n'+data


class Direct(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args):
        raise ValueError('github_redirect')


class Github:
    def __init__(self, executable):
        git=Path(executable)
        if not git.is_file():
            # Versioned Codex runtimes can move during an application upgrade.
            roots=Path(os.environ['ProgramFiles'])/'WindowsApps'
            found=sorted(roots.glob('OpenAI.CodexPrimaryRuntime.*/dependencies/native/git/cmd/git.exe'))
            require(found,'git_missing')
            git=found[-1]
        result=subprocess.run([str(git),'credential','fill'],input=b'protocol=https\nhost=github.com\n\n',
                              capture_output=True,timeout=20,creationflags=subprocess.CREATE_NO_WINDOW,
                              env=dict(os.environ,GIT_TERMINAL_PROMPT='0',GCM_INTERACTIVE='never'))
        require(result.returncode==0,'github_auth')
        self.token=next(line[9:].decode() for line in result.stdout.splitlines() if line.startswith(b'password='))
        self.client=urllib.request.build_opener(Direct())

    def api(self, path='', method='GET', data=None, *, raw=False, missing=False):
        headers={'Accept':'application/vnd.github.raw+json' if raw else 'application/vnd.github+json',
                 'Authorization':'Bearer '+self.token, 'User-Agent':'CarrotV5Sync', 'Content-Type':'application/json'}
        request=urllib.request.Request(ROOT+path,method=method,headers=headers,
                                       data=None if data is None else json.dumps(data).encode())
        try:
            with self.client.open(request,timeout=35) as response:
                value=response.read(13<<20)
        except urllib.error.HTTPError as exc:
            # GitHub returns 409 for ref lookups before the first commit.
            if missing and method=='GET' and exc.code in (404,409):
                return None
            raise ValueError('github_request') from exc
        return value if raw else json.loads(value)

    def check(self, repo_id):
        r=self.api()
        require(r['private'] is True and r['visibility']=='private' and r['id']==repo_id and
                r['full_name']==REPO and r['default_branch']=='main','repository_not_private')


def publish(path, raw):
    cfg,key=keys(path)
    packet=seal(cfg,key,raw)
    info=json.loads(raw.split(b'\n',1)[0])
    cached=path.with_name('published.json')
    fingerprint=hashlib.sha256(raw).hexdigest()
    if cached.exists():
        old=json.loads(cached.read_bytes())
        if old['fingerprint']==fingerprint:
            return old['commit']
    client=Github(cfg['git'])
    client.check(cfg['repo_id'])
    tag='tags/v5/'+str(info['ms'])+'-'+info['id']
    ref=client.api('/git/ref/'+tag,missing=True)
    content='/contents/packet.v5'
    if ref:
        commit=ref['object']['sha']
        # A previously tagged model can be older than a later standalone
        # release. Check the signed head, not just the old tag's existence.
        head=client.api('/git/ref/heads/main')['object']['sha']
        if head!=commit:
            latest=open_packet(cfg,key,client.api(content+'?ref='+head,raw=True))
            prior=json.loads(latest.split(b'\n',1)[0])
            if prior['id']!=info['id'] and info['ms']<=prior['ms']:
                return 'older'
    else:
        cur=client.api(content+'?ref=main',missing=True)
        body=dict(branch='main',content=b64(packet))
        if cur:
            old=open_packet(cfg,key,client.api(content+'?ref=main',raw=True))
            prior=json.loads(old.split(b'\n',1)[0])
            if prior['id']!=info['id'] and info['ms']<=prior['ms']:
                return 'older'
            body['sha']=cur['sha']
        if cur and old==raw:
            commit=client.api('/git/ref/heads/main')['object']['sha']
        else:
            desc=f"v5 {info['id'][:8]} · {info['bytes']:,} B · 주행 {info['drives']}회 · 회전 {info['turns']}건"
            if info['courses']:
                desc+=f" · 균형 학습 {info['courses']:,}코스"
            score=info['comparison']
            if score:
                desc+=f" · 3초 위치 오차 {score['before']:.3f} → {score['after']:.3f} m"
            body['message']=desc
            commit=client.api(content,'PUT',body)['commit']['sha']
    require(re.fullmatch('[a-f0-9]{40}',commit),'github_commit')
    verify=client.api(content+'?ref='+commit,raw=True)
    require(open_packet(cfg,key,verify)==raw,'github_mismatch')
    if not ref:
        client.api('/git/refs','POST',dict(ref='refs/'+tag,sha=commit))
    require(client.api('/git/ref/'+tag)['object']['sha']==commit,'github_tag')
    import sync
    sync.write_status(cached,dict(commit=commit,fingerprint=fingerprint,id=info['id']))
    return commit
