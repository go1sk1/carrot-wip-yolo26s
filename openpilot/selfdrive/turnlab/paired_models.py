"""Owner-paired mobile model reservations. Caller holds the inbox lock."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets

from . import inference, profile_history as history, profile_inbox as inbox, runtime

TRUST = 'pc-cloud.json'
PHONE = 'paired-phone.json'
NONCE = 'phone-selection.json'
CONTEXT = b'carrot-private-model-v1\n'


class Refused(ValueError):
    """Shared with the CLI even when the helper is launched as __main__."""


def sha(data):
    return hashlib.sha256(data).hexdigest()


def b64(data):
    return base64.b64encode(data).decode('ascii')


def binary(s):
    return base64.b64decode(s,validate=True)


def read(root, name):
    return json.loads(inference._private(root/name,8192))


def phone(root):
    try:
        key = binary(read(root, PHONE)['key'])
    except FileNotFoundError:
        if (root/PHONE).is_symlink():
            raise ValueError('link')
        return None
    return sha(key)


def listing(root, data=None):
    result = history.catalog(root) if data is None else data
    result['delete_history'] = True
    result['binding'] = phone(root)
    result['cloud'] = (root/TRUST).is_file()
    return result


def public(encoded):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    key = serialization.load_der_public_key(binary(encoded))
    if not isinstance(key,rsa.RSAPublicKey) or key.key_size != 2048 or key.public_numbers().e != 65537:
        raise ValueError('phone key')
    return key


def provision(root, encoded, recheck):
    # Only this ciphertext crosses the LAN. The phone's private key stays
    # inside Android Keystore. The GitHub key is scoped to a single read-only repo.
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    trust = read(root,TRUST)
    secret = runtime.encode({k:trust[k] for k in ('reader','verify','repo')})
    key = AESGCM.generate_key(bit_length=256)
    nonce = secrets.token_bytes(12)
    ident = sha(binary(encoded))
    wrapped = public(encoded).encrypt(key,padding.OAEP(mgf=padding.MGF1(hashes.SHA1()),algorithm=hashes.SHA256(),label=None))
    sealed = AESGCM(key).encrypt(nonce, secret, ident.encode())
    recheck()
    runtime.replace(root/PHONE,dict(key=encoded))
    with (root/PHONE).open('rb') as stream:
        os.fsync(stream.fileno())
    (root/NONCE).unlink(missing_ok=True)
    inbox.sync(root)
    return dict(binding=ident,wrapped=b64(wrapped),sealed=b64(nonce+sealed))


def open_packet(root, packet, expected):
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    trust=read(root,TRUST)
    commit, sealed = packet.split(b'\n',1)
    if not re.fullmatch(b'[0-9a-f]{40}',commit):
        raise ValueError('commit')
    signature, content = sealed.split(b'\n',1)
    key=serialization.load_der_public_key(binary(trust['verify']))
    key.verify(binary(signature),CONTEXT+content,ec.ECDSA(hashes.SHA256()))
    header,payload=content.split(b'\n',1)
    raw=AESGCM(binary(trust['aes'])).decrypt(payload[:12],payload[12:],header)
    info,data=inbox.unpack(header+b'\n'+raw)
    if info['id']!=expected:
        raise ValueError('model mismatch')
    return dict(info,commit=commit.decode('ascii')),data


def authorize(root, request, boot, now, *, deleting=False):
    ident=phone(root)
    if not ident or ident!=request['key']:
        raise Refused('pair_required')
    target, revision = request['target'], request['revision']
    if deleting:
        history.deletion_candidate(root, revision, target)
    elif not re.fullmatch('[a-f0-9]{64}', target) or revision != history.catalog(root)['revision']:
        raise Refused('outdated')
    ticket = secrets.token_hex(16)
    purpose = dict(operation='delete') if deleting else dict(on_reboot=True)
    runtime.replace(root/NONCE, dict(boot=boot, ticket=ticket, key=ident, expires=now+60*10**9,
                                     target=target, revision=revision, **purpose))
    return dict(ticket=ticket, operation='delete', target=target, revision=revision) if deleting else dict(ticket=ticket)


def select(root,request,boot,clock,*,deleting=False):
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding
    try:
        entry=read(root,NONCE)
    except FileNotFoundError:
        raise Refused('expired') from None
    purpose = (entry.get('operation') == 'delete' and 'on_reboot' not in entry if deleting else
               entry.get('on_reboot') is True and 'operation' not in entry)
    if (not purpose or entry['boot']!=boot or entry['ticket']!=request['ticket'] or
            not 0 < entry['expires']-clock() <= 60*10**9 or entry['key']!=phone(root)):
        raise Refused('expired')
    target,revision=entry['target'],entry['revision']
    # A reservation proof (even with an empty upload) cannot authorize removal.
    if deleting:
        challenge='\n'.join(('carrot-delete-v1',entry['ticket'],revision,target)).encode()
    else:
        packet=binary(request['packet'])
        challenge='\n'.join(('carrot-select-v1',entry['ticket'],revision,target,sha(packet))).encode()
    public(read(root,PHONE)['key']).verify(binary(request['signature']),challenge,padding.PKCS1v15(),hashes.SHA256())
    (root/NONCE).unlink()
    def recheck():
        if clock() >= entry['expires']:
            raise Refused('expired')
    recheck()
    if deleting:
        return listing(root, history.remove(root, revision, target, recheck))
    offer=open_packet(root,packet,target) if packet else None
    return listing(root,history.schedule(root,revision,target,boot,recheck,offer=offer))
