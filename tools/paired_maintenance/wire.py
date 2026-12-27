"""Compatibility encoding for existing authenticated owner recovery tickets."""
import hashlib
import hmac
import json
from pathlib import Path


def dumps(value):
  return json.dumps(value, allow_nan=False, separators=(',', ':')).encode()


def read_key(path):
  key = Path(path).read_bytes()
  if len(key) != 32:
    raise ValueError('Invalid link key')
  return key


def mac(key, data):
  return hmac.new(key, data, hashlib.sha256).hexdigest()


def verify(key, data, signature):
  return isinstance(signature, str) and len(signature) == 64 and hmac.compare_digest(mac(key, data), signature)
