"""Verified USB transport and YOLO configuration for the SSD bootstrap."""
import hashlib
import json
import os
from pathlib import Path

ROOT=Path('/run/carrot-data/sidevision-learning')
RUNTIME=Path('/opt/carrot-jetlink/current')
OVERRIDE=Path('/run/systemd/system/carrot-jetlink.service.d/zz-sidevision-cooperative.conf')
SOURCES=('tools/jetlink/server.py','third_party/jetlink/jetlink/server/session.py')
MODELS=('yolo26s-fp16.plan',)
LEGACY_MODELS=MODELS+('yolop-fp16.plan',)


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):result.update(block)
    return result.hexdigest()


def identity(config):
    return hashlib.sha256(json.dumps({'sources':config['sources'],'models':config['models']},sort_keys=True).encode()).hexdigest()


def load_config(root=ROOT,runtime=RUNTIME,verify_models=False):
    path=Path(root)/'cooperative-config.json'
    if not path.is_file():return None
    if path.is_symlink():raise ValueError('Unexpected cooperative configuration link')
    config=json.loads(path.read_text())
    if config.get('enabled') is not True:return None
    if config.get('schema')!=1 or config.get('control_enabled') is not False:raise ValueError('Invalid observer scheduling configuration')
    if set(config.get('sources',{}))!=set(SOURCES) or set(config.get('models',{})) not in (set(MODELS),set(LEGACY_MODELS)):raise ValueError('Incomplete scheduling pins')
    for name in SOURCES:
        if digest(Path(runtime)/name)!=config['sources'][name]:raise ValueError('Driving runtime changed; cooperative observation paused')
    if verify_models:
        for name in config['models']:
            if digest(Path(root)/'models'/name)!=config['models'][name]:raise ValueError('Observer engine changed; timing must be validated again')
    if identity(config)!=config.get('identity'):raise ValueError('Scheduling identity mismatch')
    return config


def override_text(root=ROOT):
    if Path(root)!=ROOT:raise ValueError('Unsupported installation path')
    hook=str(ROOT/'tools/sidevision/cooperative_host.py')
    # Never start the engine server if a helper is missing.
    launcher=f"import runpy; runpy.run_path('{hook}',run_name='__main__')"
    order=''
    resident=Path(root)/'resident-inference.json'
    if resident.is_file():
        if resident.is_symlink() or json.loads(resident.read_text())!={'schema':1,'enabled':True}:
            raise ValueError('Invalid resident inference configuration')
        order='[Unit]\nWants=sidevision-review-inference.service\nAfter=sidevision-review-inference.service\n'
    return order+'[Service]\nExecStart=\nExecStart=/opt/carrot-jetlink/venv/bin/python -B -c "'+launcher+'"\n'


def configure_runtime(root=ROOT):
    if Path(root)!=ROOT:raise ValueError('Unsupported installation path')
    config=load_config(root,verify_models=True)
    if not config:return False
    OVERRIDE.parent.mkdir(parents=True,exist_ok=True)
    for path in [OVERRIDE.parent,*OVERRIDE.parent.parents]:
        if path.is_symlink():raise ValueError('Unexpected runtime configuration parent')
    body=override_text(root)
    if OVERRIDE.is_symlink() or OVERRIDE.exists() and OVERRIDE.read_text()!=body:
        raise ValueError('Existing runtime configuration retained')
    if not OVERRIDE.exists():
        fd=os.open(OVERRIDE,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o644)
        try:os.write(fd,body.encode())
        finally:os.close(fd)
    return True
