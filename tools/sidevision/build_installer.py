"""Build a review-only Windows-to-Jetson add-on package; never deploy it."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request
import zipfile
import html

from .core import sha256


def rclone_binary(platform,cache):
    version='v1.76.0';name=f'rclone-{version}-{platform}.zip'
    # Official GitHub release mirror (downloads.rclone.org may reject this host).
    request=urllib.request.Request(f'https://api.github.com/repos/rclone/rclone/releases/tags/{version}',headers={'User-Agent':'Sidevision-package-builder'})
    release=json.load(urllib.request.urlopen(request,timeout=30))
    asset=next(a for a in release['assets'] if a['name']==name)
    digest=asset['digest'].removeprefix('sha256:');archive=cache/name
    if not archive.is_file():
        with urllib.request.urlopen(asset['browser_download_url'],timeout=60) as response,archive.open('xb') as output:shutil.copyfileobj(response,output)
    if sha256(archive)!=digest:raise ValueError('rclone release checksum mismatch')
    executable='rclone.exe' if platform.startswith('windows') else 'rclone'
    with zipfile.ZipFile(archive) as z:
        binary=z.read(f'rclone-{version}-{platform}/{executable}')
        manuals={Path(n).name:z.read(n) for n in z.namelist() if n.endswith(('README.html','README.txt','rclone.1'))}
    return binary,{'release':version,'archive_sha256':digest,'binary_sha256':hashlib.sha256(binary).hexdigest()},manuals


def build(output,cache):
    repo=Path(__file__).resolve().parents[2];base=repo.parent;evidence=base/'evidence/jetson-yolo-20261202'
    output=Path(output);cache=Path(cache)
    output.mkdir(parents=True,exist_ok=False);cache.mkdir(parents=True,exist_ok=True)
    support=output/'support';support.mkdir()
    win,win_meta,manuals=rclone_binary('windows-amd64',cache)
    arm,arm_meta,_=rclone_binary('linux-arm64',cache)
    (support/'rclone.exe').write_bytes(win)
    for name,data in manuals.items():(support/name).write_bytes(data)
    files={}
    # No local models, keys, tokens, user data, .git or venv are swept into this package.
    for p in (repo/'tools/sidevision').rglob('*.py'):
        if p.name.startswith('test_') or 'install' in p.relative_to(repo/'tools/sidevision').parts:continue
        files[p.relative_to(repo).as_posix()]=p.read_bytes()
    files['tools/__init__.py']=b''
    for name,path in {'models/yolo26s.onnx':evidence/'yolo26s.onnx',
                     'models/model-meta.json':evidence/'model-meta.json',
                     'models/profile.json':evidence/'profile.json',
                     'install.py':repo/'tools/sidevision/install/install.py',
                     'tools/sidevision/requirements-live.txt':repo/'tools/sidevision/requirements-live.txt',
                     'LICENSE':repo/'LICENSE',
                     'tools/sidevision/LICENSE-jetlink.txt':repo/'tools/sidevision/LICENSE-jetlink.txt',
                     'tools/sidevision/LICENSE-openpilot.txt':repo/'tools/sidevision/LICENSE-openpilot.txt',
                     'tools/sidevision/vendor/yolop/LICENSE':repo/'tools/sidevision/vendor/yolop/LICENSE'}.items():files[name]=path.read_bytes()
    files['bin/rclone']=arm
    manifest={'schema':1,'mode':'review-only','control_enabled':False,
              'files':{n:hashlib.sha256(data).hexdigest() for n,data in files.items()}}
    files['payload-manifest.json']=json.dumps(manifest,indent=2).encode()
    with zipfile.ZipFile(support/'payload.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
        for name,data in files.items():z.writestr(name,data)
    release={'schema':1,'payload_sha256':sha256(support/'payload.zip'),'rclone_windows':win_meta,'rclone_arm64':arm_meta,
             'deployment_executed':False,'physical_install_tested':False,'control_enabled':False}
    (support/'release.json').write_text(json.dumps(release,indent=2))
    shutil.copyfile(repo/'tools/sidevision/install/launcher.ps1',support/'launcher.ps1')
    for name,stage in [('00_GoogleDrive연결','Drive'),('01_젯슨설치','Install'),('02_핫스팟연결','Wifi'),
                       ('03_수집시작','Start'),('04_상태확인','Status'),('05_수집중지','Stop')]:
        (output/(name+'.cmd')).write_text('@echo off\nchcp 65001 >nul\npowershell.exe -NoProfile -File "%~dp0support\\launcher.ps1" -Stage '+stage+'\npause\n',encoding='utf-8')
    shutil.copyfile(repo/'docs/SIDEVISION-LEARNING-KO.md',output/'설치안내.md')
    guide=(repo/'docs/SIDEVISION-LEARNING-KO.md').read_text(encoding='utf-8')
    (output/'먼저읽기.html').write_text('<!doctype html><html lang="ko"><meta charset="utf-8"><title>Sidevision 설치 안내</title><style>body{max-width:1000px;margin:36px auto;padding:0 24px;font:17px/1.7 system-ui;background:#f4f6fa;color:#172234}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:inherit;background:white;padding:26px;border-radius:12px}</style><h1>Sidevision 설치 안내</h1><p>젯슨에는 아직 적용하지 않은 설치 패키지입니다. 실차에서는 기존 Carrot 제어를 유지하며 검토자료를 수집합니다.</p><pre>'+html.escape(guide)+'</pre></html>',encoding='utf-8')
    (output/'먼저읽기.txt').write_text('먼저읽기.html을 더블클릭하세요.\n\n1. 콤마: 안내의 go1sk1/sidevision-review 브랜치 선택\n2. 01_젯슨설치.cmd → 03_수집시작.cmd\n3. NTFS 또는 FAT32 USB 연결 → USB 최상단에 자동 복사\n4. 04_상태확인.cmd에서 영상/rlog 복사 상태 확인\n\nGoogle Drive는 선택 사항: 00_GoogleDrive연결.cmd에서 최초 로그인 필요\n실차 YOLO 제어 활성화 패키지가 아닙니다.\n',encoding='utf-8')
    return release


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--cache',type=Path,required=True);a=p.parse_args()
    print(json.dumps(build(a.output,a.cache),indent=2))
