"""Manage the offline worker from the normal PC application, independent of capture."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import loop_data as data
import loop_store as store
import simulation_link as link


def executable(home,root):
    if not getattr(sys,'frozen',False):
        return [sys.executable,'-B',str(Path(__file__).with_name('loop_worker.py'))]
    # Run a private copy so an ordinary Turn Lab replacement cannot interrupt a long job.
    installed=link.plain(Path(sys.executable).parent)
    key='_internal/K5LoopWorker.exe'
    files={}
    for row in link.plain(installed/'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines():
        digest,_,name=row.partition('  ')
        if name==key:
            if name in files:
                raise ValueError('중복된 학습 실행 파일 항목입니다.')
            files[name]=digest
    digest=files.get(key,'')
    src=link.plain(installed/key)
    if not link.SHA.fullmatch(digest) or link.sha(src)!=digest:
        raise ValueError('무한 학습 실행 파일을 확인하세요. 원본 PC 배포판이 필요합니다.')
    dest=link.plain(root/'K5LoopWorker.exe')
    if not dest.is_file() or link.sha(dest)!=digest:
        raw=src.read_bytes()
        if data.digest(raw)!=digest:
            raise ValueError('준비 중 설치 파일이 바뀌었습니다.')
        data.atomic(dest,raw)
    if link.sha(dest)!=digest:
        raise ValueError('독립 실행 파일을 다시 확인하세요.')
    return [str(dest)]


def launch(home):
    home=Path(home).absolute()
    root=data.directory(home)
    with store.mutex(root):
        if not (root/'seed.json').exists():
            data.current(home)
        cmd=executable(home,root)+['--home',str(home)]
    env=os.environ.copy()
    if getattr(sys,'frozen',False):
        env['PYINSTALLER_RESET_ENVIRONMENT']='1'
    return subprocess.Popen(cmd,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),
                    cwd=root,env=env,stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)


def command(name,home):
    from loop_stats import render
    root=data.directory(home)
    if name=='start':
        try:
            launch(home)
        except store.Busy:
            return 3
    elif name=='pause':
        return 0 if store.request_stop(root) else 3
    elif name=='report':
        render(root)
    elif name=='ui':
        import loop_panel
        loop_panel.standalone(home)
    else:
        raise ValueError('지원하지 않는 실행 모드입니다.')
    return 0
