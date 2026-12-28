"""Register a reviewed private closed-course profile without changing vehicle permissions."""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import time

from . import assist_contract as contract, inference, runtime, profile_history, profile_inbox


def configure(root, *, enabled, left=60, right=40):
    root = Path(root)
    with runtime.exclusive(root), profile_inbox.exclusive(root):
        registered,_ = inference.load(root)
        pointer = root/'assist.json'
        if pointer.is_symlink():
            raise ValueError('assist profile link')
        if not enabled:
            if pointer.exists():
                contract.read_private(pointer,1024)
                # Keep the reviewed profile for recovery and subsequent test sessions.
                rows = profile_history.entries_for(root,registered)
                profile_history.commit(root,{'history.json':profile_history.history(rows)})
                pointer.replace(root/('assist.disabled-'+str(time.time_ns())+'.json'))
            return None
        cfg = dict(schema=1,mode='closed_course',sha256=registered['sha256'],left_kph=left,right_kph=right)
        with tempfile.TemporaryDirectory(dir=root,prefix='.assist-') as tmp:
            trial = Path(tmp)
            runtime.replace(trial/'observer.json',registered)
            runtime.replace(trial/'assist.json',cfg)
            contract.profile(trial)
        rows = profile_history.entries_for(root,registered)
        profile_history.register(rows,registered['sha256'],approved=True)
        profile_history.commit(root,{'assist.json':cfg,'history.json':profile_history.history(rows)})
        return cfg


def main():
    parser = argparse.ArgumentParser(description='폐쇄코스 실차 검증용 v5 계획 보조. 실제 검증 완료를 뜻하지 않습니다.')
    parser.add_argument('--disable',action='store_true')
    parser.add_argument('--left-kph',type=int,default=60)
    parser.add_argument('--right-kph',type=int,default=40)
    args = parser.parse_args()
    cfg = configure(runtime.ROOT,enabled=not args.disable,left=args.left_kph,right=args.right_kph)
    print('폐쇄코스 계획 보조 준비' if cfg else '계획 보조 끔',cfg)


if __name__ == '__main__':
    main()
