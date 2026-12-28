"""Local owner configuration for an offline or on-device comparison profile."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import tempfile

from . import inference, runtime, profile_history, profile_inbox


def _sync(path):
    with path.open('rb') as f:
        os.fsync(f.fileno())


def configure(root, *, weights=None, digest=None, left=None, right=None):
    """Validate the exact v5 bytes and both limits before changing the active pointer."""
    root = Path(root)
    if (weights is None)!=(digest is None):
        raise ValueError('supply weights and SHA-256 together')
    with runtime.exclusive(root,create=True), profile_inbox.exclusive(root):
        pointer = root/'observer.json'
        if pointer.is_symlink():
            raise ValueError('linked configuration')
        previous = inference.load(root)[0] if pointer.exists() else {'left_kph':60,'right_kph':40}
        rows = profile_history.entries_for(root,previous if 'sha256' in previous else None)
        if weights is None:
            if 'sha256' not in previous:
                raise ValueError('a new profile needs weights')
            digest = previous['sha256']
            weights = root/(digest+'.npz')
        if not isinstance(digest,str) or not re.fullmatch('[0-9a-f]{64}',digest):
            raise ValueError('expected SHA-256')
        payload = inference._private(Path(weights),8<<20)
        if hashlib.sha256(payload).hexdigest()!=digest:
            raise ValueError('unexpected weights')
        candidate = dict(schema=1,role='observe',sha256=digest,
                         left_kph=previous['left_kph'] if left is None else left,
                         right_kph=previous['right_kph'] if right is None else right)
        with tempfile.TemporaryDirectory(dir=root,prefix='.profile-') as tmp:
            trial = Path(tmp)
            file = trial/(digest+'.npz')
            with os.fdopen(os.open(file,os.O_EXCL|os.O_WRONLY|os.O_CREAT,0o600),'wb') as stream:
                stream.write(payload)
            _sync(file)
            runtime.replace(trial/'observer.json',candidate)
            _sync(trial/'observer.json')
            validated,_ = inference.load(trial)
            destination = root/file.name
            if destination.is_symlink():
                raise ValueError('linked weights')
            if destination.exists():
                if inference._private(destination,8<<20)!=payload:
                    raise ValueError('stored bytes differ')
            else:
                file.rename(destination)
            # Keep the old immutable weight file and its original registration date.
            profile_history.register(rows,digest)
            profile_history.commit(root,{'observer.json':validated,'history.json':profile_history.history(rows)})
        return validated


def main():
    p = argparse.ArgumentParser(description='개인 회전 관찰 모델 등록 및 속도 설정. 차량 조향 미반영.')
    p.add_argument('--weights',type=Path)
    p.add_argument('--sha256')
    p.add_argument('--left-kph',type=int,metavar='8..60')
    p.add_argument('--right-kph',type=int,metavar='8..40')
    args = p.parse_args()
    try:
        cfg = configure(runtime.ROOT,weights=args.weights,digest=args.sha256,left=args.left_kph,right=args.right_kph)
    except BlockingIOError:
        p.error('다른 작업이 관찰 모델을 사용하고 있습니다.')
    except (OSError,TypeError,ValueError,KeyError) as exc:
        p.error(str(exc))
    print('관찰 전용',cfg['sha256'],'좌',cfg['left_kph'],'우',cfg['right_kph'],'km/h')


if __name__=='__main__':
    main()
