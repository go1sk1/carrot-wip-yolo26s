"""Out-of-process entry point. Start via the Turn Lab panel or --home."""
from __future__ import annotations
import os
from pathlib import Path
import traceback
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'


def run(home,limit=None):
    import loop_store as store
    import loop_data as data
    root=data.directory(home)
    try:
        with store.mutex(root):
            sig=store.Signal(root)
            try:
                sig.priority=store.training_priority()
                import loop_engine
                loop_engine.execute(home,sig,limit)
                sig.report('완료','지정한 시험을 마쳤습니다.',state='done')
            except store.Stopped as e:
                sig.report('일시 정지',str(e) or '저장한 회차부터 이어서 학습할 수 있습니다.',state='paused')
            except Exception as e:
                data.atomic(root/'진단.txt',traceback.format_exc().encode())
                sig.report('확인 필요',str(e)[:240],state='error')
                return 1
    except store.Busy:
        return 3
    return 0


if __name__=='__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--home',type=Path,required=True)
    p.add_argument('--rounds',type=int)
    a=p.parse_args()
    raise SystemExit(run(a.home.absolute(),a.rounds))
