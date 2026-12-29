"""CPU timing only: synthetic full-size camera buffer and frozen local inference inputs."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace as NS

import numpy as np

from openpilot.selfdrive.turnlab import inference,observations
from openpilot.selfdrive.turnlab.learned import trajectory


def run(path,runs):
    cfg,net=inference.load(Path('/data/k5-turnlab'))
    with np.load(path,allow_pickle=False) as file:
        data=dict(file)
    assert set(data)=={'x','origin','turn_context','scene','paired'}
    buffer=NS(width=1928,height=1208,stride=2048,uv_offset=1208*2048,
              frame_id=1,data=np.arange(2048*1208,dtype=np.uint8))
    timings=[]
    started=time.perf_counter()
    for index in range(runs+12):
        begin=time.perf_counter()
        buffer.frame_id=index+1
        image=observations.read_image(buffer,index+1)
        decoded=time.perf_counter()
        k=index%len(data['x'])
        # Feature extraction is measured; inference uses the separately frozen,
        # validated features rather than treating a synthetic pattern as a road.
        trajectory.road_features(image,data['x'][k,:12].reshape(3,4))
        prepared=time.perf_counter()
        f={name:data[name][k:k+1] for name in ('x','origin','turn_context','scene')}
        a,b,_=inference.predict(net,f,data['paired'][k:k+1],with_wheel=False)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        end=time.perf_counter()
        if index>=12:
            timings.append([(decoded-begin)*1000,(prepared-decoded)*1000,(end-prepared)*1000,(end-begin)*1000])
        delay=started+(index+1)*.05-time.perf_counter()
        if delay>0:
            time.sleep(delay)
    arr=np.asarray(timings)
    return dict(mode='isolated CPU benchmark paced at 20 Hz; not camera IPC, full driving load or vehicle control',
                weight=cfg['sha256'],runs=runs,
                ms={name:{str(q):float(np.percentile(arr[:,i],q)) for q in (50,95,99,100)}
                    for i,name in enumerate(('image','features','prediction','total'))},
                over_38_ms=int((arr[:,-1]>=38).sum()),over_45_ms=int((arr[:,-1]>=45).sum()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('inputs',type=Path)
    p.add_argument('--runs',type=int,default=160)
    a=p.parse_args()
    print(json.dumps(run(a.inputs,a.runs),allow_nan=False))
