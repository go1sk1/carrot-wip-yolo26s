"""Compare TensorRT with saved PyTorch detections using identical decoded pixels.

This verifies conversion consistency, not accuracy against human annotations.
Reference JSON contains frames [{index, boxes: [[x1,y1,x2,y2,confidence,class]]}].
The NPZ contains frame_<index> BGR uint8 arrays from that same reference decoder.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .core import iou, sha256
from .native_trt import detector_size, prepare, decode


def compare(reference, detections):
    pairs=sorted([(iou(x[:4],y['box']),i,j)
                  for i,x in enumerate(reference) for j,y in enumerate(detections)
                  if int(x[5])==y['class_id']],reverse=True)
    seen_a=set(); seen_b=set(); matches=[]
    for overlap,i,j in pairs:
        if overlap<.5 or i in seen_a or j in seen_b: continue
        seen_a.add(i); seen_b.add(j)
        matches.append({'iou':overlap,
                        'box_difference_px':max(abs(x-y) for x,y in zip(reference[i][:4],detections[j]['box'])),
                        'confidence_difference':abs(reference[i][4]-detections[j]['confidence'])})
    return {'reference_count':len(reference),'engine_count':len(detections),'matches':matches,
            'reference_unmatched':[x for i,x in enumerate(reference) if i not in seen_a],
            'engine_unmatched':[x for j,x in enumerate(detections) if j not in seen_b]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine',type=Path,required=True)
    p.add_argument('--metadata',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--pixels',type=Path,required=True)
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    meta=json.loads(a.metadata.read_text()); ref=json.loads(a.reference.read_text())
    if sha256(a.video)!=ref['source_sha256']: raise ValueError('Reference video hash differs')
    if meta['model_sha256']!=ref['model']['model_sha256']: raise ValueError('Reference weights differ')
    cv2.setNumThreads(1)
    cap=cv2.VideoCapture(str(a.video)); decoded={}; wanted={r['index'] for r in ref['frames']}
    for index in range(max(wanted)+1):
        ok,frame=cap.read()
        if not ok: raise ValueError(f'Cannot decode reference frame {index}')
        if index in wanted: decoded[index]=frame
    cap.release()
    from .trt_backend import TrtEngine
    engine=TrtEngine(str(a.engine)); results=[]
    try:
        with np.load(a.pixels,allow_pickle=False) as pixels:
            for r in ref['frames']:
                frame=pixels['frame_'+str(r['index'])]
                if frame.dtype!=np.uint8 or frame.ndim!=3 or frame.shape[2]!=3:
                    raise ValueError('Invalid reference image')
                tensor,transform=prepare(frame,detector_size(meta))
                np.copyto(engine.host_input('images'),tensor)
                output=next(iter(engine.run().values()))
                detections=decode(output,transform,meta)
                diff=np.abs(frame.astype(np.int16)-decoded[r['index']].astype(np.int16))
                results.append({'index':r['index'],'decoder_max_abs_difference':int(diff.max()),
                                'decoder_changed_values':int(np.count_nonzero(diff)),
                                **compare(r['boxes'],detections)})
    finally:
        engine.close()
    matches=[m for r in results for m in r['matches']]
    report={'scope':'same decoded pixels, native TensorRT versus original PyTorch; not labeled accuracy',
            'engine_sha256':sha256(a.engine),'frames':len(results),
            'reference_boxes':sum(r['reference_count'] for r in results),
            'engine_boxes':sum(r['engine_count'] for r in results),'matched_boxes':len(matches),
            'minimum_matched_iou':min((m['iou'] for m in matches),default=None),
            'maximum_coordinate_difference_pixels':max((m['box_difference_px'] for m in matches),default=None),
            'maximum_confidence_difference':max((m['confidence_difference'] for m in matches),default=None),
            'decoder_max_abs_difference':max(r['decoder_max_abs_difference'] for r in results),
            'frame_details':results}
    a.output.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='frame_details'}))


if __name__=='__main__':
    main()
