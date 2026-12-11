"""High-resolution transport/content regressions, without GPU or vehicle access."""
import base64
import json
import socket
import struct
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from . import live,resident_inference as resident,track_bridge,perception_summary


def reference_masks(masks):
    height,width=masks.shape[1:]
    step=max(1,(width+159)//160,(height+99)//100)
    mh,mw=(height+step-1)//step,(width+step-1)//step
    padded=np.zeros((2,mh*step,mw*step),bool);padded[:,:height,:width]=masks
    small=padded.reshape(2,mh,step,mw,step).any(axis=(2,4))
    return {'width':mw,'height':mh,**{name:base64.b64encode(np.packbits(small[i].ravel(),bitorder='little')).decode()
                                  for i,name in enumerate(('road','lane'))}}


class MaskTests(unittest.TestCase):
    def test_compact_masks_match_original_pooling_including_odd_edges(self):
        rng=np.random.default_rng(23)
        for width,height in ((16,16),(160,100),(161,101),(641,417),(1279,719),(1928,1208),(2048,1536)):
            for density in (0.,.001,.1,1.):
                masks=rng.random((2,height,width))<density
                masks[:,0,0]=True;masks[:,-1,-1]=True
                self.assertEqual(track_bridge.compact_masks(masks,width,height),reference_masks(masks))

    def test_single_pixel_lanes_and_strided_masks_are_never_lost(self):
        backing=np.zeros((2,1208,1928*2),bool);masks=backing[:,:,::2]
        for x in (0,12,13,14,1911,1927):masks[1,:,x]=True
        for y in (0,12,13,14,1195,1207):masks[0,y,:]=True
        self.assertEqual(track_bridge.compact_masks(masks,1928,1208),reference_masks(masks))


class Fragmented:
    def __init__(self,data,chunk=3):self.data=memoryview(data);self.offset=0;self.chunk=chunk
    def recv_into(self,target):
        count=min(len(target),len(self.data)-self.offset,self.chunk)
        target[:count]=self.data[self.offset:self.offset+count];self.offset+=count
        return count


class WireTests(unittest.TestCase):
    def test_fragmented_headers_and_body_and_zero_body(self):
        for body in (b'',bytes(range(256))*17):
            raw=json.dumps({'protocol':resident.PROTOCOL}).encode()
            stream=Fragmented(struct.pack('!II',len(raw),len(body))+raw+body)
            header,received=resident.receive(stream)
            self.assertEqual(received,body);self.assertEqual(header,{'protocol':resident.PROTOCOL})

    def test_truncated_frame_and_oversized_header_are_not_accepted(self):
        for value in (b'\0',struct.pack('!II',5,10)+b'{}'):
            with self.assertRaises(ConnectionError):resident.receive(Fragmented(value))
        for size,body in ((resident.MAX_JSON+1,0),(1,resident.MAX_BODY+1),(0,0)):
            stream=Fragmented(struct.pack('!II',size,body))
            with self.assertRaisesRegex(ValueError,'Oversized'):resident.receive(stream)
            self.assertEqual(stream.offset,8)

    def test_scattered_sender_matches_legacy_wire_at_full_camera_size(self):
        left,right=socket.socketpair();left.settimeout(3);right.settimeout(3)
        source=np.arange(1928*1208*3,dtype=np.uint8)
        header={'protocol':resident.PROTOCOL,'width':1928,'height':1208}
        errors=[]
        def send():
            try:resident.send(left,header,memoryview(source))
            except Exception as error:errors.append(error)
            finally:left.close()
        worker=threading.Thread(target=send);worker.start()
        raw=bytearray()
        with right:
            while part:=right.recv(65536):raw.extend(part)
        worker.join(3);self.assertFalse(worker.is_alive());self.assertEqual(errors,[])
        encoded=json.dumps(header,allow_nan=False,separators=(',',':')).encode()
        self.assertEqual(raw,struct.pack('!II',len(encoded),source.nbytes)+encoded+source.tobytes())

    def test_proxy_accepts_strided_camera_pixels_without_changing_them(self):
        image=np.arange(24*64*3,dtype=np.uint8).reshape(24,64,3)[:,::2]
        frame=SimpleNamespace(to_ndarray=lambda **_:image)
        viewer=resident.ResidentDetector(SimpleNamespace())
        seen=[]
        def request(header,body,**_):
            seen.append(bytes(body))
            return {'result':{'width':32,'height':24},'jpeg_bytes':4,'mask_bytes':0},bytearray(b'jpeg')
        viewer.request=request
        result,jpeg=viewer.process(frame,'session',time.monotonic())
        self.assertEqual(seen,[image.tobytes()]);self.assertEqual(jpeg,b'jpeg');self.assertIs(type(jpeg),bytes)
        self.assertIsNone(result['_masks'])


class EvidenceTests(unittest.TestCase):
    def test_original_output_features_follow_control_and_precede_jpeg(self):
        detector=live.Detector(SimpleNamespace(cooperative_schedule=None,road_engine=True,review_spool='fixture'))
        detector.engine=SimpleNamespace(host_input=lambda _:np.zeros((1,3,16,16),np.float32),graph_exec=None)
        detector.road_engine=SimpleNamespace(host_input=lambda _:np.zeros((1,3,416,640),np.float32))
        detector.meta={'imgsz':16};detector.profile={'rules':{'vehicle_duplicate_filter':False}}
        boxes=np.zeros((1,1,6),np.float32);road=np.zeros((1,2,416,640),np.float32)
        detector.infer=lambda engine,_:({'boxes':boxes} if engine is detector.engine else {'road':road,'lane':road})
        fake=SimpleNamespace(prepare=lambda *a,**k:(None,None),decode=lambda *a:[])
        events=[]
        def features(actual_boxes,actual_road,actual_lane):
            events.append('features');self.assertEqual(events,['input','features'])
            self.assertIs(actual_boxes,boxes);self.assertIs(actual_road,road);self.assertIs(actual_lane,road)
            return {'available':True,'values':[1.,2.]}
        def encode(*_):events.append('jpeg');return True,np.array([1,2],np.uint8)
        with patch.dict(sys.modules,{'tools.sidevision.native_trt':fake}),\
                patch.object(perception_summary,'summarize',side_effect=features),patch.object(cv2,'imencode',side_effect=encode):
            result,jpeg=detector.process(resident.Pixels(bytes(16*16*3),16,16),'s',time.monotonic(),
                observation_ready=lambda _:events.append('input'))
        self.assertEqual(events,['input','features','jpeg'])
        self.assertEqual(result['perception_features'],{'available':True,'values':[1.,2.]})
        self.assertEqual(jpeg,b'\x01\x02')


if __name__=='__main__':unittest.main()
