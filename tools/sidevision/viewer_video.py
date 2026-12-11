"""CPU-only preview, one pending frame and one encoder, demand-driven without a fixed FPS cap."""
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import threading
import time

_converters = threading.local()

def encode(frame):
    import cv2
    from av.video.reformatter import VideoReformatter
    w,h=frame.width,frame.height
    width=min(960,w); height=max(2,round(h*width/w))
    # Private converter: never share a frame's cached reformatter with inference.
    # Keep the scaler context on this CPU encoder's thread. Recreating it for
    # every image adds allocation/setup work even when dimensions never change.
    if not hasattr(_converters,'video'):
        _converters.video=VideoReformatter()
    pixels=_converters.video.reformat(frame,width=width,height=height,format='bgr24').to_ndarray()
    ok,jpeg=cv2.imencode('.jpg',pixels,[cv2.IMWRITE_JPEG_QUALITY,72])
    if not ok:raise ValueError('Live JPEG encode failed')
    return width,height,jpeg.tobytes()

class CameraPreview:
    def __init__(self,preview,session,encoder=encode):
        self.preview,self.session,self.encoder=preview,session,encoder
        self.queue=asyncio.Queue(maxsize=1)
        self.metrics={'received':0,'encoded':0,'replaced':0,'errors':0,'encode_ms':None,'receive_to_preview_ms':None}
        self.received_times=deque(maxlen=120)
        self.encoded_times=deque(maxlen=120)

    @staticmethod
    def rate(samples,now):
        samples.append(now)
        while len(samples)>1 and now-samples[0]>2:samples.popleft()
        return round((len(samples)-1)/(now-samples[0]),1) if len(samples)>1 and now>samples[0] else 0.
    def offer(self,frame,received,session):
        if time.monotonic()-self.preview.last_requested>3:return
        self.metrics['received']+=1
        self.metrics['received_fps']=self.rate(self.received_times,received)
        if self.queue.full():self.queue.get_nowait();self.metrics['replaced']+=1
        self.queue.put_nowait((frame,received,session))
    async def run(self):
        pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='preview-cpu')
        index=0
        try:
            while True:
                frame,received,session=await self.queue.get()
                started=time.monotonic()
                if session!=self.session() or started-received>.25:continue
                try:
                    width,height,jpeg=await asyncio.get_running_loop().run_in_executor(pool,self.encoder,frame)
                    now=time.monotonic()
                    if session!=self.session() or now-received>.5:continue
                    self.metrics.update(encoded=self.metrics['encoded']+1,encode_ms=round((now-started)*1000,1),receive_to_preview_ms=round((now-received)*1000,1))
                    self.metrics['encoded_fps']=self.rate(self.encoded_times,now)
                    self.preview.publish_video({'session':session,'index':'video-'+str(index),'width':width,'height':height,'received':received,'detections':[],'processing_ms':None,'receive_to_result_ms':None,'encode_ms':self.metrics['encode_ms'],'receive_to_preview_ms':self.metrics['receive_to_preview_ms'],'source_frame_id':None,'source_fps':self.metrics.get('received_fps'),'preview_fps':self.metrics['encoded_fps']},jpeg)
                    index+=1
                except Exception as error:
                    self.metrics.update(errors=self.metrics['errors']+1,last_error=str(error)[:200])
        finally:
            pool.shutdown(wait=True)


def encode_masks(masks):
    """Color layers from already-restored YOLOP road/lane masks; no inference."""
    if masks is None:return None
    import base64
    import cv2
    import numpy as np
    if masks.ndim!=3 or masks.shape[0]!=2 or masks.dtype!=np.bool_:raise ValueError('Invalid YOLOP masks')
    h,w=masks.shape[1:];width=min(640,w);height=max(2,round(h*width/w))
    result={'width':width,'height':height}
    for channel,name,color,alpha in [(0,'road',(30,180,20),85),(1,'lane',(0,220,255),220)]:
        selected=cv2.resize(masks[channel].astype(np.uint8),(width,height),interpolation=cv2.INTER_NEAREST)
        pixels=np.zeros((height,width,4),np.uint8)
        pixels[:,:,:3]=color;pixels[:,:,3]=selected*alpha
        ok,png=cv2.imencode('.png',pixels,[cv2.IMWRITE_PNG_COMPRESSION,1])
        if not ok or len(png)>512*1024:raise ValueError('Segmentation preview encoding failed')
        result[name]=base64.b64encode(png).decode('ascii')
    return result
