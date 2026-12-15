"""Read-only playback of verified local research packages. No control client."""
import asyncio
import json
import re
import zipfile
from pathlib import Path

from aiohttp import web

from .core import immutable_digest as sha256
from .learning_events import read_event
from .research_frames import FrameAssessment
from .rlog_capture import event_manifest


class Library:
    def __init__(self, spool):
        self.spool=Path(spool)
        self.cached=None
        self.lock=asyncio.Lock()

    def path(self, name):
        if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}\.zip',name):
            raise ValueError('잘못된 기록 이름입니다.')
        path=self.spool/name
        if path.is_symlink() or not path.is_file() or path.resolve().parent!=self.spool.resolve():
            raise ValueError('기록 파일을 찾을 수 없습니다.')
        return path

    def index(self):
        items=[]
        for path in sorted(self.spool.glob('*.zip'),key=lambda p:p.name,reverse=True)[:500]:
            try:
                self.path(path.name);m=event_manifest(path)
                items.append(dict(name=path.name,created_utc=m.get('created_utc'),frames=m['frames'],
                                  route=m.get('route_id'),mode=m.get('recording_mode','events')))
            except (OSError,ValueError,KeyError,zipfile.BadZipFile):continue
        return items

    def read(self, name):
        path=self.path(name);s=path.stat();key=(name,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
        if self.cached is not None and self.cached[0]==key:return self.cached[1]
        meta,rows,data=read_event(path)
        import cv2
        import numpy as np
        assessment=FrameAssessment();frames=[]
        start=rows[0]['received_monotonic_s']
        for row in rows:
            masks=None
            if len(row.get('masks',[]))==2:
                layers=[cv2.imdecode(np.frombuffer(data[p],np.uint8),cv2.IMREAD_GRAYSCALE) for p in row['masks']]
                if all(v is not None and v.shape==(row['height'],row['width']) for v in layers):
                    masks=np.stack([v>=128 for v in layers])
            comparison=assessment.observe(row,masks)
            # Recreate display layers separately. Never label a projected estimate
            # as an independent segmentation measurement or training annotation.
            if masks is None and row.get('road_source') == 'modelV2-v1':
                from .native_surface import render
                from .research_frames import native_context
                masks, info = render(row,native_context(row))
                comparison['model_road'] = info
                if masks is not None:
                    row = dict(row, masks=[])
                    for layer,mask in zip(('road','lane'),masks):
                        ok,encoded = cv2.imencode('.png',mask.astype(np.uint8)*255)
                        if not ok:
                            raise ValueError('Invalid projected preview')
                        key = f'projected/{len(frames)}-{layer}.png'
                        row['masks'].append(key)
                        data[key] = encoded.tobytes()
                    rows[len(frames)] = row
            native=comparison['native'];native.pop('native_telemetry',None)
            frames.append(dict(index=len(frames),offset_s=row['received_monotonic_s']-start,
                               width=row['width'],height=row['height'],source_frame_id=row.get('source_frame_id'),
                               source_timestamp_ns=native.get('source_timestamp_ns'),detections=row.get('detections',[]),
                               native=native,assessment={k:v for k,v in comparison.items() if k!='native'},
                               control_application=row.get('control_application') or row.get('track_session',{}).get('application'),
                               has_masks=masks is not None,
                               model_confirmed=row.get('trial_capture',{}).get('model_selection_confirmed') is True))
        value=(dict(name=name,recorded=True,vehicle_control_enabled=False,created_utc=meta.get('created_utc'),
                    route=meta.get('route_id'),recording_mode=meta.get('recording_mode','events'),
                    archive_sha256=sha256(path),frames=frames),rows,data)
        self.cached=(key,value)
        return value

    async def load(self,name):
        async with self.lock:return await asyncio.to_thread(self.read,name)


def add_routes(app,spool):
    library=Library(spool)
    async def page(request):
        return web.Response(text=Path(__file__).with_name('replay.html').read_text(encoding='utf-8'),content_type='text/html')
    async def index(request):
        return web.json_response({'recorded':True,'vehicle_control_enabled':False,'clips':await asyncio.to_thread(library.index)},
                                 headers={'Cache-Control':'no-store'})
    async def clip(request):
        try:
            value,_,_=await library.load(request.query.get('name'))
            return web.json_response(value,headers={'Cache-Control':'no-store'},dumps=lambda v:json.dumps(v,allow_nan=False))
        except (OSError,ValueError,KeyError,IndexError,zipfile.BadZipFile) as error:
            return web.json_response({'error':str(error)[:180]},status=400)
    async def image(request):
        try:
            _,rows,data=await library.load(request.query.get('name'))
            index=int(request.query.get('index','-1'));layer=request.query.get('layer','image')
            if not 0<=index<len(rows) or layer not in ('image','road','lane'):raise ValueError('Invalid frame/layer')
            row=rows[index]
            name=row['image'] if layer=='image' else row['masks'][0 if layer=='road' else 1]
            return web.Response(body=data[name],content_type='image/jpeg' if layer=='image' else 'image/png',
                                headers={'Cache-Control':'private, max-age=300'})
        except (OSError,ValueError,KeyError,IndexError):raise web.HTTPNotFound() from None
    app.router.add_get('/replay',page)
    app.router.add_get('/api/replay',index)
    app.router.add_get('/api/replay/clip',clip)
    app.router.add_get('/api/replay/image',image)
    async def delete(request):
        from .app_update_ui import same_origin
        if not same_origin(request):raise web.HTTPForbidden()
        if request.content_length is None or request.content_length>512:raise web.HTTPBadRequest()
        try:
            body=await request.json()
            if not isinstance(body,dict) or set(body)!={'name','archive_sha256'}:raise ValueError('잘못된 삭제 요청입니다.')
            library.path(body['name'])
            from .storage_policy import delete_event
            result=await asyncio.to_thread(delete_event,library.spool,body['name'],body['archive_sha256'])
            library.cached=None
            return web.json_response(result,headers={'Cache-Control':'no-store'})
        except (ValueError,OSError) as error:
            return web.json_response({'error':str(error)[:180]},status=409)
    app.router.add_post('/api/replay/delete',delete)
