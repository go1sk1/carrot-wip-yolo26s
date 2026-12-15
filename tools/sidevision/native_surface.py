"""Display-only road estimate. Never feeds the USB control observation."""
import asyncio
import json
import math

from .research_frames import CAMERAS, finite, native_context
from .track_bridge import ORIGIN


async def frame_context(record, http):
    """Reuse the exact recorder sample, including under CD210 and local drive."""
    context = native_context(record)
    fid = record.get('source_frame_id')
    if context or http is None or type(fid) is not int or 'trial_capture' in record:
        return context
    # Without research recording, obtain only this exposure. No cross-frame cache.
    async def fetch():
        async with http.get(ORIGIN+'/api/sidevision/shadow_context', params={'frame_id':fid},
                            allow_redirects=False) as response:
            if response.status != 200:
                return {}
            body = bytearray()
            async for chunk in response.content.iter_chunked(8192):
                body.extend(chunk)
                if len(body) > 128*1024:
                    return {}
            return json.loads(body)
    try:
        return await asyncio.wait_for(fetch(), .075)
    except (OSError, ValueError, asyncio.TimeoutError):
        return {}


def render(record, context):
    """CPU rasterization of measured boundaries, with detected footprints subtracted.

    The green area is a geometric candidate within the measured road (or
    just the ego lane). It cannot establish free space behind an occlusion.
    """
    import cv2
    import numpy as np
    from .shadow_decision import verify_context

    try:
        verify_context(context, record)
        if type(record.get('source_timestamp_eof_ns')) is not int or context['timestamp_ns'] != record['source_timestamp_eof_ns']:
            raise ValueError('model_clock_mismatch')
        h, w = record['height'], record['width']
        cal = context['calibration']
        sw, sh, focal = CAMERAS[cal['sensor']]
        if (not 160 <= w <= 2688 or not 96 <= h <= 1520 or abs(w/h-sw/sh) > .02 or cal.get('valid') is not True
                or not finite(cal['height_m']) or not .5 <= cal['height_m'] <= 2.5
                or not all(finite(v) and abs(v) < .3 for v in cal['rpy'])):
            raise ValueError('invalid_projection')
        r, p, y = cal['rpy']
        cr,sr,cp,sp,cy,sy = math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(y),math.sin(y)
        rotation = np.array(((cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr),
                             (sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr),(-sp,cp*sr,cp*cr)))
        model = context['state']['model']
        path = model['position']
        xs = np.asarray(path['x'])
        # Stop at the first reversal. No extrapolation across a stationary prediction.
        end = next((i+1 for i,d in enumerate(np.diff(xs)) if d <= 0), len(xs))
        if end < 4:
            raise ValueError('short_path')
        x = np.arange(max(3., xs[0]), min(xs[end-1],45.)+.001, .5)
        if len(x) < 4:
            raise ValueError('short_path')
        center, z = (np.interp(x,xs[:end],path[key][:end]) for key in ('y','z'))

        def pair(name, scores, lane):
            lines = model.get(name) or []
            q = model.get(scores) or []
            size = 4 if lane else 2
            if len(lines) != size or len(q) != size:
                return None
            sides = []
            for i in ((1,2) if lane else (0,1)):
                if not finite(q[i]) or not (.65 <= q[i] <= 1. if lane else 0. < q[i] <= .5):
                    return None
                lx, ly = (np.asarray(lines[i][k]) for k in ('x','y'))
                if (lx.shape != (33,) or ly.shape != (33,) or not np.all(np.isfinite([lx,ly]))
                        or not np.all(np.diff(lx)>0)):
                    return None
                sides.append(np.interp(x,lx,ly,left=np.nan,right=np.nan))
            return sides

        lane = pair('laneLines','laneLineProbs',True)
        edges = pair('roadEdges','roadEdgeStds',False)
        if not (edges or lane):
            raise ValueError('no_reliable_boundaries')
        a,b = edges or lane
        valid = (a <= center-1.05) & (b >= center+1.05) & (b-a >= 2.5) & (b-a <= 24.)
        if lane:
            left,right = lane
            valid &= ((left <= center-1.05) & (right >= center+1.05) & (right-left >= 2.5)
                      & (right-left <= 4.5) & (a <= left+.2) & (b >= right-.2))
        def project(side):
            forward, lateral, down = rotation @ np.stack((x,side,z))
            if np.any(forward <= .1):
                raise ValueError('behind_camera')
            u = (.5 + focal* lateral / (forward*sw))*w
            v = (.5 + focal*(down+cal['height_m'])/(forward*sh))*h
            return np.rint(np.clip(np.nan_to_num(np.column_stack((u,v))),-16000,16000)).astype(np.int32)
        lp,rp = project(a),project(b)
        if lane:
            ll,rr = project(left),project(right)
        masks = np.zeros((2,h,w),np.uint8)
        # Preserve gaps and never close a polygon across invalid geometry.
        runs = np.flatnonzero(np.diff(np.r_[False,valid,False])).reshape(-1,2)
        for start,stop in runs:
            if stop-start < 4:
                continue
            cv2.fillPoly(masks[0],[np.concatenate((lp[start:stop],rp[start:stop][::-1]))],1)
            if lane:
                cv2.polylines(masks[1],[ll[start:stop],rr[start:stop]],False,1,max(2,w//360))
        if not masks[0].any():
            raise ValueError('no_visible_surface')
        for det in record['detections'][:100]:
            if det['class_id'] in (0,1,2,3,5,7) and det['confidence'] >= .35:
                x1,y1,x2,y2 = map(int,det['box'])
                cv2.rectangle(masks[0],(x1,y1),(x2,y2),0,-1)
        meta = model.get('meta') or {}
        action = model['action']
        turning = abs(action['desiredCurvature']*context['state']['car']['vEgo']) >= .12
        changing = meta.get('laneChangeState','off') not in ('off',0)
        return masks.view(np.bool_), dict(available=True,source='modelV2',lane=bool(lane),edges=bool(edges),
            cutin_allowed=bool(lane and not turning and not changing),display_only=True)
    except (ValueError,KeyError,IndexError,TypeError,OverflowError,ZeroDivisionError,cv2.error) as error:
        return None, dict(available=False,reason=str(error)[:100],display_only=True)
