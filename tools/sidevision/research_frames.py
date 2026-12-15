"""Recorded-frame comparisons. Numerical disagreement is a review cue, not truth."""
import math

CAMERAS = {'ar0231': (1928, 1208, 2648.), 'ox03c10': (1928, 1208, 2648.),
           'os04c10': (1344, 760, 1141.5)}


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def native_context(row):
    return row.get('native_context') or row.get('trial_capture', {}).get('source_context') or {}


def native_view(row):
    result = dict(available=False, reason='exact_native_context_unavailable', path_pixels=[],
                  source_frame_id=row.get('source_frame_id'), actual_application_verified=False)
    try:
        context = native_context(row)
        state, calibration = context['state'], context['calibration']
        fid, stamp = row['source_frame_id'], row['source_timestamp_eof_ns']
        stamp_source = 'road_camera_eof'
        if stamp is None:
            # Older archives retained the validated frame clock in trial_capture.
            # Recheck its original route, frame, clock, sources and model arrays.
            trial = row.get('trial_capture', {})
            if (trial.get('schema') not in ('sidevision-cd210-trial-v1','sidevision-driving-model-trial-v2') or trial.get('available') is not True
                    or trial.get('source_frame_id') != fid or type(trial.get('source_timestamp_ns')) is not int):
                raise ValueError('recorded_exact_frame_clock_unavailable')
            from .shadow_decision import verify_context
            verify_context(context, row)
            stamp = trial['source_timestamp_ns']
            stamp_source = 'recorded_exact_frame_context'
        if (context.get('available') is not True or context['frame_id'] != fid or state['frame_id'] != fid
                or type(stamp) is not int or abs(context['timestamp_ns']-stamp) > 1_000_000
                or calibration.get('valid') is not True):
            raise ValueError('native_frame_or_calibration_mismatch')
        sw, sh, focal = CAMERAS[calibration['sensor']]
        width, height = row['width'], row['height']
        if not 160 <= width <= 2688 or not 96 <= height <= 1520 or abs(width/height-sw/sh) > .02:
            raise ValueError('unknown_or_cropped_camera')
        rpy, camera_height = calibration['rpy'], calibration['height_m']
        if len(rpy) != 3 or any(not finite(v) or abs(v) > .3 for v in rpy) or not finite(camera_height) or not .5 <= camera_height <= 2.5:
            raise ValueError('invalid_native_calibration')
        r,p,y = rpy
        cr,sr,cp,sp,cy,sy = math.cos(r),math.sin(r),math.cos(p),math.sin(p),math.cos(y),math.sin(y)
        rotation = ((cy*cp,cy*sp*sr-sy*cr,cy*sp*cr+sy*sr),
                    (sy*cp,sy*sp*sr+cy*cr,sy*sp*cr-cy*sr),(-sp,cp*sr,cp*cr))
        model = state['model']; path = model['position']
        if any(len(path[k]) != 33 or any(not finite(v) for v in path[k]) for k in ('x','y','z')):
            raise ValueError('invalid_native_path')
        pixels = []
        for point in zip(path['x'],path['y'],path['z']):
            if not 3 <= point[0] <= 60: continue
            forward,right,down = (sum(a*b for a,b in zip(axis,point)) for axis in rotation)
            if forward <= .1: continue
            u = (focal*right/forward+sw/2)*width/sw
            v = (focal*(down+camera_height)/forward+sh/2)*height/sh
            if -width <= u <= 2*width and 0 <= v <= height*1.5: pixels.append([u,v])
        action = {k:v for k,v in model['action'].items() if finite(v)}
        speed = state['car'].get('vEgo')
        result.update(available=True,reason='same_recorded_frame',path_pixels=pixels,native_action=action,
                      driving_model=row.get('trial_capture',{}).get('driving_model'),
                      source_timestamp_ns=stamp,timestamp_source=stamp_source,
                      speed_kph=speed*3.6 if finite(speed) else None,
                      published_track_request=model.get('sidevisionTrack'),
                      native_telemetry=context.get('native_telemetry', {}))
    except (KeyError, ValueError, TypeError, IndexError, ZeroDivisionError) as error:
        result['reason'] = str(error)[:120]
    return result


class FrameAssessment:
    def __init__(self):
        self.identity = None
        self.road_disagreements = 0

    def observe(self, row, masks):
        import numpy as np

        from .cutin_observer import LaneEntry, Obs, lane_bounds
        identity = (row.get('session'),row.get('route_id'))
        if self.identity != identity:
            self.identity = identity; self.logic = LaneEntry(); self.road_disagreements = 0
        native = native_view(row)
        result = dict(schema='sidevision-research-frame-v1',native=native,events=[],possible_disagreements=[],
                      human_review_required=True,actual_application_verified=False)
        curvature = native.get('native_action',{}).get('desiredCurvature')
        if finite(curvature) and abs(curvature) >= .002: result['events'].append('native_curve')
        if masks is None or masks.dtype != np.bool_ or masks.shape != (2,row['height'],row['width']):
            result['perception_reason'] = ('native_road_no_independent_masks' if row.get('road_source')=='modelV2-v1'
                                           else 'road_lane_masks_unavailable')
            return result
        samples = [(int(u),int(v)) for u,v in native['path_pixels'] if 0 <= u < row['width'] and 0 <= v < row['height']]
        if native['available'] and len(samples) >= 3:
            ratio = sum(bool(masks[0,v,u]) for u,v in samples)/len(samples)
            result['native_path_in_yolop_road_fraction'] = ratio
            self.road_disagreements = self.road_disagreements+1 if ratio < .8 else 0
            if self.road_disagreements >= 3: result['possible_disagreements'].append('native_path_outside_yolop_road')
        else: self.road_disagreements = 0
        request = native.get('published_track_request') or {}
        accel = native.get('native_action',{}).get('desiredAcceleration')
        if (request.get('longitudinalActive') is True and finite(request.get('accelerationLimit'))
                and request['accelerationLimit'] < 0 and finite(accel) and accel > 0):
            result['possible_disagreements'].append('native_acceleration_vs_yolo_deceleration_request')
        t = row['received_monotonic_s']; self.logic.advance(t); seen=set(); entries=[]
        for d in row.get('detections',[])[:300]:
            tid = d.get('track_id')
            if type(tid) is not int or d.get('class_id') not in (2,3,5,7) or d.get('confidence',0) < .35: continue
            seen.add(tid)
            x1,_y1,x2,y2 = d['box']; x=(x1+x2)/2; y=int(y2+.015*row['height'])
            if not .60*row['height'] < y < .94*row['height'] or x2-x1 < .018*row['width']: continue
            bounds = lane_bounds(masks[1],y,np)
            if bounds is None: continue
            left,right = bounds
            item = self.logic.update(tid,Obs(t,row.get('source_frame_id') or row['index'],(x-left)/(right-left),
                                             x/row['width'],(right-left)/row['width'],tuple(d['box'])))
            if item is not None: entries.append(item)
        self.logic.done.intersection_update(seen)
        result['cutin_observations'] = entries
        if entries: result['events'].append('yolo_lane_entry_observed')
        if request.get('reason') == 'confirmed_cutin': result['events'].append('published_cutin_deceleration_request')
        return result
