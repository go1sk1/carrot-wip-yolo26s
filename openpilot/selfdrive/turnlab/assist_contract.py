"""Private closed-course request contract. This module does not publish control messages."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import stat

import numpy as np

from . import turn_observer as observer

LEFT_KPH = 60
RIGHT_KPH = 40
MAX_SHIFT_M = observer.MAX_SHIFT_M
MAX_SOLVE_START_NS = 38_000_000
MAX_MODEL_AGE_NS = 45_000_000
MAX_SPEED_CHANGE_MPS = .5
MIN_EVIDENCE_NS = 2*165_000_000  # Preserve the original reader's three-sample minimum span.
TIMES = np.arange(33,dtype=float)**2*(10./1024.)
PATH_TIMES = np.arange(1,7)*.5
SHIFT_TIMES = np.r_[0.,PATH_TIMES,4.]
REQUEST = Path('/dev/shm/carrot-turnlab-request.json')
CURVATURE = Path('/dev/shm/carrot-turnlab-curvature.json')
RECEIPT = Path('/dev/shm/carrot-turnlab-applied.json')
VIEW = Path('/dev/shm/carrot-turnlab-view.json')


def read_private(path, limit=8192):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid()
                or info.st_mode & 0o077 or not 1 <= info.st_size <= limit):
            raise ValueError('private assist file')
        data = os.read(fd, limit+1)
        if len(data) != info.st_size or os.fstat(fd).st_size != info.st_size:
            raise ValueError('changed assist file')
    finally:
        os.close(fd)
    return json.loads(data)


def profile(root):
    root = Path(root)
    if root.resolve() != root.absolute():
        raise ValueError('assist directory link')
    info = root.stat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError('private assist directory')
    if (root/'profile-transaction.json').exists():
        raise ValueError('pending profile transaction')
    cfg = read_private(root/'assist.json',1024)
    if (not isinstance(cfg,dict) or set(cfg) != {'schema','mode','sha256','left_kph','right_kph'}
            or type(cfg['schema']) is not int or cfg['schema'] != 1 or cfg['mode'] != 'closed_course'
            or not isinstance(cfg['sha256'],str) or not re.fullmatch('[a-f0-9]{64}',cfg['sha256'])
            or type(cfg['left_kph']) is not int or not 8 <= cfg['left_kph'] <= LEFT_KPH
            or type(cfg['right_kph']) is not int or not 8 <= cfg['right_kph'] <= RIGHT_KPH):
        raise ValueError('assist profile')
    registered = read_private(root/'observer.json',1024)
    if registered.get('role') != 'observe' or registered.get('sha256') != cfg['sha256']:
        raise ValueError('assist weight differs from observer')
    return cfg


def evidence_source(record):
    """Preserve the actual guide classification through both mailboxes."""
    guide=record.get('guide')
    path_only=record.get('path_only',False)
    return type(guide) is int and ((guide in (1,2,3) and path_only is False)
                                    or (guide in (0,4) and path_only is True))


def request(record, boot, cfg, *, now=None):
    """A comparison remains a hypothesis until the current native planner approves it."""
    vote = record['vote']
    side=record_side(record)
    cap = cfg['left_kph'] if side == -1 else cfg['right_kph']
    if (record['weight'] != cfg['sha256'] or not record['lateral_active']
            or record['sent_to_planner'] is not False or record['steering_request'] is not False
            or not evidence_source(record) or side not in (-1,1)
            or not observer.MIN_KPH <= record['v_kph'] <= cap
            or not math.isfinite(record['measured_deg'])
            or vote.get('reason') != 'shadow' or vote.get('proposal') not in (-1,1)
            or vote['proposal'] != vote.get('confirmed') or vote.get('count',0) < 3
            or type(record.get('evidence_ns')) is not int or record['evidence_ns'] < MIN_EVIDENCE_NS
            or not 4.5 <= vote.get('station',0.) <= 12.
            or not 0 <= record['decision_ns']-record['published_ns'] < MAX_SOLVE_START_NS
            or (now is not None and not record['decision_ns']<=now<record['published_ns']+MAX_SOLVE_START_NS)):
        return {}
    return dict(schema=1,boot=boot,record=record)


def record_side(record):
    """Validate an inferred direction without pretending that a lamp was on."""
    try:
        indicator=record['indicator'];side=record.get('turn_side',indicator)
        inferred=record.get('direction_inferred',False)
        if type(indicator) is not int or type(side) is not int or type(inferred) is not bool:
            return 0
        if indicator in (-1,1):
            return side if side==indicator and not inferred else 0
        if indicator!=0 or not inferred or side not in (-1,1):
            return 0
        selected=observer.turn_side(0,float(record['v_kph'])/3.6,float(record['yaw_rate']),
                                   -float(record['measured_deg']),record['native'],float(record['model_curvature']))
        return side if selected==side else 0
    except (KeyError,ValueError,TypeError,IndexError):
        return 0


def trace_direction(trace,indicator,side):
    """Old traces remain usable only with their real, matching direction lamp."""
    inferred=bool(getattr(trace,'directionInferred',False))
    saved=int(getattr(trace,'indicator',0))
    if inferred:
        return indicator==saved==0 and side in (-1,1)
    return indicator==side and indicator in (-1,1) and saved in (0,indicator)


def checked_request(value, cfg, boot, md, published, now, *, max_age_ns=MAX_MODEL_AGE_NS):
    if (not isinstance(value,dict) or set(value) != {'schema','boot','record'}
            or type(value['schema']) is not int or value['schema'] != 1 or value['boot'] != boot):
        raise ValueError('assist session')
    rec = value['record']
    if request(rec,boot,cfg) != value or type(rec.get('approach',False)) is not bool:
        raise ValueError('assist proposal')
    for key in ('frame','wide','capture_ns','model_ns','published_ns','decision_ns','indicator','guide'):
        if type(rec[key]) is not int:
            raise ValueError('assist integer')
    if (not 0 < rec['frame'] == md.frameId or not 0 < rec['wide'] == md.frameIdExtra
            or rec['published_ns'] != published or not 0 < rec['model_ns'] == md.timestampEof
            or abs(rec['capture_ns']-rec['model_ns']) > 8_000_000
            or not max(rec['capture_ns'],rec['model_ns']) <= published <= rec['decision_ns'] <= now
            or now-published >= max_age_ns or now-min(rec['capture_ns'],rec['model_ns']) >= 200_000_000):
        raise ValueError('assist frame or deadline')
    paths = np.asarray([rec[k] for k in ('native','independent','paired','shadow')],float)
    if paths.shape != (4,6,2) or not np.isfinite(paths).all() or abs(paths).max() > 150:
        raise ValueError('assist path')
    # Match the numerical path, not just a frame counter which can be reused after restart.
    native=observer.native_points(md.position)
    if not abs(native-paths[0]).max()<=.000051:
        raise ValueError('native model path changed')
    if (rec.get('direction_inferred',False) or rec.get('path_only',False)) and not math.isclose(
            float(rec['model_curvature']),float(md.action.desiredCurvature),rel_tol=0.,abs_tol=1.e-8):
        raise ValueError('native model turn direction changed')
    if rec.get('path_only',False) and not observer.model_path_support(
            md,native,paths[1],paths[2],rec.get('turn_side',rec['indicator']),
            rec['v_kph']/3.6,rec['yaw_rate'],-rec['measured_deg'],rec['vote']['proposal'],rec['vote']['station']):
        raise ValueError('model path support changed')
    return rec


# Time knots are identical on every validated native frame. Interpolate the
# signed displacement along the common normal with zero initial slope. Straight
# chords imply an instantaneous heading step followed by zero curvature.
_INTERVAL=np.searchsorted(SHIFT_TIMES,TIMES,side='right').clip(1,len(SHIFT_TIMES)-1)-1
_WIDTH=np.diff(SHIFT_TIMES)
_H=_WIDTH[_INTERVAL]
_U=((TIMES-SHIFT_TIMES[_INTERVAL])/_H).clip(0.,1.)
_C0=(1.+2.*_U)*(1.-_U)**2
_C1=_U*(1.-_U)**2*_H
_C2=_U**2*(_U-1.)*_H


def approach_grid(delta):
    """Shape-preserving Hermite interpolation of a detached 6-point edit."""
    values=np.sqrt(np.einsum('ij,ij->i',delta,delta))
    slopes=(values[1:]-values[:-1])/_WIDTH
    a,b=slopes[:-1],slopes[1:]
    # Steffen's monotone derivatives, with zero slopes at both endpoints.
    chord=(a*_WIDTH[1:]+b*_WIDTH[:-1])/(_WIDTH[1:]+_WIDTH[:-1])
    rate=np.zeros(8)
    rate[1:-1]=(np.sign(a)+np.sign(b))*np.minimum(np.minimum(abs(a),abs(b)),.5*abs(chord))
    i=_INTERVAL
    left,right=values[i],values[i+1]
    sample=_C0*left+(1.-_C0)*right+_C1*rate[i]+_C2*rate[i+1]
    weight=np.divide(sample-left,right-left,out=1.-_C0,where=right!=left).clip(0.,1.)
    return (1.-weight[:,None])*delta[i]+weight[:,None]*delta[i+1]


def candidate_path(path, times, rec):
    """Recheck agreement against the current native lane plan, then bound its detached copy."""
    original = np.asarray(path,float)
    times = np.asarray(times,float)
    if (original.shape != (33,3) or not np.isfinite(original).all() or not np.array_equal(times,TIMES)):
        raise ValueError('native plan path')
    base = np.array([np.interp(PATH_TIMES,times,q-q[0]) for q in original[:,:2].T]).T
    vote,side = rec['vote'],record_side(rec)
    d = float(vote['station'])
    a,b = observer.offsets(base,rec['independent'],rec['paired'],d,side)
    mode = vote['proposal']
    if a is None or b is None or mode*a <= .18 or mode*b <= .09:
        raise ValueError('native lane plan already accounts for gap')
    approach=rec.get('approach',False)
    if approach is True:
        original_copy,amount=observer.supported_path(rec['native'],vote,side,rec['independent'],rec['paired'],
                                                      rec['v_kph']/3.6,rec['yaw_rate'],plan=base)
    elif approach is False:
        original_copy,amount = observer.shadow_path(rec['native'],vote,side)
    else:
        raise ValueError('approach flag')
    if (not np.max(abs(original_copy-rec['shadow']))<=.000031
            or not math.isclose(amount,rec['peak_m'],rel_tol=0.,abs_tol=.00001)
            or not math.isfinite(amount) or mode*amount <= 0 or abs(amount) > MAX_SHIFT_M
            or min(mode*a,mode*b) < abs(amount)):
        raise ValueError('native gap geometry')
    # Transfer the producer's actual six-point displacement unchanged. Neither
    # speed nor acceptance checks rescale it. Outside its 3 s prediction, return
    # to the native path by 4 s rather than extending an unobserved correction.
    delta = np.zeros((8,2))
    delta[1:-1] = np.asarray(rec['shadow'])-np.asarray(rec['native'])
    changed = original.copy()
    if approach:
        changed[:,:2]+=approach_grid(delta)
    else:
        # A previous-version observation still describes straight chords.
        changed[:,:2]+=np.array([np.interp(times,SHIFT_TIMES,q,right=0.) for q in delta.T]).T
    if not np.linalg.norm(changed[:,:2]-original[:,:2],axis=1).max() <= MAX_SHIFT_M+1.e-10:
        raise ValueError('assist path bound')
    return changed,amount
