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
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), 'rb') as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid()
                or info.st_mode & 0o077 or not 1 <= info.st_size <= limit):
            raise ValueError('private assist file')
        data = stream.read(limit+1)
        if len(data) != info.st_size:
            raise ValueError('changed assist file')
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
    if request(rec,boot,cfg) != value:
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
    for key in ('native','independent','paired','shadow'):
        data = np.asarray(rec[key],float)
        if data.shape != (6,2) or not np.isfinite(data).all() or np.max(abs(data)) > 150:
            raise ValueError('assist path')
    # Match the numerical path, not just a frame counter which can be reused after restart.
    t,x,y = [np.asarray(list(v),float) for v in (md.position.t,md.position.x,md.position.y)]
    if (any(v.shape != (33,) for v in (t,x,y)) or not np.isfinite([t,x,y]).all()
            or t[0] < 0 or t[0] > .01 or np.any(np.diff(t) <= 0) or t[-1] < 3):
        raise ValueError('native model grid')
    if not np.array_equal(t,TIMES):
        raise ValueError('native controller time grid')
    native = np.array([np.interp(PATH_TIMES,t,q-q[0]) for q in (x,y)]).T
    if not np.max(abs(native-rec['native']))<=.000051:
        raise ValueError('native model path changed')
    if (rec.get('direction_inferred',False) or rec.get('path_only',False)) and not math.isclose(
            float(rec['model_curvature']),float(md.action.desiredCurvature),rel_tol=0.,abs_tol=1.e-8):
        raise ValueError('native model turn direction changed')
    if rec.get('path_only',False) and not observer.model_path_support(
            md,native,rec['independent'],rec['paired'],record_side(rec),
            rec['v_kph']/3.6,rec['yaw_rate'],-rec['measured_deg'],rec['vote']['proposal'],rec['vote']['station']):
        raise ValueError('model path support changed')
    return rec


def candidate_path(path, times, rec):
    """Recheck agreement against the current native lane plan, then bound its detached copy."""
    original = np.asarray(path,float)
    times = np.asarray(times,float)
    if (original.shape != (33,3) or times.shape != (33,) or not np.isfinite(original).all()
            or not np.isfinite(times).all() or not np.array_equal(times,TIMES)):
        raise ValueError('native plan path')
    base = np.array([np.interp(PATH_TIMES,times,q-q[0]) for q in original[:,:2].T]).T
    vote,side = rec['vote'],record_side(rec)
    d = float(vote['station'])
    a = observer.offset(base,rec['independent'],d,side)
    b = observer.offset(base,rec['paired'],d,side)
    mode = vote['proposal']
    if a is None or b is None or mode*a <= .18 or mode*b <= .09:
        raise ValueError('native lane plan already accounts for gap')
    original_copy,amount = observer.shadow_path(rec['native'],vote,side)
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
    changed[:,:2] += np.array([np.interp(times,SHIFT_TIMES,q,right=0.) for q in delta.T]).T
    if np.max(np.linalg.norm(changed[:,:2]-original[:,:2],axis=1)) > MAX_SHIFT_M+1.e-10:
        raise ValueError('assist path bound')
    return changed,amount
