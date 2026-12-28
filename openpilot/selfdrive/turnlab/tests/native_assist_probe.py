"""Isolated native MPC response probe. No subscriptions, publishers, CAN or actuation."""
from copy import copy
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from openpilot.cereal import car,messaging
from openpilot.common.params import Params
from openpilot.selfdrive.controls.lib.lateral_mpc_lib.lat_mpc import LateralMpc
from openpilot.selfdrive.controls.lib.lateral_planner import yaw_from_path_no_scipy
from openpilot.selfdrive.controls.lib import drive_helpers
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.turnlab import assist_contract as c,turn_observer as observer
from openpilot.selfdrive.turnlab.assist_response import (_seed_solver,_native_history,bounded_plan,_response_aligned,
    bounded_difference,samples,curvature_difference,_k5_delay_contract)


def run():
    params=Params()
    cp=messaging.log_from_bytes(params.get('CarParamsPersistent'),car.CarParams)
    if cp.carFingerprint != 'KIA_K5_DL3_24' or cp.notCar:
        raise ValueError('K5 parameter snapshot required')
    assert _k5_delay_contract(cp)
    times=np.asarray(ModelConstants.T_IDXS,float).copy()
    factor1=cp.wheelbase-cp.centerToFront
    factor2=cp.centerToFront*cp.mass/(cp.wheelbase*cp.tireStiffnessRear)
    weights=(1.,.11,0.,.04,700.)
    results=[]
    for side,cap in ((-1,60),(1,40)):
        for kph in (12,20,30,40,cap):
            speed=kph/3.6
            v=np.full(33,speed)
            k=side*.01
            path=np.column_stack((np.sin(speed*times*k)/k,(1.-np.cos(speed*times*k))/k,np.zeros(33)))
            yaw=speed*times*k
            rate=np.full(33,speed*k)
            p=np.column_stack((v,np.clip(factor1-factor2*v*v,0.,np.inf)))
            x0=np.array([0.,0.,0.,max(speed,6.)*k])
            native=LateralMpc(); native.set_weights(*weights)
            for _ in range(12):
                native.run(x0,p,path[:,1],yaw,rate)
            previous=_native_history(native)
            native.run(x0,p,path[:,1],yaw,rate)
            baseline=NS(lat_mpc=native,solution_invalid_cnt=0,v_plan=v,path_xyz=path,
                        plan_yaw=yaw,plan_yaw_rate=rate,t_idxs=times,lanelines_active=False)
            saved=(native.x_sol.copy(),native.u_sol.copy(),x0.copy())
            six=np.column_stack([np.interp(np.arange(1,7)*.5,times,q) for q in path[:,:2].T])
            for kind in (-1,1):
                ind=six.copy(); ind[:,1]+=side*kind*np.arange(1,7)*.3
                paired=six+.7*(ind-six)
                station=min(12.,1.7*speed)
                a=observer.offset(six,ind,station,side)
                b=observer.offset(six,paired,station,side)
                vote=dict(reason='shadow',raw=kind,confirmed=kind,proposal=kind,count=4,station=station,
                          independent_m=a,joint_m=b,sustained_m=min(abs(a),abs(b)))
                shadow,amount=observer.shadow_path(six,vote,side)
                rec=dict(native=six.tolist(),independent=ind.tolist(),paired=paired.tolist(),shadow=shadow.tolist(),
                         peak_m=amount,indicator=side,vote=vote)
                changed,actual=c.candidate_path(path,times,rec)
                assert actual==amount
                new_yaw,new_rate=yaw_from_path_no_scipy(changed,v,smooth_window=5,clip_rate=2.,align_first_yaw=None)
                old_yaw,old_rate=yaw_from_path_no_scipy(path,v,smooth_window=5,clip_rate=2.,align_first_yaw=None)
                auxiliary=LateralMpc(); auxiliary.set_weights(*weights)
                _seed_solver(auxiliary,native,previous)
                auxiliary.run(x0,p,changed[:,1],yaw+new_yaw-old_yaw,rate+new_rate-old_rate)
                plan=copy(baseline); plan.lat_mpc=auxiliary
                delta={'delta_y':-(changed[:,1]-path[:,1])}
                for lane in (False,True):
                    baseline.lanelines_active=lane
                    bounds=bounded_plan(baseline,plan,NS(action=NS(desiredCurvature=k)),speed,verified_delay=True)
                    response={str(delay):_response_aligned(baseline,plan,k,delta,(0.,.13,delay,k,k,0.,speed),cp,drive_helpers)
                              for delay in (.1,.37,.8,1.)}
                    isolated={}
                    for delay in (.1,.37,.8,1.):
                        try:
                            isolated[str(delay)]=curvature_difference(samples(baseline),samples(plan),cp,speed,
                                0.,.13,delay,side*kind,drive_helpers)
                        except ValueError:
                            isolated[str(delay)]=None
                    results.append(dict(side=side,kph=kph,kind=kind,lane=lane,raw_shift_m=amount,
                        unchanged_amount=actual==amount,solver_status=int(auxiliary.solution_status),
                        bounds=bool(bounds),response={key:bool(val) for key,val in response.items()},
                        differential_bounds=bounded_difference(baseline,plan,speed),isolated_curvature=isolated,
                        solve_ms=float(auxiliary.solve_time*1000.)))
                np.testing.assert_array_equal(native.x_sol,saved[0])
                np.testing.assert_array_equal(native.u_sol,saved[1])
                np.testing.assert_array_equal(x0,saved[2])
    return dict(mode='isolated native MPC, matched steady-state model and fixed K5 parameters; no vehicle control',
                cases=results,native_state_unchanged=True)


if __name__ == '__main__':
    def forbidden(*args,**kwargs):
        raise AssertionError('Live publisher forbidden during native probe')
    with patch.object(messaging,'PubMaster',forbidden),patch.object(messaging,'pub_sock',forbidden):
        result=run()
    print(json.dumps(result,allow_nan=False,separators=(',',':')))
