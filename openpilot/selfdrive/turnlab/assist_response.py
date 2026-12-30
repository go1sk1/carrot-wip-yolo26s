"""K5 native-MPC equivalence and direction checks, shared with the reviewed YOLOP solve."""

from __future__ import annotations

import math

import numpy as np


def bounded_difference(baseline, proposed, speed):
    """Bound the isolated MPC difference without switching the native selector."""
    old,new=baseline.lat_mpc,proposed.lat_mpc
    if (baseline.solution_invalid_cnt or old.solution_status or new.solution_status
            or not 0 <= old.cost <= 1.e6 or not 0 <= new.cost <= 1.e6
            or old.x_sol.shape != (33,4) or new.x_sol.shape != (33,4)
            or not all(np.isfinite(v).all() for v in (old.x_sol,new.x_sol,new.u_sol,baseline.v_plan))):
        return False
    if (abs(new.x_sol[:17,1]-old.x_sol[:17,1]).max() > .35
            or abs(new.x_sol[:17,2]-old.x_sol[:17,2]).max() > .035
            or (new.x_sol[1:17,0]<=new.x_sol[:16,0]).any() or (old.x_sol[1:17,0]<=old.x_sol[:16,0]).any()):
        return False
    v=np.maximum(baseline.v_plan[:17],6.)
    return bool(np.max(abs((new.x_sol[:17,3]-old.x_sol[:17,3])/v))*speed**2 <= .30)


def samples(planner):
    x=planner.lat_mpc.x_sol[:17]
    v=np.maximum(planner.v_plan[:17],6.)
    return dict(psis=x[:,2].astype(np.float32).tolist(),
                curvatures=(x[:,3]/v).astype(np.float32).tolist(),
                distances=x[:,0].astype(np.float32).tolist())


def curvature_difference(original, proposed, vehicle, speed, manual, smooth, live, direction, helpers):
    """Lane-mode response and the default for callers without a verified selector."""
    return curvature_response(original,proposed,vehicle,speed,manual,smooth,live,direction,helpers)[0]


def curvature_response(original, proposed, vehicle, speed, manual, smooth, live, direction, helpers, *, release=None):
    """Compare both independent solves in the active controller's reference frame."""
    values=np.asarray([[src[k] for k in ('psis','curvatures','distances')] for src in (original,proposed)],float)
    if values.shape!=(2,3,17) or not np.isfinite(values).all():
        raise ValueError('curvature sample')
    distance=values[:,2]
    if abs(distance[:,0]).max()>1.e-5 or (distance[:,1:]<=distance[:,:-1]).any():
        raise ValueError('curvature distance')
    if direction not in (-1,1) or not all(map(math.isfinite,(speed,manual,smooth,live))):
        raise ValueError('curvature state')
    delays=[(manual or live)+smooth]
    if not manual:
        lo,hi=max(.01,live-.1)+smooth,min(1.,live+.1)+smooth
        delays.extend((lo,hi))
        delays.extend(t for t in helpers.ModelConstants.T_IDXS[:17] if lo < t < hi)
    lag=np.asarray(delays,float)
    def targets(src):
        result=helpers.get_lag_adjusted_curvature(vehicle,speed,src['psis'],src['curvatures'],lag,src['distances'])
        if np.shape(result)!=lag.shape:
            raise ValueError('incomplete MPC response')
        return result
    old,new=targets(original),targets(proposed)
    difference=new-old
    if not np.isfinite(difference).all():
        raise ValueError('invalid MPC response')
    if (direction*difference).min()>1.e-8:
        return float(difference[0]),False
    if release is None or not np.array_equal(old,new):
        raise ValueError('opposite or ineffective MPC response')

    # With lane lines off, controlsd follows modelV2.action, not the lane
    # solver's absolute heading. Both proxies can hit the very same turn-side
    # rate limit. Only a reduction is eligible and it must fit the *actual*
    # native model step, without clipping either endpoint or changing modes.
    desired,previous,side=release
    if (side not in (-1,1) or direction!=-side or not all(map(math.isfinite,release))
            or side*desired<=0 or side*previous<=0 or speed<2.):
        raise ValueError('invalid model reference')
    step=helpers.MAX_LATERAL_JERK*helpers.DT_MDL/speed**2
    grid=helpers.ModelConstants.T_IDXS[:17]
    lag=np.maximum(lag,.01)
    def response(src):
        start=src['curvatures'][0]
        length=np.interp(lag,grid,src['distances'])
        if (side*start<=0 or abs(src['psis'][0])>1.e-5 or length.min()<=.001
                or abs(old-(start+side*step)).max()>1.e-10):
            raise ValueError('not a common turn-side limit')
        heading=np.interp(lag,grid,src['psis'])
        return 2.*heading/length-start,np.interp(lag,grid,src['curvatures'])
    base,k_base=response(original)
    edited,k_edited=response(proposed)
    relative=edited-base
    adjusted=desired+relative
    # Verify the direction of the heading and the local curvature at the
    # measured lag, its neighbourhood and every intervening interpolation knot.
    if (not np.isfinite([base,edited,k_base,k_edited,adjusted]).all()
            or (side*(edited-old)).min()<=0. or (direction*relative).min()<=1.e-8
            or (direction*(k_edited-k_base)).min()<=1.e-8 or (side*k_edited).min()<=0.
            or (side*adjusted).min()<=0. or abs(relative).max()*speed**2>.30
            or max(abs(desired-previous),abs(adjusted-previous).max(),abs(relative).max())>step):
        raise ValueError('unconfirmed model reduction')
    return float(relative[0]),True

def _k5_delay_contract(vehicle):
    """Only recognise the actual K5 control time grid and lag estimator."""
    try:
        if vehicle is None or vehicle.carFingerprint != "KIA_K5_DL3_24" or vehicle.notCar:
            return False
        from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N, ModelConstants
        from openpilot.selfdrive.locationd.lagd import MAX_LAG
        times = ModelConstants.T_IDXS[:17]
        return bool(CONTROL_N == len(times) == 17 and times[0] == 0. and times[11] >= 1.18 and
                    np.isfinite(times).all() and np.all(np.diff(times) > 0.) and
                    .0 < MAX_LAG <= 1. and 0. < vehicle.steerActuatorDelay + .2 <= 1.)
    except Exception:
        return False

def bounded_plan(baseline, proposed, md, speed, *, verified_delay=False):
    """Check the two native MPC solutions and the model's own initial curvature."""
    old, new = baseline.lat_mpc, proposed.lat_mpc
    if (baseline.solution_invalid_cnt or old.solution_status or new.solution_status or
            not 0 <= old.cost <= 1e6 or not 0 <= new.cost <= 1e6):
        return False
    if not all(np.isfinite(a).all() for a in (old.x_sol,new.x_sol,new.u_sol,proposed.v_plan)):
        return False
    if new.x_sol.shape != old.x_sol.shape or new.x_sol.shape != (33,4):
        return False
    if (np.max(np.abs(new.x_sol[:17,1]-old.x_sol[:17,1])) > .35 or
            np.max(np.abs(new.x_sol[:17,2]-old.x_sol[:17,2])) > .035 or
            np.any(np.diff(new.x_sol[:17,0]) <= 0) or np.any(np.diff(old.x_sol[:17,0]) <= 0)):
        return False
    v = np.maximum(baseline.v_plan[:17],6.)
    difference = (new.x_sol[:17,3]-old.x_sol[:17,3])/v
    if np.max(abs(difference) * speed**2) > .30:
        return False
    # When this is the first available lane plan in a turn, reject a step
    # away from the current native driving model, even for a small path edit.
    if not baseline.lanelines_active:
        desired = float(md.action.desiredCurvature)
        initial = float(new.x_sol[0,3]/v[0])
        bound = min(.004, .20/speed**2)
        if not np.isfinite(desired) or abs(initial-desired) > bound:
            return False
        # controlsd uses 2*psi/distance - k0 and then clips towards k0.
        # The ratio of linearly interpolated psi and distance lies between
        # endpoint ratios on monotone positive distances. Check the entire
        # delay horizon before allowing a move off the raw model.
        dist = new.x_sol[1:17, 0]
        if np.any(dist <= 0.) or abs(new.x_sol[0, 0]) > 1e-5 or abs(new.x_sol[0, 2]) > 1e-5:
            return False
        effective = 2.*new.x_sol[1:17, 2]/dist-initial
        if abs(desired) >= .001 and np.any(effective*desired <= 0.):
            return False
        if not verified_delay:
            if np.max(abs(effective-desired)) > bound:
                return False
        else:
            # A changing turn at t=2.5 s need not equal the instantaneous
            # curvature. The K5 controller cannot sample past knot 11 with
            # a verified lag <= 1 s and smoothing <= 0.15 s. Check every
            # earlier knot against the instantaneous native target.
            if (np.max(abs(effective[:11]-desired)) > bound or
                    np.any(old.x_sol[1:17,0] <= 0.) or abs(old.x_sol[0,0]) > 1e-5 or
                    abs(old.x_sol[0,2]) > 1e-5):
                return False
            original = 2.*old.x_sol[1:17,2]/old.x_sol[1:17,0] - old.x_sol[0,3]/v[0]
            # Keep the entire future inside the same bound relative to
            # the native MPC. Cross-check neighbouring endpoints too, so
            # different interpolated distances cannot hide a larger change.
            if (np.max(abs(original[:11]-desired)) > bound or
                    np.max(abs(effective-original)) > bound or
                    np.max(abs(effective[1:]-original[:-1])) > bound or
                    np.max(abs(effective[:-1]-original[1:])) > bound or
                    (abs(desired) >= .001 and np.any(original*desired <= 0.))):
                return False
    return True

def _response_aligned(baseline, proposed, desired, change, state, vehicle, helpers):
    """Veto a lane-mode handoff that moves against the requested path.

    A change of sign between left-positive images and right-positive
    curvatures is intentional. Reject paths asking for both directions.
    Never adjust a solver output, controller parameter or actuator here.
    """
    manual, smooth, live, previous, last, roll, speed = state
    delta = np.asarray(change["delta_y"], dtype=float)
    if delta.shape != (33,) or not np.isfinite(delta).all() or not np.isfinite(desired):
        return False
    direction = -np.sign(delta[np.argmax(abs(delta))])
    if direction == 0 or np.any(direction*delta > 1.e-7):
        return False

    # Use the same float32 samples as the published cereal lateralPlan.
    # Check the measured lag and a 100 ms neighbourhood, including every
    # intervening interpolation knot. Manual lag is fixed by the user.
    lag = (manual or live) + smooth
    delays = [lag]
    if not manual:
        lo, hi = max(.01, live-.1)+smooth, min(1., live+.1)+smooth
        delays.extend([lo, hi])
        delays.extend(t for t in helpers.ModelConstants.T_IDXS[:17] if lo < t < hi)
    v = np.maximum(baseline.v_plan[:17], 6.)

    def targets(plan):
        x = plan.lat_mpc.x_sol[:17]
        yaw = x[:, 2].astype(np.float32).tolist()
        curve = (x[:, 3]/v).astype(np.float32).tolist()
        distance = x[:, 0].astype(np.float32).tolist()
        return np.asarray([helpers.get_lag_adjusted_curvature(
            vehicle, speed, yaw, curve, d, distance) for d in delays])

    old, new = targets(baseline), targets(proposed)
    native = old if baseline.lanelines_active else desired
    isolated = direction*(new-old)
    effect = direction*(new-native)
    if (not np.isfinite([old, new]).all() or np.min(isolated) < 1.e-6 or np.min(effect) < 1.e-6 or
            np.max(effect) > min(.004, .20/speed**2) or np.any(effect > 2.*isolated)):
        return False

    # Changing useLaneLines also changes smoothing. Check the next native
    # control step from both reported previous targets. Curvature clipping
    # is monotone but can hide the whole benefit, in which case abstain.
    worst = new[np.argmin(direction*new)]
    reference = old[np.argmax(direction*old)] if baseline.lanelines_active else desired

    def step(start, target, tau):
        alpha = 1.-np.exp(-helpers.DT_CTRL/tau) if tau > 0. else 1.
        value = start + alpha*(target-start)
        return helpers.clip_curvature(speed, start, value, roll)[0]

    for start in (previous, last):
        tau = smooth if baseline.lanelines_active else helpers.laneless_curvature_smooth_tau(speed, desired, start)
        actual = step(start, worst, smooth)
        original = step(start, reference, tau)
        if not 1.e-8 <= direction*(actual-original) <= min(.004, .20/speed**2):
            return False
    return True

def _native_history(native):
    # update() overwrites both buffers in place. Save the previous native
    # iterate before its solve, never the next (possibly corrected) path.
    if native.solution_status or native.x_sol.shape != (33, 4) or native.u_sol.shape != (32, 1):
        raise ValueError("native iterate unavailable")
    x, u = native.x_sol.copy(), native.u_sol.copy()
    if not np.isfinite(x).all() or not np.isfinite(u).all():
        raise ValueError("invalid native iterate")
    return x, u

def _seed_solver(solver, native, history):
    # The K5 solver performs a real-time iteration. Starting from zeros
    # changes its linearisation even with identical references. Recreate
    # the native warm start in the auxiliary solver only.
    target = solver.solver
    if solver is native or target is native.solver:
        raise ValueError("auxiliary solver must be independent")
    x, u = history
    for i, value in enumerate(x):
        target.set(i, "x", value)
    for i, value in enumerate(u):
        target.set(i, "u", value)
