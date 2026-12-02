"""Candidate plan -> native Carrot plan/action, for offline replay only.

No network, Params, CAN, or vehicle enable switch. This release has no approved
vehicle policy. Native acceleration/curvature helpers are supplied by Carrot.
"""
import numpy as np

SCHEMA = 'sidevision-control-replay-v1'
TIMES = np.array([10 * (i / 32) ** 2 for i in range(33)], dtype=np.float64)


def base_plan(plan):
    return np.column_stack((plan[:, 0], plan[:, 1], np.linalg.norm(plan[:, 3:6], axis=1)))


def adapt(output, packet, *, simulation, frame_id, timestamp_ns, now_ns,
          fingerprint, v_ego, lat_action_t, long_action_t, stopping_speed,
          get_accel, get_curvature):
    """Return a copy only for a valid, bound offline candidate; otherwise identity.

Replacing position alone is insufficient when Carrot's model supplies `action`.
We add the plan-derived decision difference to that action, preserving its
baseline. Existing modeld smoothing and subsequent control limits still run.
This is a sensitivity experiment, NOT validated vehicle-control authority.
"""
    status = {'vehicle_control_enabled': False, 'replay_applied': False}
    def reject(reason): return output, {**status, 'reason': reason}
    if not simulation:
        return reject('vehicle_policy_not_released')
    if packet is None:
        return reject('candidate_missing')
    try:
        if packet['schema'] != SCHEMA or packet['perception_fingerprint'] != fingerprint:
            return reject('version_mismatch')
        if packet['frame_id'] != frame_id or packet['timestamp_ns'] != timestamp_ns:
            return reject('frame_identity_mismatch')
        if not 0 <= now_ns - timestamp_ns <= 200_000_000:
            return reject('stale_or_future_frame')
        native = np.asarray(output['plan'])
        if native.shape != (1, 33, 15) or not np.isfinite(native).all():
            return reject('invalid_native_plan')
        old = native[0].astype(np.float64)
        baseline = base_plan(old)
        reference = np.asarray(packet['base_plan'], dtype=np.float64)
        candidate = np.asarray(packet['plan'], dtype=np.float64)
        if (reference.shape != (33, 3) or candidate.shape != (33, 3)
                or not np.isfinite(reference).all() or not np.isfinite(candidate).all()):
            return reject('invalid_candidate')
        if not np.allclose(reference, baseline, atol=1e-4, rtol=0):
            return reject('baseline_identity_mismatch')
        delta = candidate - reference
        if np.any(np.abs(delta) > np.array([10., 3., 5.]) + 1e-4):
            return reject('residual_out_of_range')
        if np.any(candidate[:, 2] < 0) or np.any(candidate[:, 2] > 60):
            return reject('speed_out_of_range')
        if not np.isfinite([v_ego, lat_action_t, long_action_t, stopping_speed]).all():
            return reject('invalid_vehicle_context')
        if v_ego < 0 or not .02 <= lat_action_t <= 2 or not .02 <= long_action_t <= 2:
            return reject('invalid_action_delay')
        if not np.any(delta):
            return reject('zero_residual')
        # Add residuals to native vectors. A zero residual preserves every native
        # channel, rather than rebuilding all trajectories from a 3-value plan.
        changed = old.copy()
        changed[:, :2] += delta[:, :2]
        direction = old[:, 3:6] / np.maximum(baseline[:, 2:3], 1e-6)
        stationary = baseline[:, 2] < 1e-6
        direction[stationary] = [1., 0., 0.]
        dv = direction * delta[:, 2:3]
        changed[:, 3:6] += dv
        changed[:, 6:9] += np.gradient(dv, TIMES, axis=0)
        old_tangent = np.gradient(old[:, :2], TIMES, axis=0)
        new_tangent = np.gradient(changed[:, :2], TIMES, axis=0)
        # Coordinates stay in the initial camera frame: x can decrease after a
        # turn without the vehicle reversing. Do not reject curved roads by dx.
        heading_delta = np.unwrap(np.arctan2(new_tangent[:, 1], new_tangent[:, 0])) - np.unwrap(np.arctan2(old_tangent[:, 1], old_tangent[:, 0]))
        # Heading is undefined while stopped; never invent a turning direction.
        heading_delta[np.linalg.norm(old_tangent, axis=1) < 1.] = 0.
        changed[:, 11] += heading_delta
        changed[:, 14] += np.gradient(heading_delta, TIMES)
        result = dict(output)
        result['plan'] = changed[None].astype(native.dtype)
        if 'action' in output:
            action = np.asarray(output['action'])
            if action.shape != (1, 2) or not np.isfinite(action).all():
                return reject('invalid_native_action')
            kwargs = {'action_t': long_action_t, 'vEgoStopping': stopping_speed}
            acceleration_delta = get_accel(changed[:, 3], changed[:, 6], TIMES, **kwargs)[0] - get_accel(old[:, 3], old[:, 6], TIMES, **kwargs)[0]
            curvature_delta = get_curvature(changed[:, 11], changed[:, 14], TIMES, v_ego, lat_action_t) - get_curvature(old[:, 11], old[:, 14], TIMES, v_ego, lat_action_t)
            result['action'] = action.copy()
            result['action'][0, 0] += curvature_delta * max(2.5, v_ego) ** 2
            result['action'][0, 1] += acceleration_delta
        if any(not np.isfinite(result[k]).all() for k in ('plan', 'action') if k in result):
            return reject('nonfinite_decision')
        return result, {**status, 'replay_applied': True, 'reason': 'offline_candidate_applied',
                        'accuracy_approved': False, 'physical_limits_validated': False}
    except (KeyError, ValueError, TypeError, OverflowError, IndexError):
        return reject('malformed_candidate')
