# CD210 + YOLO26s/YOLOP closed-track research

The native CD210 trajectory and action remain primary and unchanged. The optional `modelV2.sidevisionTrack` request is consumed
after lateral lane/laneless selection and before normal curvature limits, and after longitudinal mode selection, coasting and
other assistants when producing the final acceleration target. Normal engagement, driver monitoring, vehicle and Panda limits remain.
There is no vehicle or comma-device allowlist. AR0231/OX03C10/OS04C10 intrinsics are selected by the actual camera sensor;
unknown intrinsics or a mismatched sensor aspect ratio cancel assistance. Same-aspect-ratio cropping cannot be detected automatically;
the bridge must retain the installed full-field road stream. Longitudinal requests require existing openpilot longitudinal control.

Confirmed inward-moving vehicle detections can request gentle pre-deceleration up to −0.5 m/s² with 0.5 m/s³ added braking slew.
Stronger native braking wins. YOLOP can refine an existing native bend in ordinary driving, ATC and NOO.
The controller limits the correction to the smallest of 25% of native curvature, 0.002/m and 0.15 m/s² equivalent lateral
acceleration. Its existing slew limit remains 0.3 m/s³. Confirmed turns can also request a curvature-based slowdown.
The assistant does not choose routes, initiate turns/lane changes, request positive acceleration or launch the vehicle.
Releasing its cap returns acceleration to the native planner.

With cruise off, an armed session can refine a bend while the vehicle is moving in Drive and
`AlwaysLateral`, `carState.latEnabled` and `carControl.latActive` are all on. Cruise MAIN may be off
with `wrongCarMode` as the only inhibit. After cruise cancellation, the model must confirm the path again
while native steering remains active. This mode cannot request curve or cut-in deceleration. Steering input,
braking, standstill, lateral disengagement, vehicle faults and driver monitoring alerts block the correction.
As in normal operation, accelerator input blocks speed assistance only. Inspect `modelV2.sidevisionTrack.standaloneLateral`
for the mode and `controlsState.sidevisionApplication.applied` and `deltaValue` for a change to the steering target.

There is no default session timer. Stationary observations are supported. Loss of the corresponding control authority,
invalid calibration or messages, observations reaching 200 ms and USB loss remove the correction. Start a session while
stopped and disengaged; it lasts until manual stop. With the optional viewer 2026.12.11.2 automatic policy, USB loss/restart first disarms; a new session requires freshly verified stationary, disengaged vehicle signals. It is bound to this boot
and the exact engine/profile identities. Session lifetime is independent of recording duration. Native vehicle conditions and speed-scaled correction bounds still apply.
The ground-plane estimate is a weak monocular cue, not depth ground truth. These software bounds are not validated physical
vehicle limits or closed-loop driving evidence. Grade, occlusion and perception errors still require separate track evaluation.

## Steering through intersections

Ordinary driving includes shallow bends with two visible lines. ATC requires a current turn within 20 m and a matching
turn desire. NOO checks the actual map, route identity and current maneuver supplied to a navigation-capable model.
Conflicting turn directions and lane changes suppress the correction. CD210 alone does not gain navigation inputs.

| Visual evidence | Check | Consecutive observations |
|---|---|---|
| Two lane lines | Check width, center and drivable interior at three distances along the native path. | 3 |
| Left or right line alone | Measure the perpendicular gap to the same stripe through the bend. Correct a consistent narrowing or widening. | 4 |
| Road edges alone | Require a consistent ATC or NOO turn with visible transitions at five distances. Track gap changes to a single edge or check the width and center between two edges. | 5 |

At a wide intersection, either stripe can guide a left or right turn without an assumed lane width or a synthetic opposite
line. A constant gap alone cannot establish the lane center and produces no extra steering.

The single-line check normally samples five points. During an ATC or NOO turn it can tolerate up to two gaps in dashed
paint on visibly continuous, wide pavement. If one endpoint falls in a gap, it checks one additional point beyond that end.
The same stripe must be visible at both ends of the measured span and at least once in between. Open pavement alone
cannot supply a correction. Nearby traffic, pedestrians or uncertain projection suppress single-line and road-edge assistance.

Without paint, the observed continuous road span must be 2.7–4.5 m wide and each detected edge must have visible non-road
surface beyond it. A single edge requires continuous pavement through the opposite end of the sampling window. The camera
border never counts as an edge. An open intersection without usable boundaries supplies neither correction nor curve braking.

**During ATC and NOO turns, steering corrections and curve deceleration can operate together above 35 km/h.**
The current turn instruction, native path and visual evidence must agree. Crossing 35 km/h preserves confirmation for
two lines, a single stripe and road edges. The lateral acceleration bound reduces the permitted curvature correction as
speed increases. Standstill or expired guidance revokes turn assistance. Unguided single-line steering retains its
35 km/h ceiling.

**Curve speed is evaluated independently.** After the turn guidance, native path and visual evidence agree,
an already centered turn can also request deceleration. Native curvature magnitude must be at least 0.003/m. The speed target
is the square root of 1 m/s² divided by absolute curvature, including the steering correction only when requested.
Only speeds above this target can request a slowdown, bounded at 0.5 m/s² with a 0.5 m/s³ slew limit. Stronger native
braking wins. Expired guidance revokes turn-related corrections and deceleration. Cut-in handling is independent.

The active navigation source's ATC mode determines whether it requests a turn speed. Mode 1 provides steering only,
mode 2 combines steering and speed control, and mode 3 controls speed only. Mode 3 sends no ATC steering intent.
Ordinary lane keeping and NOO retain their own activation conditions. Stock navigation can have separate ATC settings.
A NOO turn instruction alone does not guarantee deceleration. Ordinary ACC uses the native speed plan. Blended mode can
also use model-requested braking. The curve request is applied after mode selection when longitudinal control is active.

Repeated reads of one observation never add evidence. Steering expires 200 ms after capture. Across a polling gap, a fresh
observation can be compared with measured geometry from the same maneuver only if both capture and receipt intervals remain
under 200 ms. Guidance also has an independent deadline. High input latency can make assistance intermittent or unavailable.

Inspect `modelV2.sidevisionTrack.lateralReason` for the steering decision. For example, `atc_turn_left_line_assist` identifies
the visible left stripe during ATC. The value `turn_steering_speed` indicates that speed suppressed extra steering.
`modelV2.sidevisionTrack.curveSpeedActive` reports a curve speed request. Check `applied` and `deltaValue` in
`controlsState.sidevisionApplication` and `longitudinalPlan.sidevisionApplication` to verify that the final targets changed.
Update the comma cereal bindings together with its Python code. The Jetson observation format is unchanged.

## Installation and activation

Viewer 2026.12.10.3 provides pairing and manual start/stop in Settings > Track assistance. Update comma through its existing
Carrot Web Git Pull first, then install the signed app update in the existing Jetson viewer. Pairing keys stay between devices and are
not exposed to the browser. Pairing also works offroad with a PC connection; starting assistance requires fresh, stopped and disengaged
vehicle signals with ignition on. Updating/restarting the observer disarms the old session. Optional automatic pairing/arming rechecks current native admission; it never engages vehicle controls. Manual stop pauses automatic rearming for that vehicle route/boot epoch, including app restarts.
With this viewer version the manual file-copy procedure below is optional; the same model/scheduling prerequisites and limits apply.

Apply the full research checkout to comma while stopped/disengaged, rebuild cereal bindings using the existing project build process,
and restart. Updating the schema while retaining old binaries is insufficient. Keep the installed CD210 native host, signed Sidevision
app updater, verified YOLO engines and CD210-priority cooperative schedule on Jetson. No new model inference worker is created.

1. Copy `tools/sidevision_track/jetson.py` to persistent Jetson storage. With
   `ROOT=/run/carrot-data/sidevision-learning`, run
   `"$ROOT/venv/bin/python" /path/to/jetson.py identity --root "$ROOT" > /tmp/track-identities.json`.
2. Privately copy that identity file to comma `/data/sidevision-track/identities.json`. With ignition on, speed zero and assistance
   disengaged, run from `/data/openpilot`:
   `python tools/sidevision_track/session.py configure --identities /data/sidevision-track/identities.json`.
   Privately copy the generated `/data/sidevision-track/track-bridge.json` to Jetson `$ROOT/track-bridge.json`.
   Never publish this pairing-key file. The command does not print the key.
3. Put both devices offroad. On Jetson run
   `sudo "$ROOT/venv/bin/python" /path/to/jetson.py install --root "$ROOT" --config "$ROOT/track-bridge.json"`.
   This installs a runtime-only override for the existing observer service, retaining signed app files, the resident worker,
   scheduling, viewer and recording. A Jetson reboot restores the ordinary observer. Installation/removal refuses onroad operation.
4. At the closed track, with ignition on, stopped and assistance disengaged, run on comma:
   `python tools/sidevision_track/session.py arm` and inspect `... session.py status`.
   Then engage normally. The session command cannot engage controls. Changed perception engines/profile require re-pairing and re-arming.

`GET /api/sidevision/track/status` reports the arm and input age, not actual actuation. Inspect `modelV2.sidevisionTrack` requests together
with native action, `controlsState.desiredCurvature`, `longitudinalPlan.aTarget` and `carControl.actuators` in rlogs.
`python tools/sidevision_track/session.py disarm` removes the session immediately. `disable` also prevents new arms until reconfiguration.
Restore the original Jetson observer offroad with
`sudo "$ROOT/venv/bin/python" /path/to/jetson.py remove --root "$ROOT"`, or reboot Jetson.

Tests: `python -m pytest -c /dev/null --noconftest --rootdir=. -q tools/sidevision_track`.
They cover real cereal serialization and the software ingress/control path; they do not send CAN or establish physical driving readiness.

## Complete produced-frame research capture

Viewer 2026.12.10.4 can retain every produced inference frame: JPEG, raw/filtered objects, track IDs and confidence,
road/lane masks, perception features, timing and dropped-frame counters. Exact-frame native paths/actions, calibration,
driver inputs and timestamped published control snapshots accompany the observations. Cut-in observations, curves,
native-path/YOLOP-road differences and acceleration/deceleration request differences are review cues rather than truth labels.
Original closed rlog segments are copied once per route/segment and preserve the full-rate native timeline. A latest control
snapshot carries its own timestamp and validity; it is not declared simultaneous with the camera frame. Session commands and
observation delivery outcomes are written to `sessions/<run>/track-events.jsonl` without pairing keys.

Continuous ZIPs use `candidates`, with original log ZIPs in `candidates/rlogs`. With the explicit storage policy, complete USB copies are hash/content/coverage verified and flushed before local retirement; rlogs shared by remaining local candidates are deferred. Storage failures/backlog are reported with missing-frame counts. Frames not inferred because
of GPU priority or video loss are counted separately. `/replay` displays recorded objects/masks and the calibrated blue
native path with seek/play controls; it cannot engage or command a vehicle. Historical observation clips do not establish actual assistance effects.


## Controller-confirmed target contributions and retention (2026.12.11.2)

`controlsState.sidevisionApplication` compares the native and assisted curvature through the same existing limiter and previous target.
`longitudinalPlan.sidevisionApplication` records the acceleration target immediately before/after the assistant. Both preserve source and
consumer frame IDs/clocks, session identity, applied status/reason, observed/applied duration and peak absolute contribution. The display
shows curvature delta, its speed-squared lateral-acceleration equivalent, and acceleration-target delta. These are control targets, not
counterfactual physical forces or a claim that measured steering/acceleration was caused solely by YOLO. Native calculations and limits remain.

The status API reads original consumer publications. Missing/stale values are unknown, never fabricated zero effects. Viewer-observed samples
are journaled/exported as CSV; the original rlog retains full-rate messages. Large journals rotate into closed chunks for verified USB copy
and FIFO retention. Historical observation recordings without these fields remain explicitly unverified.

The storage policy optionally retires locally after complete verified USB copies and reclaims oldest completed recordings when the reserve
plus pending-write headroom is reached. The top of Settings/Update shows the reason, released bytes and remaining space. Models, settings,
active writes and unrelated files are excluded. Explicit playback deletion checks origin and exact archive digest, then removes the selected
local candidate and unshared supplements after confirmation. It never removes the USB copy or comma's original files.
