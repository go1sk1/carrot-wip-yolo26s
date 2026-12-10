# CD210 + YOLO26s/YOLOP closed-track research

The native CD210 trajectory and action remain primary and unchanged. The optional `modelV2.sidevisionTrack` request is consumed
after lateral lane/laneless selection and before normal curvature limits, and after longitudinal mode selection, coasting and
other assistants when producing the final acceleration target. Normal engagement, driver monitoring, vehicle and Panda limits remain.
There is no vehicle or comma-device allowlist. AR0231/OX03C10/OS04C10 intrinsics are selected by the actual camera sensor;
unknown intrinsics or a mismatched sensor aspect ratio cancel assistance. Same-aspect-ratio cropping cannot be detected automatically;
the bridge must retain the installed full-field road stream. Longitudinal requests require existing openpilot longitudinal control.

Confirmed inward-moving vehicle detections can request gentle pre-deceleration up to −0.5 m/s² with 0.5 m/s³ added braking slew.
Stronger native braking wins. YOLOP can refine an already existing native turn after three distinct, consistent observations of both
lane boundaries and the drivable interior. Curvature correction is bounded by 25% of native curvature, 0.002/m and 0.15 m/s²
added lateral acceleration; its slew is bounded by 0.3 m/s³. A turn-speed ceiling can also request deceleration.
The assistant does not choose routes, initiate turns/lane changes, request positive acceleration or launch the vehicle.
Releasing its cap returns acceleration to the native planner.

There is no separate minimum/maximum speed gate or default session timer. Stationary input is supported. Driver pedal/steering input,
disengagement, invalid calibration/messages, observations older than 200 ms and USB loss remove the correction. Start a session while
stopped and disengaged; it lasts until manual stop, with no automatic restart after USB loss or observer restart. It is bound to this boot
and the exact engine/profile identities. Session lifetime is independent of recording duration. Native vehicle conditions and speed-scaled correction bounds still apply.
The ground-plane estimate is a weak monocular cue, not depth ground truth. These software bounds are not validated physical
vehicle limits or closed-loop driving evidence. Grade, occlusion and perception errors still require separate track evaluation.

## Installation and activation

Viewer 2026.12.10.3 provides pairing and manual start/stop in Settings > Track assistance. Update comma through its existing
Carrot Web Git Pull first, then install the signed app update in the existing Jetson viewer. Pairing keys stay between devices and are
not exposed to the browser. Pairing also works offroad with a PC connection; starting assistance requires fresh, stopped and disengaged
vehicle signals with ignition on. Updating/restarting the observer disarms the old session.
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
