# Jetson NOO observer

This research tool estimates the path, speed and turn probabilities published by a navigation-enabled driving model. It is a separate observer and never writes model predictions, desires, vehicle control, lights or CAN messages. It provides no driving assistance. Keep the normal [openpilot safety procedures](https://docs.comma.ai/concepts/safety/) in place.

## Runtime boundary

The normal model process classifies the backend of each published frame in `modelV2.meta.nooBackend`. Native map and command inputs require an active Jetlink inference socket whose peer reports a Jetson and TensorRT. This capability check uses the inference handshake. It does not authenticate hardware. On fallback the frame reports the actual local capability. The current boot selection and any cached display label are insufficient. The ordinary navigation display remains independent.

Only `baseOnly` frames can reach the separate observer. No list of model names or model-specific tensors is used. A future model with an unknown input contract or missing metadata stays inactive. A model advertising only one native navigation input stays blocked. A valid native Jetson navigation model keeps its original path. A native navigation model running on another backend receives no navigation input.

The observer requires a Jetson device tree, a matching weight digest and a current request over authenticated SSH. A PC can train and analyze weights offline. There is no alternate live inference path on comma or a PC. Use only on a test bench. Nothing installs at boot.

## Record replay

Run at the repository root on Jetson with Python 3.10 or later and NumPy. In the tested image Python is `/opt/carrot-jetlink/venv/bin/python`. The replay reader accepts one JSON array of 35 precomputed features per line and emits 15 values for each. Training labels and private sensor logs are intentionally excluded from this package.

```sh
OPENBLAS_NUM_THREADS=1 python3 -B -m tools.jetlink.noo_student.observe --replay < features.jsonl
```

The first four outputs are forward positions in metres. The next four are positive-right lateral positions in metres, followed by four forward speeds in metres per second. The horizons are 0.977, 1.914, 3.164 and 4.307 seconds. The final three numbers estimate the teacher's probability mass for other, left turn and right turn. Other includes lane changes. These values are uncalibrated.

## Optional telemetry observation

Both checkouts need the same code and the comma build needs the updated schema. The Jetson needs an existing SSH alias for the comma with a verified host key and batch authentication. From Jetson, replace the example alias with that configured alias.

```sh
OPENBLAS_NUM_THREADS=1 python3 -B -m tools.jetlink.noo_student.observe --comma comma-bench
```

The comma helper subscribes to telemetry and returns one snapshot per request. The encrypted link carries route positions and current vehicle measurements. Keep it private. The observer requests up to ten snapshots per second and prints its result only to the Jetson terminal. An expired response, unsupported backend, stale position, ambiguous geometry, unavailable guidance or insufficient history suppresses prediction. Disconnection ends the session. A new session is required after a source reboot. There is no implicit SSH provisioning or fallback to an unauthenticated connection.

Only a coherent direct Carrot navigation session is supported. Position, route, guidance, heading, calibration, speed, acceleration, steering angle and rate, indicators, and current and recent yaw rate must be available. Current guidance codes are limited to 12, 13, 43, 124, 131 and 132. The last two have no training examples. The design does not consume raw camera images. Signal and steering inputs reflect the behavior of the original driver or vehicle controller. Generalization to other vehicles and to decisions made before any steering input is unproven.

## Training and limitations

The 4,879-parameter network estimates residuals from a constant-speed and constant-yaw-rate reference plus turn scores. The NumPy weight file has no Python object arrays. The SHA-256 digest is `75f41ee83376403eecdd1564f410f5a01f96ec144eb8f4be52cec2a67b8ba3d3`.

The pretraining archive has `x` with seven measured motion features, `y` with twelve integrated odometry targets and `segments` giving the original split groups. The teacher archive has `x` with 35 features, `y` with twelve trajectory and velocity values, `desire` with eight teacher probabilities, and arrays `split`, `segment`, `cue` and `metres`. Split IDs 0, 1 and 2 identify train, development and evaluation. Reproduce training in separate output directories with CPU PyTorch 2.9.1 and NumPy 2.2.6. A new weight file needs independent evaluation and digest pinning before it is used.

```sh
mkdir -p experiment/metrics experiment/weights
python3 -m tools.jetlink.noo_student.train labels.npz motion.npz experiment/metrics experiment/weights
```

The training targets are recorded teacher predictions matched to model hashes, Jetson timings and active route windows. Map utilization is logged at window granularity. There is no per-frame proof of the exact raster received by the teacher. Only two original drives provided navigation targets. The separate evaluation drive was reused after an initial model failed, so these results are exploratory.

At 3.164 seconds the mean absolute lateral difference to the teacher was 0.496 m versus 0.533 m for a separately trained model without route input. Within 60 m of guidance the respective errors were 0.611 m and 0.588 m. The observer matched only 83 of 244 left-turn and 31 of 65 right-turn teacher frames. In 36 cases it classified a teacher left turn as a right turn. Adjacent frames are correlated. These counts do not measure independent turn events. This package is unsuitable for controlling a vehicle.
