## Neural networks in openpilot
To view the architecture of the ONNX networks, you can use [netron](https://netron.app/)

The optional local Scarab policy is the unmodified comma.ai openpilot 1.0
[ONNX](https://github.com/commaai/openpilot/blob/5df3948e31e94c423a7402d06a19d7c3cf64383d/openpilot/selfdrive/modeld/models/driving_supercombo.onnx)
under the [MIT license](https://github.com/commaai/openpilot/blob/5df3948e31e94c423a7402d06a19d7c3cf64383d/LICENSE).
SHA-256 `586696c9557db8523c1bf47d21e6dcb6bfd7a6076eab39e550dbaa21cf80840c`.
The stock CD210 model stays in `driving_supercombo.onnx`. A saved Scarab selection
is compiled at boot in its own cache with the isolated tinygrad runtime.
It has no navigation input. Only the policy changes. Planner and control settings
stay on the hybrid branch. Validate on the target device before track use.
