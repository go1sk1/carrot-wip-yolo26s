# Jetson update repository migration (2026-12-05)

Canonical repository: https://github.com/go1sk1/carrot-wip-yolo26s
Canonical update branch: sidevision-updates.
Comma branches sidevision-review and cd210-native-research are unchanged.
Jetson development history is preserved as jetson-sidevision-review; its baseline is jetson-baseline-20261130.

2026.12.04.20 (sequence 21) is the bridge release. Both repositories serve the identical signed archive. The old channel deliberately points to the OLD archive URL so installed old clients can validate and download it. Do not redirect or delete that channel, its releases, or its repository while old clients remain.

The new manager mobile8 polls the new repository and accepts only the two pinned origins for signed cached releases. Signing key, rollback checks, stationary/disengaged gates, installation root, selected model and per-device recording preferences are unchanged. Devices with automatic updates disabled still require a manual update. Completed installations upgrade their known manager through the existing setup path; incomplete installations still require their setup procedure. This release does not enable research recording or experimental vehicle control.

Publisher rule: future signed releases go to carrot-wip-yolo26s/sidevision-updates. Preserve the exact previous manager hash in the approved upgrade list. Keep the legacy sequence-21 bridge available for devices returning after a long offline period. Repository migration alone does not prove every device has migrated.

Validation: 10 migration tests passed, including signature/origin rejection, cached old releases, blocked moving application and manager-only replacement preserving settings. No physical device or vehicle was used for this release.
