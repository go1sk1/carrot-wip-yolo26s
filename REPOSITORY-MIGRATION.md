# Jetson update channel migration

Canonical channel: https://github.com/go1sk1/carrot-wip-yolo26s/tree/jetson-updates
The .21 / sequence 22 signed bridge is identical at three locations: canonical jetson-updates, transitional carrot-wip-yolo26s/sidevision-updates, and legacy carrot-jetson-yolo26s/sidevision-updates. Each signed channel points to its own location for installed-client compatibility. Do not delete either transitional endpoint while old clients remain.

mobile9 polls jetson-updates and accepts only these three pinned origins for old signed cache compatibility. It preserves signing key, rollback checks, stationary/disengaged apply gates, models and device-specific settings. No research recording or experimental vehicle control is enabled by this migration. Known mobile8 and older managers use the existing verified setup upgrade path.

Future releases must be published on carrot-wip-yolo26s/jetson-updates. Retain the exact prior manager hash in the upgrade allowlist. Existing users do not need to reinstall their SSD; automatic-update-disabled users apply this bridge and any pending settings upgrade manually.

The active comma branch is `carrot-wip-hybrid`. The driving model runs on comma and the Jetson runs YOLO26s and YOLOP. The default `sync-maintenance` branch manages the carrot/carrot-wip mirrors and validated hybrid merges. The retired sidevision-review, jetson-sidevision-review and jetson-baseline-20261130 histories are retained as archive/*-20261205 tags.

Local migration tests and old-client signature compatibility passed. This release was not installed or vehicle-tested in this task.
