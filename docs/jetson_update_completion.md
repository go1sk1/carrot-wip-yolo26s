# Parked Jetson update completion

The viewer's signed application update requires a verified Comma Git Pull before
rebooting Jetson. `/api/sidevision/update` accepts one fixed action from the private
USB peer only; browser Origin headers and LAN requests are rejected. The request
contains a nonce, update ID and viewer version, never a command, URL or branch.

The Comma job holds the checkout lock shared with boot and web updates. It uses
the existing selected-upstream preparation, reacquires three seconds of current
stationary/disengaged evidence after the fetch, and performs a fast-forward merge.
Dirty tracked files and divergent histories fail without a reset. Success requires
HEAD to equal the pinned fetched target. Subsequent receipt reads recheck the
boot ID, branch, HEAD and tracked-file cleanliness. Interrupted jobs never report
success. Existing fresh maintenance/model-switch admission applies on Comma;
the Jetson independently reacquires stationary permission before its reboot.

Jetson persists the required completion in its application selection record,
independently of the optional automatic-download preference. A five-second minimum
notice precedes its fixed reboot command. Completion requires a different boot ID
and a healthy viewer, plus the selected resident inference version when enabled.
A failed reboot does not cause an unattended reboot loop. An explicit retry still
requires all original gates and a current Comma success receipt.

Deployment: install this Comma branch and restart Comma once before the first
coordinated update. Older servers return 404; Jetson then shows the prerequisite
and retains pending completion. There is no fallback to an unguarded generic tool
endpoint and no Comma reboot request in this workflow.

Validation uses temporary local Git remotes, simulated motion/failure/boot changes,
HTTP request tests and viewer script tests. This is not physical-vehicle validation.
