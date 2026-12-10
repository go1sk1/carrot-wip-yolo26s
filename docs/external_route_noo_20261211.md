# CommaPatch original routes → Mapbox background → N16 NOO

Scope: `go1sk1/carrot-wip-yolo26s`, `cd210-native-research`. CD210 remains the
default, and its weights, local Jetson runtime, YOLO engines and primary-first
scheduling are unchanged. This change adds no new settings or automatic model
switch, engagement or reboot.

## User flow

1. Use the existing CommaPatch54 / 0.9.31 direct sender and its matching patched
   TMAP or NAVER app. Updating CommaPatch alone does not replace an already
   installed map app's patched communication module. Reviewed versions remain
   TMAP codes 4004/4105 and NAVER 6.10/6.12.2/6.13.1.
2. Connect CommaPatch direct sending to the Jetson IP on the same private Wi-Fi.
   The existing Jetson USB bridge forwards TCP 7714 to Carrot Navi v2. A separate
   CarrotCast Host is not required. The direct sender must be running.
3. Register the existing Mapbox Public key in Carrot Web's Network settings and
   provide network access for background road tiles. Starting TMAP/NAVER route
   guidance supplies the original route; no destination search or selection in
   Carrot Web is needed. The external route is drawn over Mapbox Streets tiles;
   it is not submitted to Directions for replacement with a Mapbox route.
4. For model navigation, select **N16 Nav** using the existing Jetson Viewer model
   selection workflow, while stopped and disengaged, and complete its explicit
   reboot. CD210 remains available but does not have `nav_map`/`navigation`
   inputs. Other catalog models do not automatically gain those inputs.
5. During an onroad session, the active N16 worker automatically requests the
   shared map renderer. Opening Carrot Web or a map display is not necessary.
   `/navigation` can be opened to inspect the route and tile/GPS waiting reason.
   The displayed “external route received” state confirms receipt, not vehicle
   engagement or successful driving behavior.

The previously configured Mapbox destination stays separate. A connected phone
with an empty/cancelled route cannot borrow that saved geometry. After the phone
session disconnects, the existing Mapbox navigation policy can resume it.

## Route and input contract

The sender supplies at most 4096 consecutive original vertices, together with
`polyline_offset`, `polyline_total`, `polyline_index`. The receiver validates the
entire window. There is no thinning, shortcut or destination-only conversion.
The existing `navRoute` coordinate schema is Float32, so that publication rounds
coordinate values to Float32 while retaining their count/order; `carrotNavi`
itself retains Float64 coordinates.

`CarrotNavi.Route` now preserves the validated window metadata. CarrotMan publishes
its source and original index on `navRoute`. `RouteTracker` uses the local index
(`index - offset`) to seed its existing bounded progress search when a window is
first loaded. This reduces wrong-leg selection at loops/parallel roads. It does
not replace GPS validation, the existing 50 m pose gate or the trained map style.
Session changes and window/geometry replacements receive a new `carrotRouteId`;
the two-second heartbeat retains the same ID. Index-only progress updates do not
reset the map or turn tracker.

CommaPatch54 uses the same source timestamp for present items from one atomic
phone sample. Independent route/TBT/status WebSockets can arrive out of order.
For windowed routes, NOO waits until route, navigation status and present turn
items agree on that timestamp. An absent turn may remain absent across samples;
a newly arriving clear cannot be paired with an older route. Source timestamps
are used for correlation only, not as a substitute for receiver expiry.

CarrotServ tags `navInstructionCarrot` with the selected route ID only when the
instruction source matches that route and the sample is usable. Explicit guidance
stop, off-route, missing geometry and partial phone sample delivery invalidate
phone-route NOO instructions. Existing speed-camera/ATC control calculations are
not replaced by this model-input gate.

Both mapsd and model input require matching nonzero route/instruction IDs, an
instruction younger than two seconds, and a route heartbeat younger than six
seconds. Every rejected render (missing tiles, unusable GPS, wrong route pose or
render taking 500 ms or longer) publishes VisionIPC route token **0**. A freshly
published black error frame must not authorize a model map or deferred Jetson map
cache. Phone-route NOO requires a valid same-route map younger than 500 ms for
both its map and command inputs; missing inputs are zeroed on each inference.
Existing stock/legacy command-only behavior is preserved.

The added Cap'n Proto fields are append-only. Update the comma branch and allow
its normal schema build/restart. No sender APK or Jetson engine rebuild is needed
for these receiver-side changes; CommaPatch54's wire format already contains the
required metadata. Existing YOLO server/session hash pins remain valid.

## Validation and limits

- Synthetic TMAP and NAVER v2 envelopes pass through the production receiver,
  real Cap'n Proto serialization, CarrotMan route publication, CarrotServ turn
  conversion, route projection, CPU map rasterizer, MapInput and N16 tensor
  filling. The test begins without a Mapbox destination; a late competing
  Mapbox route does not replace the original phone route.
- Tests cover all 4096 vertices/window metadata, asynchronous sample delivery,
  source/session/route changes, guidance cancel/off-route, malformed geometry,
  stale/future input times, invalid rendered-map tokens, parallel return legs,
  automatic N16 rendering demand and the CD210 no-map path.
- Web tests cover external-route display/clear without a destination search and
  expiry of route status. Road tiles used by the integration replay are an
  in-memory fixture; this is not a claim of live Mapbox API availability.
- CPU tests run in a disposable source overlay while the comma is offroad,
  using its installed native libraries. They do not start driving processes,
  switch models, load a GPU engine, write live Params or engage assistance.

Final checks: 167 navigation/receiver/Web API tests and 66 N16 input/USB deferred
map tests passed on the comma's native Python environment; eight Web JavaScript
tests passed on Windows. The N16 suite selects the catalog spec only inside its
test interpreter. Its old pinned-default release assertion was deselected
because this branch deliberately defaults to CD210; no installed selection was
changed. The disposable overlay was removed after testing.

Physical phone extraction during a real trip, current Mapbox authorization,
N16+YOLO timing/thermal behavior and driving quality still require device/vehicle
validation. In the read-only device check for this task the Mapbox Public key was
not configured. No key or credential is stored in this document or test fixture.
