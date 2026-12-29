"""Validate host identities offline. No camera, detector, vehicle or network connection."""

from tools.n16_cutin.wire import PARALLAX

PARALLAX_HOST = '7d5e5f33993d2369f2fa3f59f80aed2d07d18529'
NOO_V8_HOST = 'fe9b4ad69dc3c6f960d030656abfeeddd2e32ae8'
BUNDLES = {
  PARALLAX_HOST: ('77431a5bd638f3fba5aae4bfa44f32eda2c0647cdba43478f9075c3667c8275a', 80818282),
  NOO_V8_HOST: ('a30fb245c811a810b79b34fbed5e02c3bd01a3e33447fe32fc6374578c1f10eb', 148670311),
}


def check_release(release, *, noo):
  from tools.jetlink.update_host import validate_manifest, verify_signature

  validate_manifest(release)
  verify_signature(release)
  host = NOO_V8_HOST if noo else PARALLAX_HOST
  bundle = release['bundle']
  if (release['source_commit'] != host or release['model']['sha256'] != PARALLAX or
      release['model']['size'] != 766236295 or release.get('storage_format') != 1 or
      (bundle['sha256'], bundle['size']) != BUNDLES[host]):
    raise ValueError('Wrong signed Jetlink host for the selected profile')
