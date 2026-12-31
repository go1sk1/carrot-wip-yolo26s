"""Validate host identities offline. No camera, detector, vehicle or network connection."""

from tools.n16_cutin.wire import PARALLAX

PARALLAX_HOST = '3e748d78dd4b3e1513b8073f7a73da5db4e6939d'
NOO_V8_HOST = 'bea27e1588b9440f409599cb9854a1a4a52d4f63'
BUNDLES = {
  PARALLAX_HOST: ('1f287971e18ba44ef624c29a1aa441f8de2fb8b710ec92b6c9c64a57df85f90c', 80831536),
  NOO_V8_HOST: ('a5a623256397828c2db2a2ef5240cff36962ddca2461805272b2694f7fa19205', 148686159),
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
