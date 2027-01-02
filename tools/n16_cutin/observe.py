"""Validate host identities offline. No camera, detector, vehicle or network connection."""

from tools.n16_cutin.wire import PARALLAX

PARALLAX_HOST = '6477d2bc7898eeacb7ff37b130b6acbf6355c6ec'
NOO_V8_HOST = '057c470a7db2f1871d36eaa0842343bd9c97250d'
BUNDLES = {
  PARALLAX_HOST: ('8fd092ffce52a0cd07d257e4cbf7088ab84d8d499ff7fe39fa8700fe388c57e3', 81271363),
  NOO_V8_HOST: ('f0471c0926d3aa061a1d24d73d17b6ddec637ae1ddca95c1b4a00ce046eab035', 149143266),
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
