"""Verify the signed Springbok release offline without starting a device service."""

SPRINGBOK_HOST = '0df578d865e09b5aebdfc5ae1b5abeb126c8083e'
SPRINGBOK_SHA = '833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432'
SPRINGBOK_BUNDLE_SIZE = 68835880
SPRINGBOK_BUNDLE_SHA = '09e0eb6a808d6a0a68c9eab06359028433560a254fcae7d1858c31c4da4c32ac'


def check_release(release):
  from tools.jetlink import update_host

  update_host.validate_manifest(release)
  update_host.verify_signature(release)
  if (release['source_commit'] != SPRINGBOK_HOST or release.get('storage_format') != 1 or
      release['model']['sha256'] != SPRINGBOK_SHA or release['model']['size'] != 766137036 or
      release['bundle']['size'] != SPRINGBOK_BUNDLE_SIZE or release['bundle']['sha256'] != SPRINGBOK_BUNDLE_SHA):
    raise ValueError('Wrong signed Springbok host or model')
