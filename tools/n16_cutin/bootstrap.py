"""Verify the signed N16 release offline without starting a device service."""

N16_HOSTS = ('e1cba31e47d2e8cbb0f364f22182e04858ab71e0',)
N16_SHA = '01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a'
N16_BUNDLE_SIZE = 68835184
N16_BUNDLE_SHA = '7ee9519a736b5c420f23ce4bf3c0b59e3c02bda4230fc0e2649e994f49b4d673'


def check_release(release):
  from tools.jetlink import update_host

  update_host.validate_manifest(release)
  update_host.verify_signature(release)
  if (release['source_commit'] not in N16_HOSTS or release.get('storage_format') != 1 or
      release['model']['sha256'] != N16_SHA or release['model']['size'] != 814591107 or
      release['bundle']['size'] != N16_BUNDLE_SIZE or release['bundle']['sha256'] != N16_BUNDLE_SHA):
    raise ValueError('Wrong signed N16 host or model')
