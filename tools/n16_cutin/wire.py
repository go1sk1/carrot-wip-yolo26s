"""Offline contract for the two Jetlink profiles that share one camera graph."""

PARALLAX = '74830595ed4276e9b897b3a38bb214f93fa58e684e1d1ccd3ee47241813e8be9'
WEIGHTS = 'abd67d55d1fc6c13bcdf71e20ba3ebe463a65edcfcb9d232c4d21ff6d53753b1'


def check_policy(wire, weights):
  if (wire.MODEL_SHA != PARALLAX or wire.WEIGHTS_SHA != WEIGHTS or weights != WEIGHTS or
      wire.STANDARD_CAPABILITY != 'carrot_parallax_v444_bsd' or
      wire.NOO_CAPABILITY != 'carrot_springbock_noo_v8_px444_bsd'):
    raise ValueError('Incompatible Parallax V4.4.4 policy or Jetlink handshake')
