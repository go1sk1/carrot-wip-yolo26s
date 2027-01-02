"""Offline contract for the two Jetlink profiles that share one camera graph."""

PARALLAX = '74830595ed4276e9b897b3a38bb214f93fa58e684e1d1ccd3ee47241813e8be9'
WEIGHTS = '86ff7f71d06cee7d142fdddc4c69335215b07d70a0f83943297dc0ea3946aa0c'


def check_policy(wire, weights):
  if (wire.MODEL_SHA != PARALLAX or wire.WEIGHTS_SHA != WEIGHTS or weights != WEIGHTS or
      wire.STANDARD_CAPABILITY != 'carrot_parallax_v448_ready1' or
      wire.NOO_CAPABILITY != 'carrot_springbock_noo_v8_px448_ready1'):
    raise ValueError('Incompatible Parallax V4.4.8 policy or Jetlink handshake')
