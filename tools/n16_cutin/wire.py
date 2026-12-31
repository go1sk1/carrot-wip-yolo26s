"""Offline contract for the two Jetlink profiles that share one camera graph."""

PARALLAX = '74830595ed4276e9b897b3a38bb214f93fa58e684e1d1ccd3ee47241813e8be9'
WEIGHTS = 'b339df9b9a148a5cd162af8d749e124679d18f6e7848a74629746888d76ce60a'


def check_policy(wire, weights):
  if (wire.MODEL_SHA != PARALLAX or wire.WEIGHTS_SHA != WEIGHTS or weights != WEIGHTS or
      wire.STANDARD_CAPABILITY != 'carrot_parallax_v446_ready1' or
      wire.NOO_CAPABILITY != 'carrot_springbock_noo_v8_px446_ready1'):
    raise ValueError('Incompatible Parallax V4.4.6 policy or Jetlink handshake')
