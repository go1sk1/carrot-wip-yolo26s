"""The hash of the graph which produced the frame, including same-frame local fallback."""
from openpilot.selfdrive.modeld.cheddar_runtime import MODELS

CD210 = 'f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5'
INTERNAL_BY_HASH = {CD210: 'cd210', **{spec[0]: key for key, spec in MODELS.items()}}


def internal_output_sha(model):
  active = getattr(model, 'active', None)
  if active is False:
    model = getattr(model, 'small', None)
  elif active is not None:
    return ''
  sha = getattr(model, 'model_sha256', None)
  return sha if isinstance(sha, str) and sha in INTERNAL_BY_HASH else ''
