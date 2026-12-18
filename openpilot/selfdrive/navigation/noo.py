"""Grant native navigation only on the Jetson inference connection that owns this frame."""


def output_backend(model):
  if hasattr(model, 'small') and hasattr(model, 'active'):
    if model.active is not True:
      return output_backend(model.small)
    client = getattr(model, 'client', None)
    if client is None:
      return 'unknown'
    inputs = getattr(getattr(client, 'spec', None), 'input_shapes', None)
    jetson = getattr(client, 'jetson', False) is True
  else:
    inputs = getattr(model, 'input_shapes', None)
    jetson = False
  if not isinstance(inputs, dict) or not inputs:
    return 'unknown'
  if 'nav_map' not in inputs and 'navigation' not in inputs:
    return 'baseOnly'
  if (jetson and tuple(inputs.get('nav_map') or ()) == (1, 1, 256, 256)
      and tuple(inputs.get('navigation') or ()) == (1, 47)):
    return 'jetsonNative'
  return 'nativeBlocked'


def fill_noo_metadata(meta, model, inputs):
  # Check the owner after inference. A failed Jetlink call can leave its map
  # in inputs even though the internal model supplied this frame.
  backend = output_backend(model)
  meta.nooBackend = backend
  meta.nooMapPresent = backend == 'jetsonNative' and 'nav_map' in inputs and bool(inputs['nav_map'].any())


def nav_inputs(tracker, model, sm, speed):
  if output_backend(model) == 'jetsonNative':
    return tracker.update(model, sm, speed)
  # Clear the deferred map lease as well as the command tracker and cached image.
  if hasattr(model, 'set_nav_metadata'):
    model.set_nav_metadata(None)
  return tracker.update(None, sm, speed)
