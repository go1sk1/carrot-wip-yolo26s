"""Optional fixed-graph acceleration for the resident camera worker only.

No model conversion. The worker owns the original bindings and stream until
both parts of a frame have completed, or the whole observation is discarded.
"""
import time
from contextlib import ExitStack

# Independently recheck both grants. A cold tail after a primary frame
# needs extra time compared with the same kernels in the original release.
PREFIX_SECONDS = .0058
TAIL_SECONDS = .0021
RESUME_SECONDS = .0027
CUT = 125
DETECTORS = ((1, 3, 640, 640), (1, 3, 416, 640), (1, 3, 448, 640))


def _chain(rt, check, graph):
    # Never assume the enumeration order is execution order. Reject forks,
    # joins, event nodes, dynamic allocation and unknown engine layouts.
    count = check(rt.cudaGraphGetNodes(graph))[-1]
    edges = check(rt.cudaGraphGetEdges(graph))[-1]
    if count != 183 or edges != count - 1:
        return None
    nodes, n = check(rt.cudaGraphGetNodes(graph, count))
    a, b, m = check(rt.cudaGraphGetEdges(graph, edges))
    if n != count or m != edges:
        return None
    by_id = {int(x): x for x in nodes}
    following = dict(zip(map(int, a), map(int, b)))
    roots = set(by_id) - set(following.values())
    if len(roots) != 1 or len(following) != edges:
        return None
    order = []
    k = roots.pop()
    while k in by_id:
        order.append(by_id.pop(k))
        k = following.get(k)
    if by_id or k is not None or len(order) != count:
        return None
    for node in order:
        if check(rt.cudaGraphNodeGetType(node)) != rt.cudaGraphNodeType.cudaGraphNodeTypeKernel:
            return None
    return order


def _capture(cuda, stream, enqueue):
    cuda.stream_begin_capture(stream)
    try:
        enqueue()
    except Exception:
        cuda.graph_destroy(cuda.stream_end_capture(stream))
        raise
    return cuda.stream_end_capture(stream)


def _probe(engine, cuda, parts, *, split, detector=False):
    """Boot only. Different inputs, both orders, inspect all unfiltered output bytes."""
    import numpy as np
    image = engine.host_input('images')
    rng = np.random.default_rng(170)
    original, timings = [], [[] for _ in parts]
    def execute(graph):
        t = time.perf_counter_ns()
        cuda.graph_launch(graph, engine.stream)
        cuda.stream_sync(engine.stream)
        return (time.perf_counter_ns() - t) * 1.e-9
    def read():
        return tuple(x.host.tobytes() for x in engine.outputs.values())
    # Compare with the best previously admitted upload, including the
    # square detector's center-only graph. Establish its device borders first.
    center = engine._letterbox_graph if detector else None
    if center is not None:
        image.fill(np.float32(114) / np.float32(255))
        execute(engine.graph_exec)
    for i in range(8):
        if center is not None:
            for channel in image[0]:
                rng.random(out=channel[112:528], dtype=np.float32)
        else:
            rng.random(out=image, dtype=np.float32)
        if not split and not detector:
            image *= 4
            image -= 2
        for candidate in (i % 2 == 1, i % 2 == 0):
            for binding in engine.outputs.values():
                binding.host.fill(np.nan)
            if candidate:
                for j, part in enumerate(parts):
                    timings[j].append(execute(part))
                result = read()
            else:
                original.append(execute(engine.graph_exec if center is None else center))
                reference = read()
        if reference != result:
            return False
    if split:
        return (max(timings[0][1:]) < PREFIX_SECONDS - .00035
                and max(timings[1][1:]) < TAIL_SECONDS - .00015)
    limit = .0075 if detector else .0095
    return (max(timings[0][1:]) < limit
            and sorted(timings[0][1:])[3]+.00008 < sorted(original[1:])[3])


def _mapped_graph(engine, cuda):
    """Use the same pinned input and output arrays, with a separate TRT context."""
    ctx = engine.engine.create_execution_context()
    for name, b in engine.bindings.items():
        ptr = cuda.check(cuda._rt.cudaHostGetDevicePointer(b.host_ptr, 0))
        if not ptr or not ctx.set_tensor_address(name, int(ptr)):
            raise RuntimeError('Cannot map camera buffer')
    def submit():
        if not ctx.execute_async_v3(engine.stream):
            raise RuntimeError('Camera enqueue failed')
    submit()
    cuda.stream_sync(engine.stream)
    return ctx, _capture(cuda, engine.stream, submit)


def prepare_slices(engine, cuda):
    """Build disjoint executable instances of the exact same captured TensorRT work."""
    if (engine.graph_exec is None or engine.slices
            or set(engine.input_shapes) != {'images'}
            or engine.input_shapes['images'] not in DETECTORS
            or len(engine.outputs) != 1):
        return False
    with ExitStack() as handles:
        try:
            ctx, g = _mapped_graph(engine, cuda)
            try:
                order = _chain(cuda._rt, cuda.check, g)
                if not order:
                    return False
                first = cuda.graph_instantiate(g)
                handles.callback(cuda.graph_exec_destroy, first)
                last = cuda.graph_instantiate(g)
                handles.callback(cuda.graph_exec_destroy, last)
                for i, node in enumerate(order):
                    cuda.check(cuda._rt.cudaGraphNodeSetEnabled(last if i < CUT else first, node, 0))
            finally:
                cuda.graph_destroy(g)
            if not _probe(engine, cuda, (first, last), split=True):
                return False
            engine.slice_context = ctx
            engine.slices = (first, last)
            handles.pop_all()
            return True
        except Exception:
            return False
        finally:
            engine._edges_valid = False
            engine.host_input('images').fill(0)
            engine.run()


def prepare_road(engine, cuda):
    """On integrated GPUs test direct use of the existing pinned host buffers.
    The alternate execution context never mutates the warm fallback graph.
    """
    if (engine.graph_exec is None or engine.direct_road
            or engine.input_shapes != {'images': (1, 3, 416, 640)}
            or set(engine.outputs) != {'road', 'lane'}):
        return False
    return _prepare_direct(engine, cuda, detector=False)


def prepare_detector(engine, cuda):
    """A full mapped graph complements, but never depends on, the split path."""
    if (engine.graph_exec is None or engine.direct_detector
            or set(engine.input_shapes) != {'images'}
            or engine.input_shapes['images'] not in DETECTORS
            or list(engine.output_shapes.values()) != [(1, 300, 6)]):
        return False
    return _prepare_direct(engine, cuda, detector=True)


def _prepare_direct(engine, cuda, *, detector):
    candidate = None
    try:
        ctx, g = _mapped_graph(engine, cuda)
        try:
            candidate = cuda.graph_instantiate(g)
        finally:
            cuda.graph_destroy(g)
        if not _probe(engine, cuda, (candidate,), split=False, detector=detector):
            return False
        if detector and engine._letterbox_graph is not None:
            # A captured center upload belongs to the original context.
            cuda.graph_exec_destroy(engine._letterbox_graph)
            engine._letterbox_graph = engine._padding = None
        cuda.graph_exec_destroy(engine.graph_exec)
        engine.context, engine.graph_exec = ctx, candidate
        if detector:
            engine.direct_detector = True
        else:
            engine.direct_road = True
        candidate = None
        return True
    except Exception:
        return False
    finally:
        if candidate is not None:
            cuda.graph_exec_destroy(candidate)
        if detector:
            engine._edges_valid = False
        engine.host_input('images').fill(0)
        engine.run()
