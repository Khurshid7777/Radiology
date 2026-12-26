"""Shared by tools/af_check and tools/wpw_check: an ONNX file with 16-bit weights."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def half_weights(path: Path) -> None:
    """Store the weights in 16 bits (cast back on loading): half the file, the same answer to 0.01 of a logit."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    g = onnx.load(str(path))
    casts = []
    for t in list(g.graph.initializer):
        v = numpy_helper.to_array(t)
        if v.dtype != np.float32 or v.size < 64:
            continue
        g.graph.initializer.remove(t)
        g.graph.initializer.append(numpy_helper.from_array(v.astype(np.float16), t.name + "_h"))
        casts.append(helper.make_node("Cast", [t.name + "_h"], [t.name], to=TensorProto.FLOAT))
    for c in reversed(casts):
        g.graph.node.insert(0, c)
    onnx.checker.check_model(g)
    onnx.save(g, str(path))
