"""
Python bindings for the RTen machine learning runtime.

Load a model and run it on numpy arrays:

    import numpy as np
    import rten

    model = rten.Model("model.onnx")
    outputs = model.run(None, {"input": np.zeros((1, 3, 224, 224), np.float32)})
"""

from ._rten import Model, NodeArg, RtenError, __version__

__all__ = ["Model", "NodeArg", "RtenError", "__version__"]
