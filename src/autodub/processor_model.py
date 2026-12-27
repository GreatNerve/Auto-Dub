"""Opens models that run on the processor."""

from __future__ import annotations

import onnxruntime


def open_processor_model(path: str, threads: int) -> onnxruntime.InferenceSession:
    """Open a model whose threads sleep when there is nothing to do.

    By default they keep spinning for a while after each use, which takes most of the processor
    away from whatever is prepared next.
    """
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])
