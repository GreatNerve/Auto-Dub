# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "demucs==4.1.0",
#     "numpy==2.4.6",
#     "onnx==1.24.0",
#     "onnxruntime==1.23.2",
#     "sympy",
#     "torch==2.14.1",
# ]
# ///
"""Converts HT-Demucs to an ONNX file that runs on any graphics card.

The conversion between sound and frequencies uses complex numbers, which DirectML does not
support. It is left out here and done by the application instead. Only the vocal output is kept.

The packages this needs are listed above, because the application itself does not use them. uv
installs them into a separate place: ``uv run tools/export_voice_remover.py input output``.
The versions are fixed so that everybody gets exactly the same file.
"""

from __future__ import annotations

import sys
from pathlib import Path

import onnx
import onnxruntime
import torch
from demucs.hf import load_safetensors_model
from onnxruntime.transformers.float16 import convert_float_to_float16

CONTEXT_SAMPLES = 176_400  # Four seconds, as in ``autodub.audio.voice_remover``.


class FrequencyFreeDemucs(torch.nn.Module):
    """HT-Demucs that takes and returns frequencies instead of computing them."""

    def __init__(self, model: torch.nn.Module) -> None:
        """Replace the steps that DirectML does not support."""
        super().__init__()
        self.model = model
        self.vocals = model.sources.index("vocals")
        model.use_train_segment = False
        model._spec = lambda _sound: None
        model._magnitude = lambda _nothing: self.frequencies
        model._mask = lambda _nothing, estimated: estimated
        model._ispec = self._keep_frequencies

    def _keep_frequencies(self, estimated: torch.Tensor, _length: int) -> float:
        self.estimated = estimated
        return 0.0

    def forward(self, sound: torch.Tensor, frequencies: torch.Tensor) -> tuple:
        """Return the vocals as a sound part and a frequency part, to be added up."""
        self.frequencies = frequencies
        sound_part = self.model(sound)
        return sound_part[:, self.vocals], self.estimated[:, self.vocals]


def main(source: Path, target: Path) -> None:
    """Convert the model and store it with half-size numbers."""
    model = load_safetensors_model(source).eval()
    sound = torch.randn(1, 2, CONTEXT_SAMPLES) * 0.1
    frequencies = model._magnitude(model._spec(sound))
    torch.backends.mha.set_fastpath_enabled(False)  # The fast path cannot be exported.
    wrapped = FrequencyFreeDemucs(model)
    with torch.no_grad():
        torch.onnx.export(
            wrapped,
            (sound, frequencies),
            str(target),
            input_names=["sound", "frequencies"],
            output_names=["vocal_sound", "vocal_frequencies"],
            opset_version=17,
            dynamo=False,
        )
    # Work out everything that never changes, which makes the model simpler and faster.
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.optimized_model_filepath = str(target)
    onnxruntime.InferenceSession(str(target), options, providers=["CPUExecutionProvider"])
    onnx.save(convert_float_to_float16(onnx.load(str(target)), keep_io_types=True), str(target))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
