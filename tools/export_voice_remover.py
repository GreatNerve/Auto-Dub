# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "bs-roformer==0.5.1",
#     "numpy==2.4.6",
#     "onnx==1.24.0",
#     "onnxruntime==1.23.2",
#     "sympy",
#     "torch==2.14.1",
# ]
# ///
"""Converts a small Mel-Band RoFormer to an ONNX file that runs on any graphics card.

The conversion between sound and frequencies uses complex numbers, which DirectML does not
support. It is left out here and done by the application instead.

The packages this needs are listed above, because the application itself does not use them. uv
installs them into a separate place: ``uv run tools/export_voice_remover.py input output``.
The versions are fixed so that everybody gets exactly the same file.
"""

from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import onnx
import torch
from bs_roformer.mel_band_roformer import MaskEstimator, MelBandRoformer, RMSNorm
from einops import rearrange
from onnxruntime.transformers.float16 import DEFAULT_OP_BLOCK_LIST, convert_float_to_float16

WINDOWS = 101  # One second, as in ``autodub.audio.voice_remover``, with one window each 10 ms.
# Measuring how strong the sound is adds up squares, too large for half-size numbers.
FULL_SIZE_OPERATIONS = [*DEFAULT_OP_BLOCK_LIST, "ReduceL2", "Clip"]
# Silence is divided by this instead of by zero. The usual 1e-12 is itself zero at half size.
SMALLEST_STRENGTH = 1e-4


def normalise(norm: RMSNorm, x: torch.Tensor) -> torch.Tensor:
    """Do the same as the model's own step, also for silence at half size."""
    even = torch.nn.functional.normalize(x, dim=-1, eps=SMALLEST_STRENGTH)
    return even * norm.scale * norm.gamma


class Filter(torch.nn.Module):
    """Takes frequencies, and returns by how much to multiply each to keep only the voice."""

    def __init__(self, model: MelBandRoformer) -> None:
        """Work out which results of the model belong to each frequency."""
        super().__init__()
        self.model = model
        places = [
            torch.where(model.freq_indices == i)[0] for i in range(model.freq_indices.max() + 1)
        ]
        # Neighbouring bands share frequencies, of which the average is wanted.
        assert max(map(len, places)) <= 2  # noqa: PLR2004, S101
        as_parts = lambda rows: torch.stack([rows * 2, rows * 2 + 1], 1).flatten()  # noqa: E731
        self.register_buffer("bands", as_parts(model.freq_indices))
        self.register_buffer("first", as_parts(torch.stack([p[0] for p in places])))
        self.register_buffer("last", as_parts(torch.stack([p[-1] for p in places])))

    def forward(self, frequencies: torch.Tensor) -> torch.Tensor:
        """Take and return windows of frequencies, each left and right, real and imaginary."""
        x = self.model.band_split(frequencies.index_select(2, self.bands))
        for along_time, along_bands in self.model.layers:
            batch = x.shape[0]
            x = along_time(rearrange(x, "b t f d -> (b f) t d"))
            x = along_bands(rearrange(x, "(b f) t d -> (b t) f d", b=batch))
            x = rearrange(x, "(b t) f d -> b t f d", b=batch)
        estimated = self.model.mask_estimators[0](x)
        return (estimated.index_select(2, self.first) + estimated.index_select(2, self.last)) / 2


def load(source: Path) -> MelBandRoformer:
    """Return the model with its published weights."""
    model = MelBandRoformer(
        dim=384, depth=6, stereo=True, num_stems=1, linear_transformer_depth=0,
        time_transformer_depth=1,
        freq_transformer_depth=1, num_bands=60, stft_hop_length=441, flash_attn=False,
    )  # fmt: skip
    # This model was trained without the first of the three parts of each layer.
    model.layers = torch.nn.ModuleList(torch.nn.ModuleList(layer[-2:]) for layer in model.layers)
    # What makes this model small: its last part is only a quarter as wide as usual.
    parts_per_band = tuple(4 * count for count in model.num_freqs_per_band.tolist())
    model.mask_estimators[0] = MaskEstimator(384, parts_per_band, 2, mlp_expansion_factor=1)
    model.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
    for part in model.modules():
        if hasattr(part, "cache_if_possible"):
            part.cache_if_possible = False
        if isinstance(part, RMSNorm):
            part.forward = partial(normalise, part)
    return model.eval()


def main(source: Path, target: Path) -> None:
    """Convert the model and store it with half-size numbers."""
    model = Filter(load(source))
    frequencies = torch.randn(1, WINDOWS, 4 * 1025)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (frequencies,),
            str(target),
            input_names=["frequencies"],
            output_names=["voice_filter"],
            opset_version=17,
            dynamo=False,
        )
    small = convert_float_to_float16(
        onnx.load(str(target)), keep_io_types=True, op_block_list=FULL_SIZE_OPERATIONS
    )
    onnx.save(small, str(target))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
