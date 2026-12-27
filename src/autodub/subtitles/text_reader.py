"""Reads the text in a picture."""

from __future__ import annotations

from typing import Any, Protocol

import cv2
import numpy as np
from rapidocr import RapidOCR
from rapidocr.utils.output import RapidOCROutput

from autodub.processor_model import open_processor_model
from autodub.subtitles.window_capture import Picture

READING_THREADS = 4
LARGEST_SEARCH_SIDE = 480
LEAST_CONFIDENCE = 0.6
SAME_ROW_FRACTION = 0.5


class TextReader(Protocol):
    """Anything that can read text from a picture."""

    def read_lines(self, picture: Picture) -> list[str]:
        """Return the lines of text from top to bottom."""


class RapidOcrTextReader:
    """Reads text with the PP-OCR models."""

    def __init__(self) -> None:
        """Load the models."""
        self._engine = RapidOCR(
            params={
                "EngineConfig.onnxruntime.intra_op_num_threads": READING_THREADS,
                "Global.log_level": "critical",
                "Global.text_score": LEAST_CONFIDENCE,
                "Det.limit_type": "max",
                "Det.limit_side_len": LARGEST_SEARCH_SIDE,
            }
        )

    def warm_up(self) -> None:
        """Run once so that the first real subtitle is not slow."""
        picture = np.full((120, 900, 3), 255, np.uint8)
        cv2.putText(picture, "Getting ready", (200, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
        # The library opens each model when it is first needed, without a way to set this up.
        self.read_lines(picture)
        parts: tuple[Any, ...] = (self._engine.text_det, self._engine.text_rec)
        for part in parts:
            model = part.session
            model.session = open_processor_model(model.session._model_path, READING_THREADS)
        self.read_lines(picture)

    def read_lines(self, picture: Picture) -> list[str]:
        """Return the lines of text from top to bottom."""
        result = self._engine(picture, use_cls=False)
        if not isinstance(result, RapidOCROutput) or result.txts is None or result.boxes is None:
            return []
        return join_rows(list(zip(result.boxes, result.txts, strict=True)))


def join_rows(pieces: list[tuple[np.ndarray, str]]) -> list[str]:
    """Join pieces of text that are side by side, given with their four corner points."""
    rows: list[list[tuple[float, float, float, str]]] = []
    for corners, text in sorted(pieces, key=lambda piece: float(piece[0][:, 1].mean())):
        middle, height = float(corners[:, 1].mean()), float(np.ptp(corners[:, 1]))
        piece = (float(corners[:, 0].min()), middle, height, text)
        if rows and abs(rows[-1][0][1] - middle) < SAME_ROW_FRACTION * min(rows[-1][0][2], height):
            rows[-1].append(piece)
        else:
            rows.append([piece])
    return [" ".join(piece[3] for piece in sorted(row)) for row in rows]
