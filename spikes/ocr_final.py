"""Spike: RapidOCR accuracy with a capped detector size, on raw and letter-isolated images."""
import sys

import numpy as np
from ocr_compare import report
from rapidocr import RapidOCR

sys.argv, (mode, side) = ["x", "import"], sys.argv[1:3]
from ocr_tune import isolate  # noqa: E402

engine = RapidOCR(params={"EngineConfig.onnxruntime.intra_op_num_threads": 4, "Global.log_level": "critical",
                          "Det.limit_type": "max", "Det.limit_side_len": int(side)})


def read(img):
    if mode == "isolated":
        img = isolate(img)
    return " ".join(engine(np.asarray(img)[:, :, ::-1], use_cls=False).txts or [])


report(f"rapid {mode} side {side}", read)
