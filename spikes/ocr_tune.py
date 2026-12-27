"""Spike: where does RapidOCR spend its time, and does isolating the letters rescue Windows OCR?"""
import sys
import time

import cv2
import numpy as np
import psutil
from ocr_compare import FONTS, LINES, frame, report, windows
from PIL import Image


def isolate(img: Image.Image) -> Image.Image:
    """Keep bright fill that touches the dark outline; return black text on white, enlarged."""
    a = np.asarray(img).astype(np.int16)
    hi, lo = a.max(2), a.min(2)
    white = (lo > 200)
    yellow = (a[:, :, 0] > 200) & (a[:, :, 1] > 200) & (a[:, :, 2] < 110)
    dark = cv2.dilate((hi < 50).astype(np.uint8), np.ones((5, 5)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats((white | yellow).astype(np.uint8), connectivity=8)
    edge = cv2.morphologyEx((lab > 0).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3))) * (lab > 0)
    total = np.bincount(lab[edge > 0], minlength=n)
    near = np.bincount(lab[(edge > 0) & (dark > 0)], minlength=n)
    keep = (near > 0.8 * np.maximum(total, 1)) & (stats[:, 3] < 80) & (stats[:, 4] > 6)
    keep[0] = False
    out = np.where(keep[lab], 0, 255).astype(np.uint8)
    return Image.fromarray(cv2.GaussianBlur(out, (3, 3), 0)).convert("RGB")


if __name__ == "__main__":
    print("CPU load now", psutil.cpu_percent(1))
    if sys.argv[1] == "windows":
        read = windows()
        report("windows + isolated letters", lambda im: read(isolate(im)))
    else:
        from rapidocr import RapidOCR

        imgs = [np.asarray(frame(t, FONTS[i % 3], i))[:, :, ::-1] for i, t in enumerate(LINES[:6])]
        for threads in (4, 6, 10):
            for side in (None, 736, 480):
                p = {"EngineConfig.onnxruntime.intra_op_num_threads": threads, "Global.log_level": "critical"}
                if side:
                    p |= {"Det.limit_type": "max", "Det.limit_side_len": side}
                e = RapidOCR(params=p)
                e(imgs[0], use_cls=False)
                res = []
                for im in imgs:
                    t = time.perf_counter()
                    r = e(im, use_cls=False)
                    res.append(((time.perf_counter() - t) * 1000, *[1000 * (v or 0) for v in r.elapse_list]))
                print(f"threads {threads} det side {side}: total/det/cls/rec median ms", np.median(np.array(res), 0).round().tolist(), "|", " ".join(r.txts or []), flush=True)
