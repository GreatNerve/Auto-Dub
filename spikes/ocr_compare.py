"""Spike: compare Windows OCR and RapidOCR on synthetic anime-style subtitles."""
import asyncio
import difflib
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

LINES = [
    "I'll never forgive you for this!",
    "What are you doing here, Tanaka-san?",
    "If we don't leave now, we'll be late for the\nentrance ceremony.",
    "- Did you hear that?\n- Hear what?",
    "The Demon King's army has 10,000 soldiers.",
    "Wait... Is that really you, Onii-chan?",
    "I will become the greatest hero in all the land!",
    "It's all right. Everything will be fine.",
    "You idiot! Why didn't you tell me earlier?!",
    "Captain, the enemy ship is closing in\nfrom the left side!",
]
FONTS = [("trebucbd.ttf", 44, "white"), ("arialbd.ttf", 38, "white"), ("ariali.ttf", 40, "yellow")]


def frame(text: str, font: tuple, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    low = rng.integers(0, 256, (6, 30, 3), dtype=np.uint8)
    img = Image.fromarray(low).resize((1400, 170), Image.BICUBIC).filter(ImageFilter.GaussianBlur(3))
    d = ImageDraw.Draw(img)
    for _ in range(12):  # hard edges, like line art behind the text
        d.line([tuple(rng.integers(0, 1400, 2) % [1400, 170]) for _ in range(2)], fill=tuple(int(v) for v in rng.integers(0, 256, 3)), width=3)
    d.multiline_text((700, 85), text, font=ImageFont.truetype(font[0], font[1]), fill=font[2], anchor="mm",
                     align="center", stroke_width=3, stroke_fill="black")
    return img


def norm(s: str) -> str:
    return " ".join(s.replace("\n", " ").split())


def report(name: str, read) -> None:
    ratios, exact, times, bad = [], 0, [], []
    read(frame("warm up", FONTS[0], 99))
    for i, text in enumerate(LINES):
        for j, font in enumerate(FONTS):
            img = frame(text, font, i * 10 + j)
            t = time.perf_counter()
            got = norm(read(img))
            times.append((time.perf_counter() - t) * 1000)
            ratios.append(difflib.SequenceMatcher(None, norm(text), got, autojunk=False).ratio())
            exact += got == norm(text)
            if got != norm(text):
                bad.append((norm(text), got))
    print(f"{name}: match {100*np.mean(ratios):.1f}%, exact {exact}/{len(ratios)}, median {np.median(times):.0f} ms, worst {max(times):.0f} ms")
    for want, got in bad[:6]:
        print("   want:", want, "\n   got: ", got)


def rapid():
    from rapidocr import RapidOCR

    engine = RapidOCR()

    def read(img: Image.Image) -> str:
        r = engine(np.asarray(img)[:, :, ::-1], use_cls=False)
        return " ".join(r.txts or [])

    return read


def windows():
    from winsdk.windows.globalization import Language
    from winsdk.windows.graphics.imaging import BitmapPixelFormat, SoftwareBitmap
    from winsdk.windows.media.ocr import OcrEngine
    from winsdk.windows.storage.streams import DataWriter

    print("Windows OCR languages:", [x.language_tag for x in OcrEngine.available_recognizer_languages])
    engine = OcrEngine.try_create_from_language(Language("en-US"))

    async def go(img: Image.Image) -> str:
        w = DataWriter()
        w.write_bytes(img.convert("RGBA").tobytes())
        bmp = SoftwareBitmap.create_copy_from_buffer(w.detach_buffer(), BitmapPixelFormat.RGBA8, img.width, img.height)
        return " ".join(x.text for x in (await engine.recognize_async(bmp)).lines)

    return lambda img: asyncio.run(go(img))


if __name__ == "__main__":
    report(sys.argv[1], {"rapid": rapid, "windows": windows}[sys.argv[1]]())
