<p align="center">
  <img src="docs/images/banner.svg" alt="Auto-Dub: subtitled anime, spoken in English, live on your own PC" width="100%">
</p>

You found a great show, but it only has subtitles. Reading them means looking away from the picture, just when it gets good.

**Auto-Dub reads the subtitles for you, out loud.** It watches the subtitle area of your screen, removes the original voices from the sound, and speaks each line in English instead. Music, effects and atmosphere stay. It happens live, while you watch in your normal browser.

## What it does

| | |
|---|---|
| 🎭 **A voice for each character** | Women and men always get fitting voices. Auto-Dub learns by itself who is speaking, so a character who comes back sounds the same again. |
| 🌏 **Your kind of English** | Choose English (US) or English (UK). |
| 🎵 **Keeps the music** | Only the voices are taken out. The music stays at one steady level, and the English voice is about as loud as the voices in the scene. |
| ⏩ **Follows your speed** | Watch as fast or as slow as you like. The speech keeps pace with the video. |
| ⏸️ **Pauses with you** | Pause the video, and the voice waits too. |
| 🎧 **Follows your headphones** | Connect earbuds in the middle of a scene, and the sound moves along. |
| 🔒 **Stays on your PC** | No internet, no account, no large language model. |

<p align="center">
  <img src="docs/images/screenshot.png" alt="The Auto-Dub window while dubbing a test video" width="620">
</p>

## How it works

<p align="center">
  <img src="docs/images/how-it-works.svg" alt="The picture becomes English speech, the sound loses its voices, and both are mixed" width="100%">
</p>

Small, specialised models work together, all on your own computer:

| Job | Model | Licence |
|---|---|---|
| Taking the voices out of the sound | [Mel-Band RoFormer small](https://huggingface.co/Aname-Tommy/Mel_Band_Roformer_small) | MIT |
| Reading the subtitles | [PP-OCR](https://github.com/PaddlePaddle/PaddleOCR) through [RapidOCR](https://github.com/RapidAI/RapidOCR) | Apache 2.0 |
| Recognising who speaks | [CAM++ and ERes2NetV2](https://github.com/modelscope/3D-Speaker) | Apache 2.0 |
| Telling women from men | [CED](https://github.com/RicherMans/CED) | Apache 2.0 |
| Speaking English | [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) | Apache 2.0 |

On a laptop with an RTX 3050, a line is typically spoken about a second after its subtitle appears. Music and effects run about 0.5 seconds behind the picture.

## Get started

You need Windows 11 and a reasonably fast graphics card. Download **AutoDub-Setup.exe** from the [latest release](https://github.com/GreatNerve/Auto-Dub/releases/latest) and run it. The file is not signed, so Windows may warn you: choose **More info**, then **Run anyway**. Changes made since that release are only in the source code.

<details>
<summary><b>Rather run it from the source code?</b></summary>

You also need [Git](https://git-scm.com) and [uv](https://docs.astral.sh/uv/), which takes care of Python:

```
git clone https://github.com/GreatNerve/Auto-Dub.git
cd Auto-Dub
uv sync
uv run tools/download_models.py
uv run autodub
```

The models are about 740 MB. Two of them are converted on your PC the first time, which takes a few minutes and downloads some extra tools. After an update, run `uv run tools/download_models.py` again, as the models may have changed.

</details>

Then, with Auto-Dub open:

1. Play your video with English subtitles on. Press **Refresh lists** and choose its window.
2. Press **Select subtitle area** and drag a box around the subtitles.
3. Press **Start dubbing** and enjoy the show.

> [!TIP]
> Press `Ctrl+Alt+B` during opening and ending songs to hear the original, and again to go back.

<details>
<summary><b>Something is not right?</b></summary>

- **Wrong text is read aloud:** select the subtitle area again. Its position changes when you switch to or from full screen.
- **No subtitles are found:** keep part of the video visible, because browsers stop drawing a window that is completely covered. If the letters have no dark outline, untick **Subtitles have a dark outline or box**.
- **The preview is black:** the site is probably copy-protected. Auto-Dub does not work around that.
- **The sound breaks up:** if **Late steps** or **Dropouts** keep rising, close games and other programs that use the graphics card.
- **The voice is hard to hear:** lower **Music and effects** a little.
- **Other sounds are dubbed too:** close other tabs that play sound, as a browser is dubbed as a whole.
- **A new show has the wrong voices:** press **Start over** next to **Characters**.
- **The player stays silent afterwards:** start Auto-Dub again, and it gives the player its volume back.

Log files are in `%APPDATA%\AutoDub`.

</details>

## Good to know

This is a young project, tested so far in Brave and Chrome. It reads English subtitles and speaks American or British English. It gets to know the characters while you watch, so the first lines of a new show may switch voices, and characters who sound very alike may share one.

## Build your own setup file

This makes a single `dist/AutoDub-Setup.exe` that installs Auto-Dub on any Windows 11 PC, without Python or the steps above:

```
winget install JRSoftware.InnoSetup
uv run python packaging/build.py
```

## For developers

```
uv run pytest                              # tests
uv run ruff check src tests && uv run mypy # style and types
```

| Folder | Contents |
|---|---|
| [src/autodub/audio](src/autodub/audio) | Recording, voice removal, mixing and playback |
| [src/autodub/subtitles](src/autodub/subtitles) | Finding and reading subtitles |
| [src/autodub/speech](src/autodub/speech) | Speaking, pace, and who gets which voice |
| [src/autodub/ui](src/autodub/ui) | The window |
| [benchmarks](benchmarks) | Repeatable speed and quality tests |
| [docs/plans](docs/plans) | Design and measurements |

## Join in

Do you also love shows that never come out in your language? You are welcome to help. [CONTRIBUTING.md](CONTRIBUTING.md) has just one request before you open a pull request: enjoy something with your own build for 30 minutes first.

## Licence

[GPL 3.0](LICENSE): you may use, change and share Auto-Dub, as long as you share your changes under the same licence.
