# Auto-Dub: live English dubbing for subtitled anime (Windows)

## Context

You watch subtitled anime with Japanese audio and want to hear it in English. The app watches the subtitle area on screen, reads each line aloud in a good English voice, and removes the Japanese voices from the sound while keeping music and effects. It runs live, fully offline, with no LLM. The folder `d:\@2025\auto-dub` is empty, so this is a new project.

### Decisions made

| Topic | Decision |
|---|---|
| Content | Anime first; movies and other video later |
| Language | English subtitles to English voice. Translation is a very late stage and is not designed now |
| Sources | Browser and local players. DRM sites only if they can be captured normally; no bypassing |
| Sync | Watch in the normal player; a small background-audio delay is accepted |
| Voices | Automatic male/female choice from the pitch of the original voice |
| Setup | One standalone app, OBS-style source pickers, no separate driver install |
| Songs | Hotkey switches to the original audio, with dubbing off |
| Users | Only you, on this laptop (RTX 3050 6 GB, 16 GB RAM, Windows 11) |

## Approach

Python 3.11 with `uv` and a PySide6 window. **Choose for best sound and lowest delay, using as much GPU and CPU as needed.** App size, power use and load are not constraints. The hard limits are 6 GB of video memory and keeping up with live playback.

- **GPU:** mainly for voice removal, the heaviest job. Any speed gained is spent on a better model or a shorter delay. A little is left free so the video itself does not stutter.
- **CPU (10 cores):** OCR and pitch detection run in parallel. Speech runs on whichever of GPU or CPU gives the lowest overall delay.
- **Separate processes:** voice removal and audio output get their own process at raised priority, so OCR or the window can never cause a dropout.
- **Runtime:** the fastest of TensorRT, CUDA (ONNX or PyTorch) and DirectML on this laptop.
- **Preloading:** all models are loaded and warmed up before Start is enabled, so the first line is not late.

```
Player window --capture--> subtitle area --OCR--> clean text --Kokoro--> English voice --+
                                                      ^ male/female                      |
Player audio --capture--> remover -> original voice --+                                  +--> mixer --> your speakers
(turned down to ~silent)        \--> music + effects ------------------------------------+
```

| Part | Choice | Notes |
|---|---|---|
| Audio capture | Windows process loopback (`proc-tap`, or a small own binding if it cannot return float32) | Captures only the chosen app, so our own output is never recaptured |
| Hiding the original | Set the player's Windows volume to about 0.1% and boost the capture by the same factor | Avoids a driver. **Unproven; tested first** |
| Voice removal | Best-sounding model that keeps up live. HT-Demucs streaming is the baseline, compared with its fine-tuned vocal version, a RoFormer vocal model and a film-dialogue model | Background = original minus voice, which keeps effects the model would otherwise drop |
| Screen capture | Windows Graphics Capture (`windows-capture`) | Captures the chosen window even when partly covered |
| OCR | Windows built-in OCR or RapidOCR, whichever is more accurate within 100 ms | Every captured frame is checked for change; OCR runs on each change |
| Speech | Kokoro-82M at full precision | Apache 2.0 model with 28 English voices. Many larger voice models are built on an LLM, which you ruled out |
| Male/female | Pitch of the separated Japanese voice | Falls back to the previous voice when unclear |

### Behaviour

- **Subtitle handling:** wait for two matching reads (handles fade-ins), never repeat the same line, drop `[sound notes]`, `♪` lines and `NAME:` labels, and split two-speaker `-` lines.
- **Keeping up:** if a new line arrives while one is playing, speak faster, up to 1.4x. If more than two lines are waiting, drop the oldest.
- **Bypass hotkey:** plays the captured original through the same path, so there is no volume jump, and stops dubbing.
- **Safety:** restore the player's volume on stop and exit. The old volume is also saved to disk, so it is restored at next launch after a crash.
- **Overload:** if separation falls behind, play the original audio and show a warning, rather than stuttering.
- **Black capture (DRM):** detect it and say the source cannot be read.

### Main window

- Pickers for video window and audio app (audio follows the window by default), with a live preview.
- "Select subtitle area" button: drag a box, as in Snipping Tool. Saved relative to the window, so it survives moving and resizing.
- Male and female voice pickers with a Test button, and a speaking speed setting.
- Volume sliders for background, dub, and original voice (default 0).
- Start/Stop, hotkey settings, the last line read, and the current delay.

## Build steps

**0. Prove the risky parts.** Small throwaway scripts in `spikes/`, then stop and report results to you.

| Test | Pass | If it fails |
|---|---|---|
| Near-silent volume plus boost | Original inaudible, boosted capture sounds clean | Route the player to an unused existing output; VB-CABLE only with your approval |
| Voice-removal speed on the RTX 3050: each model on each runtime, with a video playing and speech running | Each pass finishes within about 70% of its audio step; total delay 0.7 s or less, then pushed as low as possible | fp16 or shorter context; otherwise you decide whether a longer delay is acceptable |
| Voice-removal quality: the same anime clips through every model that is fast enough | You compare them blind and pick the best | Keep the baseline and raise its look-ahead, trading delay for quality |
| Screen capture on each site and player you use | Subtitles readable | That site is listed as unsupported |
| OCR comparison on about 50 real subtitle frames | At least 98% of characters correct, under 100 ms | Enlarge/threshold the image, or use the other engine |

The 0.5 s delay I quoted is an estimate. Published Demucs speeds are for faster cards and disagree widely, so this test decides the real figure.

**1. Audio path:** capture, separate, play background. *Check: a 30-minute episode plays without dropouts or growing delay.*
**2. Subtitles:** capture, area selection, OCR, clean-up. *Check: the log matches the subtitles of a test episode, with no repeats.*
**3. Speech:** Kokoro, queue, speed-up, mixing. *Check: a full scene is dubbed, and lines start within about 0.7 s of appearing.*
**4. Male/female choice.** *Check: right for most lines in a mixed scene; threshold adjustable.*
**5. Main window, saved settings, hotkeys.** *Check: usable from launch to dubbing without a terminal.*
**6. Package** with PyInstaller as a folder with an `.exe`, models included. *Check: runs with networking off.*

Not included: translation, other languages, per-character voices, automatic song detection, delayed video window, installer, support for other GPUs.

## Files

```
pyproject.toml
docs/plans/2026-12-27-auto-dub-design.md   this design
spikes/                                    step 0 scripts
src/autodub/
  audio_capture.py   process loopback, volume lowering and restore
  separator.py       streaming voice removal (own process)
  screen_capture.py  window capture and crop
  subtitles.py       OCR, change detection, clean-up, repeats
  speech.py          Kokoro, queue, speed
  voice_pick.py      pitch to male/female
  mixer.py           delay, levels, bypass, output
  pipeline.py        processes, preloading and start/stop
  ui/                main window, area selector
  settings.py        saved settings
tests/
```

Before step 0: run `git init`, work on a feature branch, and commit the design document using your personal signed identity, with no Claude attribution.

## Verification

- **Unit tests (pytest):** subtitle clean-up and repeats, queue and speed rules, pitch choice on sample voices, streaming chunks joining without gaps, and volume restore after a simulated crash.
- **Offline end-to-end test:** feed a recorded clip and its frames through the pipeline, then check the spoken lines against a known list and measure the remaining voice level.
- **Live test:** one full episode each in a browser and in a local player, logging delay, dropouts, GPU memory (under 6 GB) and missed lines. You judge the sound.
- **Offline check:** run the packaged app with networking disabled.
