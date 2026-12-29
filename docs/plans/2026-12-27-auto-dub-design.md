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
| Playback speed | Mostly 2x, so 2x is the main target; 1x must work too |
| Songs | Hotkey switches to the original audio, with dubbing off |
| Users | You, on this laptop (RTX 3050 6 GB, 16 GB RAM, Windows 11), delivered as one setup file that can be copied elsewhere |

## Approach

Python 3.11 with `uv` and a PySide6 window. **Choose for best sound and lowest delay, using as much GPU and CPU as needed.** App size, power use and load are not constraints. The hard limits are 6 GB of video memory and keeping up with live playback.

- **GPU:** mainly for voice removal, the heaviest job. Any speed gained is spent on a better model or a shorter delay. A little is left free so the video itself does not stutter.
- **CPU (10 cores):** OCR and pitch detection run in parallel. Speech runs on whichever of GPU or CPU gives the lowest overall delay.
- **Separate processes:** voice removal and audio output get their own process at raised priority, so OCR or the window can never cause a dropout.
- **Runtime:** the fastest of TensorRT, CUDA (ONNX or PyTorch) and DirectML on this laptop. If DirectML is close, prefer it: the single setup file is far smaller and runs on any graphics card.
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
- **Keeping up:** a playback speed setting (1x to 2x) sets the base speaking speed. If lines still queue up, speak faster, up to the fastest speed that stays clear in the step 0 test. If more than two lines are waiting, drop the oldest.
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
| Voice-removal quality: the same anime clips, at 1x and 2x playback, through every model that is fast enough | You compare them blind and pick the best | Keep the baseline and raise its look-ahead, trading delay for quality |
| Screen capture on each site and player you use | Subtitles readable | That site is listed as unsupported |
| Speech at 2x: clarity, speed and time to first sound | Clear to you at 2x, and keeps up with typical subtitles at 2x | Generate at normal speed and time-compress, or shorten pauses |
| OCR comparison on about 50 real subtitle frames | At least 98% of characters correct, under 100 ms | Enlarge/threshold the image, or use the other engine |

The 0.5 s delay I quoted is an estimate. Published Demucs speeds are for faster cards and disagree widely, so this test decides the real figure.

### Step 0 results (2026-12-27, short tests)

- **Hiding the original:** works at 0.1% volume, also in Chrome; the sound belongs to a child process, so match the whole process tree.
- **Voice removal:** HT-Demucs, fp16, CUDA, 5 s context, 200 ms step: 116 ms median, 138 ms worst, 0 of 29 passes late with speech running. Delay about 0.43 s.
- **Rejected:** RoFormer (1.2 to 3.1 s per pass). The fine-tuned Demucs is no better at 2x. DirectML runs out of memory in the model's final inverse-STFT step.
- **OCR:** RapidOCR on isolated letters, detector size 480: 30 of 30 synthetic lines exact, about 55 ms.
- **Speech:** Kokoro on CPU, about 450 ms per line under load; the GPU is no faster. 28 to 31 characters per second at its 2x limit.
- **Window capture:** 9 ms, works while covered.
- **Still open:** real anime clips and sites, a film-dialogue model, load while a video plays, listening by the user.

### Prototype results (2026-12-27, made-up scene in Chrome)

- Steps 1 to 5 are built. At 2x: 10 of 10 subtitles exact, 9 of 10 voices right, 0 dropouts, sound delay 0.54 s, speech starts about 0.7 s after its subtitle (1.0 s at 1x).
- Added: speaking speed follows the pace of the original, and speech can be shifted earlier or later.
- First real episode (Brave, full screen): 16 lines in a row dubbed. Fixed afterwards: English speech was 20 dB louder than the music, so it now follows the loudness of the original voice; sound follows the Windows output device; speech waits while the video is paused; the player is hidden and restored on every device.
- **Speaking speed** follows the playback speed that the player reports to Windows, and how long lines of that length stay visible in this video. At 2x on the episode, lines start about 0.8 s after their subtitle.
- **Women and men** always get different voices. The CED sound recognition model hears the difference; pitch does not, as a sleepy girl speaks as low as a boy. In conversations between 18 Japanese voice actors 98% of lines were right, not counting one boy who sounds like a girl. In a real scene it was 23 of 25.
- **Sound comes before its subtitle:** recorded sound runs about 0.35 s ahead of the picture, so listening starts that much before a subtitle appears. In 44 lines of a real episode this raised the right female or male voices from 38 to 42.
- **Speed:** in a fast scene at 2x, speech is sent 0.54 s after its subtitle (median, worst 0.88 s) and is heard about 0.1 s later. Before, it was 1.22 s and 1.84 s. The causes were idle model threads that kept the processor busy, listening too late, silence around each line, and slow speech preparation.
- **Indian English** was tried with a Piper model of four Hindi native speakers (L2-ARCTIC) and removed again, because it did not sound right to the user.
- **A voice for each character** (can be switched off): two speaker models (CAM++ and ERes2NetV2) describe the first 0.9 s of a line, and later the whole line. All lines heard are grouped afresh after every line (Ward's method), so mistakes are corrected and somebody who returns is recognised. With the same voice actors, 66% of lines were in the character's own voice, and 79% after the first 15 lines. The earlier method reached 51% and 55%.
- **One person, one voice:** regrouping often split a few lines off somebody known, who then changed voice. Now somebody split off keeps the voice they were heard with, until three lines clearly differ. Voice changes between two lines of one voice actor fell from 26% to 14%; in return, two people of the same sex share a voice more often, mostly when they sound alike.
- **Voice removal overflow:** the 16-bit model multiplies the average squared loudness by 65,504, so at a loudness of 1 about half of all steps became silence. It is now fed at half that loudness.
- **One smooth sound:** the English voice was 3 to 10 dB duller above 1,000 Hz than the actors and had no echo at all, so it seemed pasted on. It now gets more high tones and a quiet room echo (-20 dB, like the scene). Turning loud music down under each line was tried and removed, as it was heard going up and down (28 to 56 times a minute). Speeding up a line no longer cuts holes into it.
- **Steady pace:** the speech engine is faster than was assumed (0.19 s plus 1/20 s per character), so long lines were rushed at up to 2.9x next to short ones at 1.8x. Now most lines are spoken at 2.1x at double speed, with the same start delay (median 0.50 s in a replay of 88 real lines).
- In anime, boys speak around 210 Hz and girls around 340 Hz, so 240 Hz separates them.
- **Setup file:** PyTorch made up 4.2 of 5 GB, so voice removal now runs through ONNX Runtime with DirectML, which also supports other graphics cards. One step takes 112 ms on the RTX 3050 and the result is 45 to 55 dB close to the original model. DirectML's graph fusion must stay off: with it, the output is garbage.
- A browser stops drawing when another window covers it completely, so its subtitles cannot be read then.
- **Sound delay** went from about 0.56 s to 0.37 s (measured offline): the model looks at 2 s instead of 4, takes 100 ms at a time (longer on a slower card), and the audio process runs at full speed. Separation quality is within 0.2 dB.
- **Where nobody speaks** the sound is left as it was. This cannot help where the model takes an instrument for a voice, such as strings.
- **Tried and left out:** taking only the centre of the stereo voice (keeps 7 to 14 dB more of an off-centre voice), keeping laughs and screams with CED (at 2% of speech let through it finds only a quarter to a third of them), and Silero VAD (let 1 to 4% of quiet speech through).
- **Cleaner voice removal:** HT-Demucs took part of the music and effects out with the voices, and blending its steps in nine ways did not help. A small Mel-Band RoFormer that hears 1 s at a time loses 4.8 dB of the background under a voice at 2x instead of 10.2 dB, and its level moves by 1.3 dB instead of 4.1 dB. At 1x it loses 3.6 dB instead of 5.7 dB, but the level moves slightly more, 1.6 dB instead of 1.2 dB (36 s of a made-up mix). It takes about 115 ms a step, so steps are now 150 ms, or 200 ms on a slower card.
- **Steady English:** each line stays within 2 dB of the usual loudness, keeps one speed from start to end, and fades in and out. In fast shouting, lines start about 0.3 s later in return.
- Still open: other sites and players, a full 30-minute episode, other graphics cards.

**1. Audio path:** capture, separate, play background. *Check: a 30-minute episode plays without dropouts or growing delay.*
**2. Subtitles:** capture, area selection, OCR, clean-up. *Check: the log matches the subtitles of a test episode, with no repeats.*
**3. Speech:** Kokoro, queue, speed-up, mixing. *Check: a full scene is dubbed, and lines start within about 0.7 s of appearing.*
**4. Male/female choice.** *Check: right for most lines in a mixed scene; threshold adjustable.*
**5. Main window, saved settings, hotkeys.** *Check: usable from launch to dubbing without a terminal.*
**6. Package** as one `AutoDub-Setup.exe` (PyInstaller, then Inno Setup) with the models included. *Check: installs and runs from that single file with networking off.* Docker is not possible: a container cannot see the Windows desktop or its audio.

Not included: translation, other languages, automatic song detection, delayed video window, tuning for other computers.

## Code quality rules

- **Readable names:** full words that say what a thing is, with units where they matter (`playback_delay_ms`, `subtitle_text`). No single letters or private abbreviations.
- **Small pieces:** one job per file and per function. Type hints everywhere, and a short docstring on each public function and class.
- **Swappable parts:** the voice remover, subtitle reader, speech engine and voice chooser each sit behind a small interface. A new language, model or voice is a new file, not a change to the pipeline.
- **One direction:** the window talks to the pipeline, and the pipeline talks to the parts. Parts never import each other or the window.
- **Standard conventions:** PEP 8 names and the `src/` layout, checked automatically by `ruff` (style, names, docstrings, type hints) and `mypy`.
- **No magic numbers:** every tunable value has a name and lives in `settings.py`.
- **Tests beside every rule** that decides something (clean-up, queueing, speed, voice choice).
- Code in `spikes/` is throwaway and is never copied into the app.

## Machine-learning project rules

- **Model list:** `models.toml` names every model with its version, source, licence and checksum. The app refuses a file that does not match.
- **Same steps everywhere:** each model has one `load`, `warm_up` and `run`, with its input and output preparation in the same file. The app and the benchmarks use the same code.
- **Benchmarks:** `benchmarks/` measures speed, separation quality and OCR accuracy on fixed samples at 1x and 2x, and saves dated results. A model is changed only when these improve.
- **Repeatable:** dependencies are locked with `uv.lock`, and random test data uses fixed seeds.
- **Live measurements:** the app logs time per stage, total delay, late passes and GPU memory.
- No training is planned; only existing models are used.

## Files

```
README.md
pyproject.toml
docs/plans/2026-12-27-auto-dub-design.md   this design
spikes/                                    step 0 scripts
models.toml                                model versions, sources, licences, checksums
benchmarks/                                speed and quality tests
src/autodub/
  app.py                     starts the application
  settings.py                named, saved settings
  model_store.py             finds and checks the model files
  pipeline.py                connects the parts, start/stop, preloading
  audio/
    player_capture.py        records the player and hides its original sound
    voice_remover.py         interface, and the streaming Demucs version
    mixer.py                 levels, delay, bypass, speaker output
  subtitles/
    window_capture.py        pictures of the subtitle area
    text_isolation.py        keeps only the subtitle letters
    text_reader.py           interface, and the RapidOCR version
    line_tracker.py          clean-up, repeats, new-line detection
  speech/
    speech_engine.py         interface, and the Kokoro version
    speech_queue.py          speaking order and speed at 1x to 2x
    voice_chooser.py         male or female from the original voice
  ui/
    main_window.py
    subtitle_area_selector.py
tests/                       same layout as src/autodub
packaging/                   PyInstaller and Inno Setup files
```

## Verification

- **Unit tests (pytest):** subtitle clean-up and repeats, queue and speed rules, pitch choice on sample voices, streaming chunks joining without gaps, and volume restore after a simulated crash.
- **Offline end-to-end test:** feed a recorded clip and its frames through the pipeline, then check the spoken lines against a known list and measure the remaining voice level.
- **Live test:** one full episode at 2x each in a browser and in a local player, logging delay, dropouts, GPU memory (under 6 GB) and missed lines. You judge the sound.
- **Offline check:** run the packaged app with networking disabled.
