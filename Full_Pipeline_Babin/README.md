# Full_Pipeline_Babin — Standalone AI Movie Dubbing & Lip-Sync Studio

> **We want to develop a speaker-independent, English-to-Hindi/Bengali AI video-dubbing system that learns natural multilingual speech articulation and uses neural lip generation, expressive speech synthesis and audiovisual evaluation to produce videos that look like the original speaker genuinely performed in the target language.**

**Full_Pipeline_Babin** is a **100% standalone, single-folder, single-command application** engineered for both short clips (5–60 seconds) and **1 to 5 minute movie scenes** — requiring zero paid cloud API keys and zero external sibling folder dependencies.

---

## Key Capabilities Built Into This Folder

- **Single-Command Web Studio (`python app.py`)**: Opens `http://127.0.0.1:8000` with video upload, Hindi (`hi`) / Bengali (`bn`) selection, voice engine controls, live 7-step logs, QA scorecard, side-by-side comparison players, and MP4 download.
- **Speaker Identity, Pitch, Effort & Multi-Speaker Support**:
  - Uses **Demucs (`htdemucs`)** + **70 Hz high-pass filtering** + **`noisereduce` cleanup** to extract up to **6 clean, silence-free clips per speaker** while keeping original background music and SFX (`background.wav`) completely untouched.
  - **Hindi (`hi`)**: Default **Coqui XTTS v2 multi-clip cloning** (`temperature=0.65`, best-of-`N` MFCC + $F_0$ candidate scoring, native speed fitting) to preserve actor timbre.
  - **Bengali (`bn`) & Fast Mode**: **Microsoft Edge Neural TTS** (`bn-IN` / `hi-IN`) + **OpenVoice V2 `ToneColorConverter`** + **segment-locked Praat PSOLA dynamic prosody & RMS effort morphing** for native Bengali articulation paired with the actor's real vocal timbre and intonation.
  - **Auto Multi-Speaker Clustering**: Automatically separates distinct speakers (`SPEAKER_00`, `SPEAKER_01`, ...) in multi-actor movie scenes so dialogues stay assigned to the right voice.
- **Exact Movie Timeline Alignment**: Translates and synthesizes **utterance-by-utterance** anchored to Faster-Whisper `[start_s, end_s]` timestamps so dialogue begins precisely when each actor opens their mouth and respects silent gaps.
- **Movie-Safe Streaming Lip-Sync**:
  - Streams active speaking batches (`chunk_frames=48`) directly into FFmpeg H.264/AAC (`CRF 17`) so 1–5 minute 1080p clips never exhaust RAM.
  - **Shot-Cut & Non-Face Safe**: Automatically passes through non-face frames (B-roll, cutaways, dark fades, extreme profiles) via hybrid MediaPipe + stride-calibrated S3FD tracking instead of crashing with `Face not detected`.
  - **Adaptive Mouth Restoration + Sub-Nasal `SelectiveCompositor`**: Runs ROI-Fast **GFPGAN v1.4** automatically on CUDA GPUs or `<3 ms/fr` luminance micro-contrast sharpening on CPU (`--enhance-mode auto|fast|gfpgan|off`), and blends strictly below MediaPipe Landmark `164` (subnasale), leaving eyes, spectacles, hair, and background 100% untouched.
- **Independent 4-Axis QA Report**: Scores Voice Preservation, A/V Sync (MAR–RMS cross-correlation), Visual Sharpness/Stability, and Overall Score in `qa_report.json`.

---

## Prerequisites

1. **Python 3.11** (Recommended: `3.11.9` — required for compatible binary wheels across `coqui-tts`, `mediapipe==0.10.x`, `basicsr`, and `gfpgan`).
2. **FFmpeg & FFprobe** available on system `PATH`:
   - **Windows (PowerShell):** `winget install Gyan.FFmpeg`
   - **macOS:** `brew install ffmpeg`
   - **Ubuntu / Debian:** `sudo apt update && sudo apt install -y ffmpeg git`
3. **Git** on `PATH` (used by `setup_models.py` to fetch Wav2Lip and OpenVoice runtimes).
4. **Hardware Note**: An NVIDIA CUDA GPU accelerates XTTS v2, Wav2Lip, and GFPGAN significantly. On CPU-only laptops (e.g., 16 GB Intel i5), `--enhance-mode auto` automatically switches Stage 6 to fast CPU luminance sharpening and hybrid MediaPipe + S3FD keyframe tracking so renders finish ~40–50x faster than per-frame CPU GFPGAN, though 1–5 minute clips still take several minutes (choose **OpenVoice V2 / Fast** mode for the quickest CPU turnaround).

---

## Complete Installation & Activation Guide

First, navigate into the `Full_Pipeline_Babin` directory:

```bash
cd Full_Pipeline_Babin
```

### Track A — Standard Python `venv` (All Operating Systems)

#### 1. Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python setup_models.py
```

> **PowerShell Execution Policy Note:** If `Activate.ps1` is blocked, run once:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`
> Never type `.\.venv` alone — always activate via `.\.venv\Scripts\Activate.ps1`.

#### 2. Windows Command Prompt (`cmd.exe`)

```bat
python -m venv .venv
.\.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
python setup_models.py
```

#### 3. Windows Git Bash

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python setup_models.py
```

#### 4. macOS / Linux (`bash` / `zsh`)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python setup_models.py
```

---

### Track B — Fast Setup with `uv` (Optional)

If you have [`uv`](https://docs.astral.sh/uv/) installed, create a seeded Python 3.11 virtual environment, activate it for your shell, install packages, and fetch models:

#### Windows PowerShell (`uv`)

```powershell
uv venv --python 3.11 --seed .venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
python setup_models.py
```

#### Windows Git Bash (`uv`)

```bash
uv venv --python 3.11 --seed .venv
source .venv/Scripts/activate
uv pip install -r requirements.txt
python setup_models.py
```

#### macOS / Linux (`uv`)

```bash
uv venv --python 3.11 --seed .venv
source .venv/bin/activate
uv pip install -r requirements.txt
python setup_models.py
```

*(To verify all checkpoints are downloaded properly at any time, run: `python setup_models.py --verify`)*

---

## Running the Studio

### Option 1: Single-Command Web UI (Recommended)

With your virtual environment activated (or directly with `.venv`), run:

```bash
python app.py
```

*(Direct non-activated Windows command: `.\.venv\Scripts\python.exe app.py`)*

Your browser opens **`http://127.0.0.1:8000`** automatically:

1. Upload your English MP4 / MOV / MKV / WEBM video (5s up to 5 min movie clip).
2. Choose **Hindi** or **Bengali**, **Voice Engine**, **Speaker Mode**, and **Lip-Sync / GFPGAN** options.
3. Click **Start Full Dubbing & Lip-Sync**, watch real-time logs & progress, review the **QA Scorecard**, compare **Original vs. Dubbed+LipSynced** side-by-side, and download the final MP4.

### Option 2: Command-Line Interface (CLI)

```bash
# English -> Hindi with XTTS v2 multi-clip cloning + Wav2Lip + GFPGAN Mouth HD
python pipeline.py --input clip.mp4 --lang hi --output outputs/clip_hi.mp4

# English -> Bengali with Edge-TTS + OpenVoice V2 + Dynamic Prosody + Wav2Lip + GFPGAN
python pipeline.py --input clip.mp4 --lang bn --output outputs/clip_bn.mp4

# Faster CPU preview (OpenVoice V2 voice conversion, no mouth enhancement)
python pipeline.py --input movie_scene.mp4 --lang hi --voice-mode openvoice --no-enhance

# Force GFPGAN v1.4 ROI restoration even on CPU (slow, highest texture detail)
python pipeline.py --input clip.mp4 --lang bn --enhance-mode gfpgan
```

### Option 3: Smoke Tests

```bash
pytest tests/test_smoke.py -v
```

---

## Project Layout

```text
Full_Pipeline_Babin/
├── README.md                  # Full setup, OS activation, Web UI & CLI usage guide
├── ARCHITECTURE.md            # Mermaid architecture diagrams & engineering design
├── INSTRUCTIONS.md            # Working principle of every single file in this folder
├── LICENSE                    # MIT License (Copyright (c) 2026 Babin)
├── requirements.txt           # Unified Python 3.11 dependencies
├── config.py                  # PipelineConfig & global tuning parameters
├── setup_models.py            # Standalone checkpoint & Wav2Lip/OpenVoice bootstrapper
├── app.py                     # FastAPI Web Studio launcher (`python app.py`)
├── pipeline.py                # 7-stage end-to-end orchestrator & CLI
├── core/
│   ├── __init__.py
│   ├── media_io.py            # FFmpeg/FFprobe utils, video probe, torchaudio Windows shim
│   ├── audio_separator.py     # Cached Demucs stem split + 70 Hz HPF + spectral denoise
│   ├── transcriber_translator.py # Faster-Whisper VAD ASR + cadence-aware translation
│   ├── voice_profiler.py      # Multi-speaker clustering & 6-clip clean voice extraction
│   ├── voice_synthesizer.py   # Hybrid XTTS v2 / OpenVoice V2 / Praat dynamic prosody
│   ├── audio_timeline.py      # Exact cue placement, gentle timbre EQ & BGM remix
│   ├── lipsync_engine.py      # Streaming shot-safe Wav2Lip + ROI GFPGAN + SelectiveCompositor
│   └── qa_evaluator.py        # 4-axis Audiovisual QA evaluator -> qa_report.json
├── templates/
│   └── index.html             # Single-page Movie Dubbing & Lip-Sync Studio UI
└── tests/
    └── test_smoke.py          # Standalone unit & integration verification tests
```

---

## License

This standalone module is distributed under the **MIT License** — see [`LICENSE`](LICENSE).
