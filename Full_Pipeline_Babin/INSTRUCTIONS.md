# Full_Pipeline_Babin — File-by-File Working Principles

This guide summarizes the exact responsibility and internal working principle of every file inside **`Full_Pipeline_Babin/`**.

---

## Root Files

### [`config.py`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/config.py)

- Defines directory anchors (`MODELS_DIR`, `GFPGAN_WEIGHTS_DIR`, `OUTPUTS_DIR`, `WORK_DIR`, `TEMPLATES_DIR`), supported target languages (`hi`, `bn`) with voice/phonetic metadata (`SUPPORTED_TARGET_LANGUAGES`), and the validated [`PipelineConfig`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/config.py) dataclass controlling ASR model size, Demucs model, speaker clustering mode, voice backend, chunk size (`48` frames), and adaptive `enhance_mode` (`auto|fast|gfpgan|off`).

### [`setup_models.py`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/setup_models.py)

- Standalone model and runtime bootstrapper. Clones/patches `Rudrabha/Wav2Lip` into `models/wav2lip/` (patching `librosa.filters.mel` keyword arguments and `sfd_detector.py` `torch.load` safety) and clones `myshell-ai/OpenVoice` into `models/openvoice/OpenVoice/`.
- Populates all 7 required weight files (`wav2lip_gan.pth`, `s3fd.pth`, `GFPGANv1.4.pth`, `detection_Resnet50_Final.pth`, `parsing_parsenet.pth`, and OpenVoice V2 `config.json` + `checkpoint.pth`), copying from optional sibling caches when present or downloading automatically from HuggingFace/GitHub. Exposes `--verify` and `--no-local-seed`.

### [`requirements.txt`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/requirements.txt)

- Single consolidated dependency list pinning `numpy>=1.26.4,<2.0`, `protobuf>=4.25.3,<5.0`, and `setuptools<81` so `coqui-tts`, `mediapipe==0.10.x`, `basicsr`, `gfpgan`, `demucs`, `faster-whisper`, and `edge-tts` install side-by-side in one Python 3.11 `.venv`.

### [`pipeline.py`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/pipeline.py)

- Master 7-stage orchestrator (`run_pipeline(cfg, progress_cb)`) and CLI entry point (`python pipeline.py --input ... --lang ...`).
- Sequences media probing/audio extraction -> Demucs stem separation -> Faster-Whisper ASR & translation -> speaker profiling/clustering -> expressive speech synthesis & timeline assembly -> streaming Wav2Lip/GFPGAN lip-sync -> QA evaluation, handling silent/no-speech clips safely.

### [`app.py`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/app.py)

- Single-command FastAPI + Uvicorn Studio server (`python app.py`) listening on `http://127.0.0.1:8000` with optional auto-browser launch (`--no-browser` disables it) and Windows `ConnectionResetError` suppression.
- Streams uploads up to `1500 MB`, runs `run_pipeline()` asynchronously in a worker thread with progress polling (`/api/status/{job_id}`), exposes runtime health checks (`/api/health`), and serves source/dubbed videos (`/api/video/{job_id}/{kind}`).

### [`.gitignore`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/.gitignore)

- Keeps Git clean by excluding `.venv/`, `work/`, `outputs/`, `models/`, `gfpgan/`, intermediate `.wav`/`.mp3`/`.mp4` renders, checkpoints, and `__pycache__/`.

---

## `core/` Package

### [`core/__init__.py`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/core/__init__.py)

- Marks `core/` as the internal standalone pipeline package.

### [`core/media_io.py`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/core/media_io.py)

- Locates `ffmpeg`/`ffprobe` across PATH and Windows WinGet caches, validates video/audio streams via `probe_video()`, demuxes lossless `44.1 kHz` stereo PCM WAV (`extract_master_wav()`), remuxes audio-only dubs via byte-exact copy mode (`remux_video_with_audio()`), and provides `patch_torchaudio_soundfile()` to route `torchaudio.load`/`save` through `soundfile` on Windows.

### [`core/audio_separator.py`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/core/audio_separator.py)

- Executes Demucs stem separation (`htdemucs`) with JSON source-signature caching (`stems_signature.json`), separating clean `vocals.wav` from untouched `background.wav` (`drums + bass + other`).
- Applies vocal pre-conditioning (`condition_vocal_stem()`): 4th-order `70 Hz` Butterworth high-pass filter + `noisereduce` stationary noise reduction (with SciPy soft FFT spectral gate fallback).

### [`core/transcriber_translator.py`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/core/transcriber_translator.py)

- Caches `faster-whisper` (`small`/`base`) with Silero VAD and word timestamps.
- Groups micro-pauses (`< 0.45s`) into coherent grammatical [`Utterance`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/core/transcriber_translator.py) objects while preserving genuine scene pauses, repairs stranded determiners/stretched clause heads via `_rebalance_dangling_utterance_boundaries()`, uses `refine_utterance_acoustics()` (`min_pause_s=0.34`) to snap boundaries to true acoustic speech onsets/offsets and split dramatic pauses (`>= 2.7s` utterances), and translates each utterance into Hindi (`hi`) or Bengali (`bn`) with terminal punctuation sync, Hindi register harmonization, and verbosity trimming.

### [`core/voice_profiler.py`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/core/voice_profiler.py)

- Extracts per-utterance $F_0$ pitch (`librosa.pyin`), 20 MFCCs, spectral centroid, active RMS loudness (`target_db`), and arousal/effort labels (`soft/whisper` to `energetic/intense`).
- Optionally clusters multi-actor movie scenes (`multi_speaker="auto"`) via normalized MFCC+pitch cosine distance (`scipy` hierarchical linkage), then writes up to 6 silence-free, fade-trimmed `~8.5s` reference clips (`clip_01..06.wav`), `reference.wav`, Praat vocal tract formants (`F1`–`F4`), jitter/shimmer/HNR, and `voice_profile.json`.

### [`core/voice_synthesizer.py`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/core/voice_synthesizer.py)

- Routes synthesis based on target language & selected mode:
  - **XTTS v2 Path (`hi` default)**: Loads warm cached Coqui XTTS v2, caches multi-clip conditioning `voice_latents.pt`, generates multiple takes per sub-chunk, picks closest MFCC+$F_0$ match, and re-runs once with adapted `speed` (`[0.85, 1.30]`) if duration drifts beyond $\pm 10\%$.
  - **OpenVoice V2 + Dynamic Prosody Path (`bn` default & fast mode)**: Synthesizes native speech via `edge-tts` at cadence-matched rate, converts speaker tone color using cached OpenVoice V2 (`checkpoints_v2/converter`), and maps the original utterance slice's live pitch melody & RMS energy envelope onto the target speech via Praat PSOLA.

### [`core/audio_timeline.py`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/core/audio_timeline.py)

- Places each synthesized line at its exact `utterance.start_s` cue, computes headroom before the next turn to avoid actor overlap (`atempo` clamp only when overflowing), applies gentle $\pm 3\text{ dB}$ STFT spectral timbre EQ (`apply_gentle_timbre_eq()`), matches segment loudness, and writes both `dialogue_aligned_16k.wav` (pure speech for Wav2Lip) and `master_dubbed_audio.wav` (mixed onto untouched `background.wav`), returning merged `speaking_intervals`.

### [`core/lipsync_engine.py`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/core/lipsync_engine.py)

- Streams video frame-by-frame in bounded batches (`chunk_frames=48`) to prevent OOM on 1–5 minute clips and writes directly into an FFmpeg H.264 `CRF 17` + AAC process whose `stderr` writes to `.ffmpeg.log` (preventing Windows pipe-buffer deadlocks).
- Passes non-speaking frames and missing-face frames (cutaways, B-roll) through pixel-exact, uses hybrid MediaPipe `FaceDetection` + stride-calibrated S3FD tracking on CPU (full S3FD on CUDA) with EMA box stabilization, centers the 200ms mel lookup symmetrically around each video frame (`-0.45 * mel_step_size`), runs batched `Wav2Lip` GAN inference + adaptive restoration (ROI-cropped `GFPGAN v1.4` on CUDA / FastV2 Lab color-moment + `1.05px`/`2.15px` lip-focused luminance sharpening & cheek-grain match on CPU), and composites inside a tight sub-nasal mask strictly below MediaPipe Landmark `164` with EMA temporal smoothing and shot-cut state resets.

### [`core/qa_evaluator.py`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/core/qa_evaluator.py)

- Computes post-render diagnostics saved to `qa_report.json`: `voice_preservation` ($F_0$ ratio + MFCC similarity + energy CV), `av_sync` (MAR–RMS zero-lag & peak cross-correlation across sampled frames), `visual_quality` (face detection continuity, landmark flicker velocity, mouth Laplacian sharpness), and weighted `overall` score plus review flags.

---

## UI & Verification Files

### [`templates/index.html`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/templates/index.html)

- Responsive dark studio web interface interacting with `/api/health`, `/api/dub`, `/api/status/{job_id}`, and `/api/video/{job_id}/{kind}`. Renders 7-step progress badges, elapsed timer, live log stream, 4-tile QA scorecard, side-by-side Original vs. Dubbed players, download link, and timestamped speaker-turn translation table.

### [`tests/test_smoke.py`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/tests/test_smoke.py)

- Pytest verification suite (`23` tests) covering config validation, pause-preserving utterance grouping, dangling-determiner & dramatic-pause splitting, Hindi/Bengali verbosity trimming & register harmonization, punctuation-driven prosody contours, DSP conditioning, speaker clustering stability, timeline placement, SelectiveCompositor non-face pixel identity, FFmpeg probe/extract, and FastAPI endpoint contracts.
