# Nativox — Repository Architecture

This document provides the high-level architecture of the **Nativox** repository, covering the flagship standalone 7-stage studio ([`Full_Pipeline_Babin/`](Full_Pipeline_Babin/ARCHITECTURE.md)) alongside the legacy/research modules.

---

## 1. Repository Module Map

```mermaid
flowchart TD
    ROOT["Nativox/"] --> FPB["Full_Pipeline_Babin/ (Flagship 7-Stage Studio)"]
    ROOT --> DBB["Dubbing_Babin/ (Direct Dubbing Studio)"]
    ROOT --> DUB["Dubbing/ (Microservices Stages 00-08)"]
    ROOT --> LSB["LipSync_Babin/ (Autonomous Lip-Sync)"]
    ROOT --> DWL["Dub_with_LipSync/ (Combined Integration)"]
    ROOT --> FE["frontend/ (Standalone UI Assets)"]
    ROOT --> TST["tests/ (Benchmark Clips test1-test26+)"]
```

---

## 2. Flagship Pipeline (`Full_Pipeline_Babin/`)

The production pipeline in [`Full_Pipeline_Babin/`](Full_Pipeline_Babin/ARCHITECTURE.md) runs a 7-stage, single-command workflow (`python app.py` or `python pipeline.py`):

1. **Stage 1 — Media Probe & PCM Extraction** (`core/media_io.py`): FFprobe validation and `44.1 kHz` stereo PCM extraction.
2. **Stage 2 — Stem Separation** (`core/audio_separator.py`): Demucs `htdemucs` splits `vocals.wav` from untouched `background.wav`, followed by `70 Hz` Butterworth HPF and spectral denoising.
3. **Stage 3 — ASR & Translation** (`core/transcriber_translator.py`): Faster-Whisper with Silero VAD and word timestamps, clause/pause grouping, dangling-head rebalancing, Hindi/Bengali translation, `"look for"`/`"find"` disambiguation, and Hindi register harmonization.
4. **Stage 4 — Speaker Profiling & Clustering** (`core/voice_profiler.py`): Extracts per-utterance $F_0$, MFCCs, and effort labels, clusters multi-speaker scenes, and builds up to 6 clean reference clips per speaker.
5. **Stage 5 — Hybrid Synthesis & Timeline Assembly** (`core/voice_synthesizer.py`, `core/audio_timeline.py`):
   - **Hindi (`hi`)**: Coqui XTTS v2 multi-clip cloning with `_apply_tail_energy_floor()` for long-sentence endings.
   - **Bengali (`bn`) & Fast Mode**: Microsoft Edge Neural TTS (`WordBoundary` timings) + OpenVoice V2 `ToneColorConverter` + Praat PSOLA prosody morphing.
   - **Timeline**: Exact cue placement, $\pm 3\text{ dB}$ timbre EQ, and internal-silence splitting (`>= 0.25s` below `-42 dB`) for lip-sync gating.
6. **Stage 6 — Shot-Safe Streaming Lip-Sync** (`core/lipsync_engine.py`): Streams 48-frame batches through `analyze_active_speaking_shots()` (3-frame median MAR smoothing + `osc_hz >= 1.2 Hz` oscillation check), batched `Wav2Lip`, ROI `GFPGAN v1.4` / CPU luminance sharpening, and sub-nasal `SelectiveCompositor` (below Landmark `164`).
7. **Stage 7 — 4-Axis QA Evaluation** (`core/qa_evaluator.py`): Computes `voice_preservation`, `av_sync` (MAR–RMS cross-correlation), `visual_quality`, and weighted `overall` score in `qa_report.json`.

For full diagrams and the technical glossary, see [`Full_Pipeline_Babin/ARCHITECTURE.md`](Full_Pipeline_Babin/ARCHITECTURE.md).
