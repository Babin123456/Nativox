# Full_Pipeline_Babin — System Architecture

This document describes the end-to-end architecture, audio-visual synchronization model, voice identity preservation design, and memory-bounded streaming pipeline built into **`Full_Pipeline_Babin`** to dub 5-second to 5-minute English movie clips into Hindi (`hi`) and Bengali (`bn`).

---

## 1. End-to-End 7-Stage Pipeline

```mermaid
flowchart TD
    IN["Input Video (MP4 / MOV / MKV)"] --> S1["Stage 1: FFprobe + 44.1 kHz PCM"]
    S1 --> S2["Stage 2: Demucs Stem Separation"]
    S2 -->|"vocals.wav"| COND["70 Hz HPF + Spectral Denoise"]
    S2 -->|"background.wav (BGM & SFX)"| MIX["Stage 5B: Master Mix"]

    S2 -->|"vocals.wav"| S3["Stage 3: Faster-Whisper ASR + Grouping"]
    S3 --> TR["Translation (Hindi / Bengali)"]

    COND --> S4["Stage 4: Speaker Profiling & Clustering"]
    TR --> S4
    S4 -->|"6 clean clips + profile"| S5["Stage 5A: Hybrid Voice Synthesis"]
    TR -->|"Utterance cues"| S5

    S5 -->|"Synthesized lines"| TL["Stage 5B: Cue Placement + EQ + dB Match"]
    TL -->|"dialogue_aligned_16k.wav"| S6["Stage 6: Shot-Safe Wav2Lip + Compositor"]
    TL --> MIX
    MIX -->|"master_dubbed_audio.wav"| S6
    IN -->|"Original frames"| S6

    S6 -->|"Final HD MP4 (H.264 + AAC)"| S7["Stage 7: 4-Axis QA Evaluator"]
    S4 --> S7
    S7 --> OUT["UI Preview, Download & qa_report.json"]
```

---

## 2. Expressive Bilingual Voice Architecture (`core/voice_synthesizer.py`)

A core challenge in English → Hindi/Bengali dubbing is balancing **speaker timbre identity**, **native phonetic articulation**, and **movie emotion/effort**:

```mermaid
flowchart LR
    UTT["Utterance + Speaker Profile"] --> ROUTE{"Mode & Language"}
    ROUTE -->|"hi + auto/xtts"| XTTS["Coqui XTTS v2 Cloner"]
    XTTS -->|"6 clips, N takes"| SCORE["Best Take (MFCC + F0)"]
    SCORE -->|"Speed 0.85x-1.30x"| EQ["Timbre EQ & dB Match"]

    ROUTE -->|"bn or fast/openvoice"| EDGE["Edge Neural TTS (bn-IN / hi-IN)"]
    EDGE -->|"WordBoundary timings"| OV["OpenVoice V2 Converter"]
    OV -->|"Speaker timbre"| PSOLA["Praat PSOLA Prosody Morph"]
    PSOLA --> EQ
```

### Why This Improves Over Every Prior Folder

1. **Fixes `Dubbing_Babin` Single-Clip Weakness**: Instead of one un-denoised 10s crop, [`core/voice_profiler.py`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/core/voice_profiler.py) denoises separated vocals, strips internal silences, and extracts up to 6 clean `6–12s` clips per speaker.
2. **Fixes `LipSync_Babin` Voice Failure**: `LipSync_Babin` used Edge-TTS without OpenVoice weights on disk, silently falling back to Praat pitch shifting alone. [`setup_models.py`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/setup_models.py) installs OpenVoice V2 weights locally inside `models/openvoice/`, enabling genuine speaker conversion for **Bengali (`bn`)** and fast CPU runs, while **Hindi (`hi`)** defaults to Stage-08-grade multi-clip XTTS v2 cloning.
3. **Preserves Effort & Emotion**: Instead of normalizing the entire movie to flat volume, [`core/audio_timeline.py`](file:///d:/Projects/Nativox/Full_Pipeline_Babin/core/audio_timeline.py) matches each utterance against the original line's active loudness (`target_db`), while Praat PSOLA transfers per-utterance pitch rise/fall contours.
4. **No Microservice Loss**: Removes `Dubbing/` Stage 03/04/05b keyword-compression hops so complete conversational meaning translates cleanly within each `[start_s, end_s]` slot.

---

## 3. Memory-Bounded Streaming Lip-Sync for 1–5 Minute Movie Clips (`core/lipsync_engine.py`)

Standard `Wav2Lip/inference.py` loads all full-HD frames into RAM (`9,000` frames at `1080p` ≈ `56 GB` raw BGR) and throws `ValueError('Face not detected!')` on any cutaway or dark frame.

```mermaid
sequenceDiagram
    participant Vid as VideoCapture
    participant Time as SpeechTimeline
    participant S3FD as Face Tracker
    participant W2L as Wav2Lip GAN
    participant GF as ROI Enhance
    participant Comp as Sub-Nasal Comp
    participant Pipe as FFmpeg Pipe

    loop Stream frame_idx = 0..N
        Vid->>Time: Check speaking_intervals
        alt Non-speaking frame
            Vid->>Pipe: Pixel-exact passthrough
        else Speaking batch (48 frames)
            Time->>S3FD: MediaPipe + S3FD tracking
            alt No face / listener shot
                S3FD-->>Comp: Reset EMA smoother
                Vid->>Pipe: Pixel-exact passthrough
            else Active speaker face
                S3FD->>W2L: 96x96 crop + 16-frame mel
                W2L->>GF: GFPGAN (GPU) / Luma Sharpen (CPU)
                GF->>Comp: Mask below Landmark 164
                Comp->>Pipe: Streamed H.264 + AAC output
            end
        end
    end
```

### Visual Guarantee

- **Sub-Nasal Invariance**: `LandmarkMouthMasker` sets mask weights to strictly `0.0` above the subnasal anchor (MediaPipe Landmark `164` + anti-bleed margin), preserving eyes, glasses, forehead, and background pixels untouched.
- **Zero-Lag Audio Lock**: Wav2Lip runs on `dialogue_aligned_16k.wav` (pure dubbed dialogue, digital silence during pauses), never on background music, while FFmpeg muxes `master_dubbed_audio.wav` (dialogue + untouched BGM) into the output MP4.

---

## 4. Quantitative QA Model (`core/qa_evaluator.py`)

Each completed render writes `qa_report.json` combining four normalized `[0.0, 1.0]` metrics:

$$\text{Overall QA} = 0.40 \times S_{\text{voice}} + 0.35 \times S_{\text{sync}} + 0.25 \times S_{\text{visual}}$$

- **$S_{\text{voice}}$**: Median $F_0$ match ratio + MFCC spectral cosine similarity against the source speaker profile + energy variation ($CV$) and voiced speech ratio.
- **$S_{\text{sync}}$**: Normalized zero-lag and peak-window cross-correlation between MediaPipe Mouth Aspect Ratio (MAR) across sampled frames and dubbed dialogue RMS energy.
- **$S_{\text{visual}}$**: Face detection continuity + inverse landmark jitter velocity + Laplacian variance mouth sharpness.

---

## 5. Terminology & Technical Glossary

### Audiovisual Synchronization & QA Metrics

- **A/V Sync (Audio-Visual Synchronization)**: How tightly the dubbed speech audio aligns in time with the on-screen actor's mouth movements. In `core/qa_evaluator.py`, it is scored in `[0.0, 1.0]` by cross-correlating the video's **Mouth Aspect Ratio (MAR)** curve against the dubbed dialogue's **RMS energy envelope** (`dialogue_aligned_16k.wav`).
- **MAR (Mouth Aspect Ratio)**: Vertical lip opening (`|lm[13] - lm[14]|`) divided by horizontal mouth width (`|lm[61] - lm[291]|`) measured from MediaPipe 468-point FaceMesh landmarks.
- **DMAR (Delta Mouth Aspect Ratio)**: Frame-to-frame change in MAR (`|MAR[t] - MAR[t-1]|`). Used by the Active Speaker Detector (ASD) to distinguish genuinely talking faces from silent listeners.
- **ASD (Active Speaker Detection)**: Shot-level visual gate in `core/lipsync_engine.py` (`analyze_active_speaking_shots`) that checks MAR interquartile range (`iqr`), 85th-percentile DMAR (`dmar_p85`), and head yaw (`med_yaw <= 0.78`) so only active on-camera speakers are lip-synced while listeners, cutaways, and B-roll pass through untouched.
- **Zero-Lag Correlation**: Pearson correlation between MAR and dubbed RMS energy at `0` frame offset.
- **Peak Correlation & Peak Lag Samples**: Maximum correlation found within a $\pm 6$-frame search window and the frame offset (`peak_lag_samples`) at which it occurs (`0` = exact lock; negative/positive = audio leading or lagging video by $N$ frames).
- **Active-Silence Separation**: Difference between mean mouth openness during dubbed speech intervals vs. silent intervals, verifying the mouth closes during pauses.
- **Overall QA**: Weighted quality score (`0.40 * Voice + 0.35 * A/V Sync + 0.25 * Visual`) saved in `qa_report.json`.

### Speech, Prosody & Voice Identity Terms

- **$F_0$ (Fundamental Frequency / Pitch)**: Perceived vocal pitch in Hertz (Hz), estimated via `librosa.pyin` (with octave-doubling protection for deep baritone voices down to ~55 Hz).
- **PSOLA (Pitch-Synchronous Overlap-Add)**: Praat signal-processing algorithm used to transfer the original actor's pitch contour and energy envelope onto synthesized Hindi/Bengali speech without changing speaking speed.
- **WordBoundary Alignment**: Millisecond-accurate word timing metadata streamed from Microsoft Edge Neural TTS (`boundary="WordBoundary"`), used to anchor punctuation-driven pauses and pitch/effort contours (questions `?`, exclamations `!`, commas `,`, ellipses `…`, periods `.`/`।`) to exact syllables.
- **MFCC Cosine Similarity**: Spectral timbre similarity between the original speaker's 20 Mel-Frequency Cepstral Coefficients and the dubbed voice (`1.0` = identical vocal tract timbre).
- **Soft-Knee Baritone Floor**: Smooth pitch-floor compression (`max(56.0, ref_med * 0.78)`) that prevents deep male voices from clipping flat at a hard frequency floor.
- **Demucs (`htdemucs`)**: Neural music source separation model that splits `vocals.wav` from untouched `background.wav` (music + SFX).
- **Faster-Whisper**: CTranslate2-accelerated Whisper ASR with Silero VAD and word-level timestamps.
- **Coqui XTTS v2**: Zero-shot multi-clip neural voice cloner used for Hindi (`hi`) synthesis.
- **OpenVoice V2 (`ToneColorConverter`)**: Fast neural timbre converter paired with Edge-TTS for Bengali (`bn`) and fast CPU turns.

### Visual Lip-Sync & Compositing Terms

- **Wav2Lip GAN**: Neural lip-generation model (`96x96` mouth crop + 16-frame mel-spectrogram window) that synthesizes target-language lip motion.
- **Sub-Nasal `SelectiveCompositor` (Landmark 164)**: Feathered alpha-blending compositor that restricts neural edits strictly below MediaPipe Landmark `164` (subnasale), leaving eyes, spectacles, forehead, and background pixels untouched.
- **ROI-Fast GFPGAN v1.4**: Face/mouth restoration model run on CUDA GPUs (with fast YCrCb/Lab luminance sharpening on CPU) to keep synthesized lips crisp.
