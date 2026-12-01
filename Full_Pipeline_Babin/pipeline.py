"""
pipeline.py — Standalone End-to-End Orchestrator & CLI for Full_Pipeline_Babin.

Runs the complete 7-stage English -> Hindi/Bengali dubbing + lip-sync pipeline:
  1. Media probe & lossless 44.1 kHz PCM extraction
  2. Demucs neural stem separation (vocals + untouched BGM/SFX)
  3. Faster-Whisper timestamped ASR + duration-aware translation
  4. Multi-clip denoised speaker profiling & optional multi-speaker clustering
  5. Expressive synthesis (XTTS v2 multi-clip for Hindi / Edge-TTS + OpenVoice V2
     + Praat Dynamic Prosody for Bengali/Fast Mode) + exact timeline assembly
  6. Streaming shot-safe Wav2Lip GAN + ROI-fast GFPGAN v1.4 + sub-nasal SelectiveCompositor
  7. Automated 4-axis Audiovisual QA evaluation

Usage:
  python pipeline.py --input movie_clip.mp4 --lang hi --output out_hi.mp4
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Optional

from config import PipelineConfig
from core.audio_separator import separate_audio_stems
from core.audio_timeline import assemble_master_audio
from core.media_io import extract_master_wav, probe_video, remux_video_with_audio
from core.qa_evaluator import evaluate_output
from core.transcriber_translator import (
    group_utterances,
    mark_foreign_passthrough_utterances,
    refine_utterance_acoustics,
    release_whisper_cache,
    transcribe_vocals,
    translate_utterances,
)
from core.voice_profiler import profile_speakers
from core.voice_synthesizer import release_tts_caches, synthesize_all_utterances

ProgressCallback = Callable[[int, int, str], None]  # (step_num, percent, log_msg)


def _emit(cb: Optional[ProgressCallback], step: int, pct: int, msg: str) -> None:
    print(msg, flush=True)
    if cb is not None:
        cb(step, pct, msg)


def run_pipeline(
    cfg: PipelineConfig,
    progress_cb: Optional[ProgressCallback] = None,
) -> dict[str, Any]:
    """Execute the complete standalone dubbing + lip-sync workflow."""
    t0 = time.time()
    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    cfg.output_video.parent.mkdir(parents=True, exist_ok=True)

    # ── Stage 1: Probe & Audio Extraction ────────────────────────────────────
    _emit(progress_cb, 1, 6, f"[Stage 1/7] Probing media: {cfg.input_video.name}")
    meta = probe_video(cfg.input_video)
    duration = float(meta["duration"])
    _emit(
        progress_cb,
        1,
        10,
        f"[Stage 1/7] {meta['width']}x{meta['height']} @ {meta['fps']} fps, {duration:.2f}s ({meta['size_mb']} MB)",
    )
    if cfg.dry_run:
        return {"status": "dry_run", "meta": meta}

    if not meta["has_audio"]:
        raise RuntimeError("Input video has no audio track to dub.")

    master_src_wav = extract_master_wav(cfg.input_video, cfg.work_dir / "source_44k.wav", sr=44100, channels=2)

    # ── Stage 2: Demucs Stem Separation & Vocal Conditioning ─────────────────
    _emit(progress_cb, 2, 18, f"[Stage 2/7] Isolating clean dialogue & untouched BGM via Demucs ({cfg.demucs_model})...")
    vocals_wav, bg_wav = separate_audio_stems(
        source_wav=master_src_wav,
        work_dir=cfg.work_dir,
        model_name=cfg.demucs_model,
        preserve_bgm=cfg.preserve_bgm,
    )
    from core.audio_separator import condition_vocal_stem

    conditioned_vocals_wav = cfg.work_dir / "vocals_conditioned.wav"
    condition_vocal_stem(
        vocals_wav=vocals_wav,
        clean_out_wav=conditioned_vocals_wav,
        target_sr=22050,
        use_denoise=True,
        denoise_strength=0.25,
    )
    asr_vocals_wav = cfg.work_dir / "vocals_asr_16k.wav"
    condition_vocal_stem(
        vocals_wav=vocals_wav,
        clean_out_wav=asr_vocals_wav,
        target_sr=16000,
        use_denoise=True,
        denoise_strength=0.30,
    )

    # ── Stage 3: Timestamped ASR & Duration-Aware Translation ────────────────
    _emit(progress_cb, 3, 30, f"[Stage 3/7] Running Faster-Whisper ({cfg.whisper_model}) on conditioned vocals...")
    raw_segs, detected_src, lang_conf = transcribe_vocals(
        vocals_wav=asr_vocals_wav,
        source_lang=cfg.source_lang,
        model_size=cfg.whisper_model,
    )
    utterances = group_utterances(raw_segs)
    utterances = refine_utterance_acoustics(utterances, conditioned_vocals_wav)
    if not utterances:
        release_whisper_cache()
        _emit(progress_cb, 7, 100, "[Notice] No spoken dialogue detected; preserving original clip untouched.")
        shutil.copy2(str(cfg.input_video), str(cfg.output_video))
        return {"status": "completed", "output_video": str(cfg.output_video), "utterances": [], "qa": {}}

    main_src = detected_src if cfg.source_lang == "auto" else cfg.source_lang
    utterances = mark_foreign_passthrough_utterances(
        utterances=utterances,
        vocals_16k_wav=asr_vocals_wav,
        main_lang=main_src,
        target_lang=cfg.target_lang,
        model_size=cfg.whisper_model,
    )
    release_whisper_cache()

    # ── Stage 4 (before Translation): Multi-Clip Speaker Profiling & Gender Detection ─
    _emit(progress_cb, 4, 42, f"[Stage 4/7] Profiling speakers & acoustic effort (mode={cfg.multi_speaker})...")
    profiles, utterances = profile_speakers(
        vocals_wav=vocals_wav,
        utterances=utterances,
        work_dir=cfg.work_dir,
        multi_speaker=cfg.multi_speaker,
        preconditioned_vocals_wav=conditioned_vocals_wav,
    )
    _emit(
        progress_cb,
        4,
        48,
        f"[Stage 4/7] Detected {len(profiles)} speaker profile(s): "
        + ", ".join(f"{k}={v.gender}@{v.f0_median_hz}Hz" for k, v in profiles.items()),
    )

    # ── Stage 3B: Speaker/Addressee-Gender-Aware Natural Translation ─────────
    _emit(
        progress_cb,
        3,
        54,
        f"[Stage 3/7] Translating {len(utterances)} utterances from '{detected_src}' -> '{cfg.target_lang}' (style={cfg.dubbing_style})...",
    )
    speaker_genders = {sid: prof.gender for sid, prof in profiles.items()}
    utterances = translate_utterances(
        utterances=utterances,
        source_lang=main_src,
        target_lang=cfg.target_lang,
        work_dir=cfg.work_dir,
        dubbing_style=cfg.dubbing_style,
        speaker_genders=speaker_genders,
    )
    (cfg.work_dir / "utterances.json").write_text(
        json.dumps([asdict(u) for u in utterances], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # ── Stage 5: Expressive Voice Cloning & Timeline Assembly ────────────────
    _emit(
        progress_cb,
        5,
        64,
        f"[Stage 5/7] Synthesizing expressive dubbed dialogue (voice_mode={cfg.voice_mode}, lang={cfg.target_lang})...",
    )
    synthesized = synthesize_all_utterances(
        utterances=utterances,
        profiles=profiles,
        conditioned_vocals_wav=conditioned_vocals_wav,
        target_lang=cfg.target_lang,
        voice_mode=cfg.voice_mode,
        work_dir=cfg.work_dir,
        xtts_candidates=cfg.xtts_candidates,
        xtts_temperature=cfg.xtts_temperature,
    )

    _emit(progress_cb, 5, 74, "[Stage 5/7] Placing segments at exact video cues, matching timbre EQ & mixing BGM...")
    dialogue_16k_wav, master_dubbed_wav, speaking_intervals = assemble_master_audio(
        synthesized=synthesized,
        profiles=profiles,
        background_wav=bg_wav,
        video_duration=duration,
        work_dir=cfg.work_dir,
        original_vocals_wav=vocals_wav,
        original_source_wav=master_src_wav,
    )

    # ── Stage 6: Streaming Lip-Sync + ROI-Fast GFPGAN / Adaptive Crispness + Sub-Nasal Compositor ─
    release_tts_caches()
    lipsync_stats: dict[str, Any] = {"lipsynced_frames": 0}
    if cfg.lipsync_enabled:
        eff_enhance = cfg.enhance_mode if cfg.enhance_face else "off"
        _emit(
            progress_cb,
            6,
            82,
            f"[Stage 6/7] Rendering shot-safe Wav2Lip (enhance={eff_enhance})...",
        )
        from core.lipsync_engine import render_lipsync_video
        from core.transcriber_translator import detect_preserved_word_intervals

        preserved_word_ivs = detect_preserved_word_intervals(
            utterances=utterances,
            target_lang=cfg.target_lang,
            dialogue_16k_wav=dialogue_16k_wav,
        )
        if preserved_word_ivs:
            print(f"[LipSync] Preserving original camera lips on identical spoken phrase(s): {preserved_word_ivs}")

        lipsync_stats = render_lipsync_video(
            input_video=cfg.input_video,
            dialogue_16k_wav=dialogue_16k_wav,
            master_audio_wav=master_dubbed_wav,
            output_video=cfg.output_video,
            speaking_intervals=speaking_intervals,
            preserved_word_intervals=preserved_word_ivs,
            enhance_face=cfg.enhance_face,
            enhance_mode=eff_enhance,
            resize_factor=cfg.resize_factor,
            chunk_frames=cfg.chunk_frames,
            smooth_alpha=cfg.smooth_mask_alpha,
            progress_cb=lambda m: _emit(progress_cb, 6, 90, f"  {m}"),
        )
        _emit(progress_cb, 6, 94, f"[Stage 6/7] Visual render complete: {lipsync_stats}")
    else:
        _emit(progress_cb, 6, 90, "[Stage 6/7] Audio-only dub selected; remuxing pristine video with dubbed audio...")
        remux_video_with_audio(cfg.input_video, master_dubbed_wav, cfg.output_video, duration=duration)

    # ── Stage 7: Audiovisual QA Evaluation ───────────────────────────────────
    qa_report: dict[str, Any] = {}
    if cfg.run_qa:
        _emit(progress_cb, 7, 96, "[Stage 7/7] Evaluating Voice Preservation, A/V Sync Lag & Visual Crispness...")
        qa_report = evaluate_output(
            dubbed_video=cfg.output_video,
            dialogue_16k_wav=dialogue_16k_wav,
            profiles=profiles,
            utterances=utterances,
            speaking_intervals=speaking_intervals,
            lipsync_stats=lipsync_stats,
            work_dir=cfg.work_dir,
            target_lang=cfg.target_lang,
        )

    elapsed = round(time.time() - t0, 1)
    _emit(progress_cb, 7, 100, f"[DONE] Completed in {elapsed:.1f}s -> {cfg.output_video}")

    return {
        "status": "completed",
        "elapsed_sec": elapsed,
        "output_video": str(cfg.output_video),
        "master_audio": str(master_dubbed_wav),
        "detected_source_lang": detected_src,
        "source_lang_conf": round(lang_conf, 3),
        "speaker_profiles": {
            k: {
                "gender": v.gender,
                "f0_median_hz": v.f0_median_hz,
                "f0_std_semitones": v.f0_std_semitones,
                "clips": len(v.clip_paths),
            }
            for k, v in profiles.items()
        },
        "utterances": [asdict(u) for u in utterances],
        "speaking_intervals": speaking_intervals,
        "lipsync_stats": lipsync_stats,
        "qa": qa_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Full_Pipeline_Babin — Standalone English -> Hindi/Bengali Dubbing + Lip-Sync"
    )
    parser.add_argument("--input", "-i", required=True, type=Path, help="Input English video (.mp4/.mov/.mkv)")
    parser.add_argument("--source-lang", default="en", help="Source audio language code ('en' or 'auto')")
    parser.add_argument(
        "--style",
        default="natural",
        choices=["natural", "formal"],
        help="Dubbing translation style: natural (movie Hinglish/Banglish) or formal",
    )
    parser.add_argument("--lang", "-l", default="hi", choices=["hi", "bn"], help="Target language: hi or bn")
    parser.add_argument("--output", "-o", default=None, type=Path, help="Output dubbed MP4 path")
    parser.add_argument("--work-dir", default=None, type=Path, help="Working directory for intermediate artifacts")
    parser.add_argument(
        "--voice-mode",
        default="auto",
        choices=["auto", "xtts", "openvoice", "fast"],
        help="Voice engine (auto=XTTS for Hindi / OpenVoice V2 for Bengali)",
    )
    parser.add_argument(
        "--multi-speaker",
        default="auto",
        choices=["auto", "single"],
        help="Speaker detection mode for 1-5 min movie clips",
    )
    parser.add_argument("--whisper-model", default="small", choices=["tiny", "base", "small", "medium"])
    parser.add_argument("--no-lipsync", action="store_true", help="Skip Wav2Lip visual synthesis (audio dub only)")
    parser.add_argument("--no-enhance", action="store_true", help="Skip mouth enhancement completely")
    parser.add_argument(
        "--enhance-mode",
        default="auto",
        choices=["auto", "fast", "gfpgan", "off"],
        help="Mouth enhancement (auto=GFPGAN on GPU / fast luma-sharpen on CPU)",
    )
    parser.add_argument("--no-bgm", action="store_true", help="Do not separate/remix background music")
    parser.add_argument("--no-qa", action="store_true", help="Skip final QA scorecard")
    parser.add_argument("--dry-run", action="store_true", help="Probe input video only")
    args = parser.parse_args()

    cfg = PipelineConfig(
        input_video=args.input,
        target_lang=args.lang,
        source_lang=args.source_lang,
        dubbing_style=args.style,
        output_video=args.output,
        work_dir=args.work_dir,
        voice_mode=args.voice_mode,
        multi_speaker=args.multi_speaker,
        whisper_model=args.whisper_model,
        lipsync_enabled=not args.no_lipsync,
        enhance_face=not args.no_enhance,
        enhance_mode="off" if args.no_enhance else args.enhance_mode,
        resize_factor=0,
        preserve_bgm=not args.no_bgm,
        run_qa=not args.no_qa,
        dry_run=args.dry_run,
    )
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
