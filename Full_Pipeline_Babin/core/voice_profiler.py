"""
voice_profiler.py — Multi-Clip Speaker Profiler & Movie-Scene Speaker Clustering.

Fixes Dubbing_Babin's single-dirty-clip limitation by:
  1. Conditioning separated vocals (70 Hz high-pass + noise reduction).
  2. Measuring per-utterance acoustic effort, loudness (dB), F0 (Hz), and spectral
     timbre so dubbed segments match whispering, calm speech, or shouting dynamically.
  3. Optionally clustering distinct speakers across a 1-5 minute movie clip into
     separate speaker IDs (SPEAKER_00, SPEAKER_01, ...), building up to 6 clean,
     silence-trimmed 6-12s reference clips per speaker.
"""
from __future__ import annotations

import glob
import importlib
import json
import math
import os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Optional

import librosa
import numpy as np
import soundfile as sf

from core.audio_separator import condition_vocal_stem
from core.transcriber_translator import Utterance

PROFILE_SR = 22050
CLIP_TARGET_SEC = 8.5
MAX_REF_CLIPS = 6
REF_MAX_SEC = 30.0


@dataclass
class SpeakerVoiceProfile:
    """Acoustic fingerprint and clean cloning assets for one speaker."""

    speaker_id: str
    gender: str
    f0_median_hz: float
    f0_std_semitones: float
    speech_loudness_db: float
    spectral_centroid_hz: float
    mfcc_mean: list[float]
    clips_dir: Path
    reference_wav: Path
    clip_paths: list[Path]
    praat_metrics: dict[str, Any]


def estimate_pitch_stats(
    y: np.ndarray,
    sr: int,
    fmin: float = 60.0,
    fmax: float = 480.0,
    prior_f0_hz: Optional[float] = None,
) -> tuple[float, float, float]:
    """
    Estimate active-speech (f0_median_hz, f0_std_semitones, voiced_ratio) using
    peak-normalized Parselmouth autocorrelation pitch (octave_cost=0.04) with
    prior-bounded harmonic guard and librosa.pyin fallback.
    """
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if y.size < int(0.15 * sr) or peak < 1e-5:
        return 0.0, 2.0, 0.0

    y_norm = (y / peak).astype(np.float64)
    eff_fmax = float(fmax)
    if prior_f0_hz is not None and prior_f0_hz > 50.0:
        eff_fmax = min(eff_fmax, max(250.0, float(prior_f0_hz) * 2.3))

    voiced = np.empty(0, dtype=float)
    voiced_ratio = 0.0
    try:
        import parselmouth

        snd = parselmouth.Sound(y_norm, sampling_frequency=float(sr))
        pitch = snd.to_pitch_ac(
            pitch_floor=float(fmin),
            pitch_ceiling=eff_fmax,
            octave_cost=0.04,
            voiced_unvoiced_cost=0.14,
        )
        f0_all = pitch.selected_array["frequency"]
        voiced = f0_all[f0_all > 0]
        voiced_ratio = float(np.mean(f0_all > 0)) if f0_all.size else 0.0
    except Exception:
        f0, vmask, _ = librosa.pyin(
            y_norm.astype(np.float32),
            fmin=float(fmin),
            fmax=eff_fmax,
            sr=sr,
            frame_length=min(2048, len(y_norm)),
            hop_length=256,
        )
        voiced = f0[~np.isnan(f0)]
        voiced_ratio = float(np.mean(vmask)) if vmask is not None and vmask.size else 0.0

    if voiced.size < 4:
        return 0.0, 2.0, voiced_ratio

    med = float(np.median(voiced))
    std_semi = float(np.std(12.0 * np.log2(np.maximum(voiced, 1e-6) / max(med, 1e-6))))
    return med, std_semi, voiced_ratio


def active_db_mean(y: np.ndarray) -> float:
    """Mean RMS loudness (dB) across active speech frames only, ignoring silences."""
    if len(y) < 512:
        return -24.0
    rms = librosa.feature.rms(y=y, frame_length=min(2048, len(y)), hop_length=256)[0]
    db = librosa.amplitude_to_db(rms + 1e-9, ref=1.0)
    active = db[db > np.percentile(db, 95) - 25.0]
    return float(np.mean(active)) if active.size else float(np.mean(db))


def _fade_edges(y: np.ndarray, sr: int, ms: int = 10) -> np.ndarray:
    n = int(sr * ms / 1000)
    if len(y) > 2 * n:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        y = y.copy()
        y[:n] *= ramp
        y[-n:] *= ramp[::-1]
    return y


def _extract_praat_quality(wav_path: Path) -> dict[str, Any]:
    """Extract F1-F4 vocal tract formants, jitter, shimmer, and HNR using Praat."""
    try:
        import parselmouth
        call = importlib.import_module("parselmouth.praat").call

        snd = parselmouth.Sound(str(wav_path))
        if snd.n_channels > 1:
            snd = snd.convert_to_mono()
        pitch = snd.to_pitch(pitch_floor=65.0, pitch_ceiling=500.0)
        pp = call([snd, pitch], "To PointProcess (cc)")
        harm = snd.to_harmonicity()
        formant = snd.to_formant_burg(max_number_of_formants=5, maximum_formant=5500.0)

        times = pitch.xs()
        f0_vals = pitch.selected_array["frequency"]
        voiced_t = times[f0_vals > 0]
        formant_medians: dict[str, Optional[float]] = {}
        for idx in range(1, 5):
            vals = [formant.get_value_at_time(idx, float(t)) for t in voiced_t[::4]]
            arr = np.array([v for v in vals if v is not None and not math.isnan(v)])
            formant_medians[f"F{idx}_hz"] = round(float(np.median(arr)), 1) if arr.size else None

        jitter = float(call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3))
        shimmer = float(call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
        hnr = float(call(harm, "Get mean", 0, 0))
        return {
            "available": True,
            "jitter_local": None if math.isnan(jitter) else round(jitter, 5),
            "shimmer_local": None if math.isnan(shimmer) else round(shimmer, 5),
            "hnr_db": None if math.isnan(hnr) else round(hnr, 2),
            "formants": formant_medians,
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def _compute_utterance_acoustics(y_seg: np.ndarray, sr: int) -> dict[str, Any]:
    """Compute F0, MFCC, spectral centroid, loudness, and effort heuristics for one utterance."""
    db = active_db_mean(y_seg)
    mfcc = np.mean(librosa.feature.mfcc(y=y_seg, sr=sr, n_mfcc=20), axis=1)
    cent = float(np.mean(librosa.feature.spectral_centroid(y=y_seg, sr=sr)))

    f0_med, f0_std_semi, _ = estimate_pitch_stats(y_seg, sr, fmin=60.0, fmax=480.0)
    if f0_med <= 0.0:
        f0_med = 145.0
        f0_std_semi = 2.0

    rms = librosa.feature.rms(y=y_seg, frame_length=min(2048, len(y_seg)), hop_length=256)[0]
    rms_db = librosa.amplitude_to_db(rms + 1e-9, ref=1.0)
    dyn_db = float(np.percentile(rms_db, 95) - np.percentile(rms_db, 5)) if rms_db.size else 12.0
    arousal = min(1.5, (f0_std_semi / 4.0) * 0.5 + (dyn_db / 35.0) * 0.5)
    if db < -30.0:
        effort = "soft/whisper"
    elif arousal < 0.45:
        effort = "calm"
    elif arousal < 0.85:
        effort = "conversational"
    else:
        effort = "energetic/intense"

    return {
        "db": db,
        "f0_med": f0_med,
        "f0_std_semi": f0_std_semi,
        "centroid": cent,
        "mfcc": mfcc,
        "effort": effort,
        "arousal": round(arousal, 3),
    }


def _cluster_speakers_if_distinct(
    features: list[dict[str, Any]],
    durations: list[float],
    multi_speaker_mode: str = "auto",
) -> list[str]:
    """
    Cluster utterances into speaker IDs ONLY when distinct bimodal acoustic signatures
    exist (preventing false splitting of a single expressive actor while separating
    multi-actor dialogue even in snappy < 5s movie exchanges).
    """
    n = len(features)
    if n == 0:
        return []
    if multi_speaker_mode == "single" or n < 2 or sum(durations) < 1.2:
        return ["SPEAKER_00"] * n

    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    se_list = [f.get("se") for f in features]
    has_full_se = all(
        s is not None and isinstance(s, np.ndarray) and float(np.linalg.norm(s)) > 1e-6
        for s in se_list
    )
    if has_full_se:
        se_mat = np.stack([s / (np.linalg.norm(s) + 1e-8) for s in se_list])
        cos_sim = np.clip(se_mat @ se_mat.T, -1.0, 1.0)
        dist_se = np.clip(1.0 - cos_sim, 0.0, 2.0)
        np.fill_diagonal(dist_se, 0.0)
        thresh = 0.58 if multi_speaker_mode == "force" else 0.64
        proto_min_dist = 0.22 if multi_speaker_mode == "force" else 0.34
        try:
            Z = linkage(squareform(dist_se, checks=False), method="average")
            labels = fcluster(Z, t=thresh, criterion="distance")
            unique_lbls, counts = np.unique(labels, return_counts=True)
            valid = []
            for lbl, cnt in zip(unique_lbls, counts):
                lbl_durs = sum(durations[i] for i in range(n) if labels[i] == lbl)
                if cnt >= 2 and lbl_durs >= 0.85:
                    valid.append(lbl)
                elif cnt == 1 and lbl_durs >= 1.25:
                    # Only promote a singleton line into a separate speaker if its F0 clearly diverges (>=4 st)
                    # or multi_speaker_mode='force'; otherwise whispered lines stay with the actor's cluster.
                    other_f0 = [features[i]["f0_med"] for i in range(n) if labels[i] != lbl and features[i]["f0_med"] > 40.0]
                    this_f0 = next((features[i]["f0_med"] for i in range(n) if labels[i] == lbl), 0.0)
                    f0_sep = abs(12.0 * math.log2(max(this_f0, 40.0) / max(float(np.median(other_f0)), 40.0))) if (other_f0 and this_f0 > 40.0) else 0.0
                    if multi_speaker_mode == "force" or f0_sep >= 4.0:
                        valid.append(lbl)
            if len(valid) >= 2:
                protos: dict[int, np.ndarray] = {}
                for lbl in valid:
                    p_vec = np.mean([se_mat[i] for i in range(n) if labels[i] == lbl], axis=0)
                    protos[lbl] = p_vec / (np.linalg.norm(p_vec) + 1e-8)
                v_list = list(valid)
                min_proto = min(
                    1.0 - float(np.clip(np.dot(protos[v_list[a]], protos[v_list[b]]), -1.0, 1.0))
                    for a in range(len(v_list))
                    for b in range(a + 1, len(v_list))
                )
                if min_proto >= proto_min_dist:
                    ordered = sorted(
                        valid[:8],
                        key=lambda lbl: next(i for i in range(n) if labels[i] == lbl),
                    )
                    mapping = {lbl: f"SPEAKER_{idx:02d}" for idx, lbl in enumerate(ordered)}
                    out: list[str] = []
                    for i, lbl in enumerate(labels):
                        if lbl in mapping:
                            out.append(mapping[lbl])
                        else:
                            best_lbl = max(ordered, key=lambda vl: float(np.dot(se_mat[i], protos[vl])))
                            out.append(mapping[best_lbl])
                    return out
        except Exception:
            pass
        return ["SPEAKER_00"] * n

    f0s = np.array([max(f["f0_med"], 50.0) for f in features], dtype=float)
    f0_range_semi = float((np.max(np.log2(f0s)) - np.min(np.log2(f0s))) * 12.0) if n >= 2 else 0.0
    if (n < 4 or sum(durations) < 10.0) and f0_range_semi < 6.5:
        return ["SPEAKER_00"] * n

    # Build L2-normalized embedding: [normalized MFCC 1:13, semitone pitch cue]
    embs = []
    for feat in features:
        v = feat["mfcc"][1:13].copy()
        v_norm = v / (np.linalg.norm(v) + 1e-8)
        pitch_feat = math.log2(max(feat["f0_med"], 50.0) / 150.0)
        embs.append(np.concatenate([v_norm, [pitch_feat * 0.65]]))
    E = np.vstack(embs)

    # Pairwise cosine distance
    norms = np.linalg.norm(E, axis=1, keepdims=True) + 1e-8
    En = E / norms
    sim_mat = En @ En.T
    dist_mat = 1.0 - sim_mat

    try:
        condensed = squareform(np.clip(dist_mat, 0.0, 2.0), checks=False)
        Z = linkage(condensed, method="average")
        thresh = 0.22 if multi_speaker_mode == "force" else 0.28
        labels = fcluster(Z, t=thresh, criterion="distance")

        unique_lbls, counts = np.unique(labels, return_counts=True)
        valid = [
            lbl for lbl, cnt in zip(unique_lbls, counts)
            if cnt >= 2 and sum(durations[i] for i in range(n) if labels[i] == lbl) >= 0.9
        ]
        if len(valid) <= 1 or (f0_range_semi < 5.0 and multi_speaker_mode != "force"):
            return ["SPEAKER_00"] * n

        valid.sort(key=lambda l: next(i for i in range(n) if labels[i] == l))
        valid = valid[:4]
        mapping = {lbl: f"SPEAKER_{idx:02d}" for idx, lbl in enumerate(valid)}
        primary_lbl = valid[0]
        return [mapping.get(l, mapping[primary_lbl]) for l in labels]
    except Exception:
        return ["SPEAKER_00"] * n


def _build_clean_clips_from_signal(
    y: np.ndarray,
    sr: int,
    segments_for_speaker: list[tuple[float, float]],
    clips_dir: Path,
    ref_path: Path,
) -> tuple[list[Path], Path]:
    """Assemble up to MAX_REF_CLIPS clean 6-12s clips + 30s combined reference WAV."""
    clips_dir.mkdir(parents=True, exist_ok=True)
    for old in glob.glob(str(clips_dir / "clip_*.wav")):
        try:
            os.remove(old)
        except Exception:
            pass

    pad = int(0.06 * sr)
    gap = np.zeros(int(0.15 * sr), dtype=np.float32)

    raw_pieces: list[np.ndarray] = []
    for s_sec, e_sec in segments_for_speaker:
        s_i = max(0, int(s_sec * sr) - pad)
        e_i = min(len(y), int(e_sec * sr) + pad)
        if e_i - s_i < int(0.25 * sr):
            continue
        seg_y = y[s_i:e_i]
        # Strip dead silence frames inside long utterance
        intervals = librosa.effects.split(seg_y, top_db=32, frame_length=2048, hop_length=256)
        for iv_s, iv_e in intervals:
            if (iv_e - iv_s) / sr >= 0.20:
                raw_pieces.append(seg_y[iv_s:iv_e])

    if not raw_pieces:
        raw_pieces = [y[: min(len(y), int(REF_MAX_SEC * sr))]]

    # Group clean active speech chunks into ~8.5s clips
    clips: list[np.ndarray] = []
    cur: list[np.ndarray] = []
    cur_sec = 0.0
    for p in raw_pieces:
        cur.append(p)
        cur_sec += len(p) / sr
        if cur_sec >= CLIP_TARGET_SEC:
            combined = []
            for item in cur:
                combined.extend([item, gap])
            clips.append(np.concatenate(combined[:-1]))
            cur, cur_sec = [], 0.0
    if cur and (cur_sec >= 2.0 or not clips):
        combined = []
        for item in cur:
            combined.extend([item, gap])
        clips.append(np.concatenate(combined[:-1]))

    # Keep top MAX_REF_CLIPS clearest (highest active loudness) in original chronological order
    scored_idx = sorted(range(len(clips)), key=lambda i: active_db_mean(clips[i]), reverse=True)
    keep_idx = sorted(scored_idx[:MAX_REF_CLIPS])

    clip_paths: list[Path] = []
    chosen: list[np.ndarray] = []
    for out_i, c_idx in enumerate(keep_idx, 1):
        c = clips[c_idx]
        c = _fade_edges((c / (np.max(np.abs(c)) or 1.0) * 0.95).astype(np.float32), sr)
        cp = clips_dir / f"clip_{out_i:02d}.wav"
        sf.write(str(cp), c, sr)
        clip_paths.append(cp)
        chosen.append(c)

    ref_gap = np.zeros(int(0.25 * sr), dtype=np.float32)
    ref_parts: list[np.ndarray] = []
    total_sec = 0.0
    for c in chosen:
        if total_sec >= REF_MAX_SEC:
            break
        ref_parts.extend([c, ref_gap])
        total_sec += len(c) / sr + 0.25

    ref_wave = np.concatenate(ref_parts[:-1])[: int(REF_MAX_SEC * sr)]
    while len(ref_wave) < int(3.2 * sr) and len(ref_wave) > 0:
        ref_wave = np.concatenate([ref_wave, ref_gap, ref_wave])[: int(REF_MAX_SEC * sr)]
    sf.write(str(ref_path), ref_wave, sr)
    return clip_paths, ref_path


def profile_speakers(
    vocals_wav: Path,
    utterances: list[Utterance],
    work_dir: Path,
    multi_speaker: str = "auto",
    preconditioned_vocals_wav: Optional[Path] = None,
) -> tuple[dict[str, SpeakerVoiceProfile], list[Utterance]]:
    """
    Clean separated vocals, annotate each utterance with acoustic effort & pitch/loudness
    targets, cluster speakers when distinct, and extract up to 6 clean clips per speaker.
    """
    clean_vocals_wav = work_dir / "vocals_conditioned.wav"
    if preconditioned_vocals_wav is not None and Path(preconditioned_vocals_wav).is_file():
        y_clean, sr = librosa.load(str(preconditioned_vocals_wav), sr=PROFILE_SR, mono=True)
        denoised = True
    else:
        y_clean, sr, denoised = condition_vocal_stem(
            vocals_wav=vocals_wav,
            clean_out_wav=clean_vocals_wav,
            target_sr=PROFILE_SR,
            use_denoise=True,
        )

    # Also measure UN-NORMALIZED original vocal loudness for realistic speech-to-BGM balance
    y_unnorm, orig_sr = sf.read(str(vocals_wav), dtype="float32", always_2d=True)
    y_unnorm_mono = librosa.resample(y_unnorm.mean(axis=1), orig_sr=orig_sr, target_sr=sr)

    conv_ov = None
    if multi_speaker != "single" and len(utterances) >= 2:
        try:
            from core.voice_synthesizer import _load_openvoice_converter

            conv_ov = _load_openvoice_converter()
        except Exception:
            conv_ov = None

    utt_features: list[dict[str, Any]] = []
    utt_durations: list[float] = []
    diar_dir = work_dir / "_diar_tmp"
    try:
        if conv_ov is not None:
            diar_dir.mkdir(parents=True, exist_ok=True)
        for idx_u, utt in enumerate(utterances):
            s_i = max(0, int(utt.start_s * sr))
            e_i = min(len(y_clean), int(utt.end_s * sr))
            seg = y_clean[s_i:e_i]
            seg_unnorm = y_unnorm_mono[s_i:e_i] if e_i <= len(y_unnorm_mono) else seg
            if len(seg) < int(0.30 * sr):
                feat = _compute_utterance_acoustics(y_clean[: min(len(y_clean), sr * 3)], sr)
                real_db = active_db_mean(y_unnorm_mono[: min(len(y_unnorm_mono), sr * 3)])
            else:
                feat = _compute_utterance_acoustics(seg, sr)
                real_db = active_db_mean(seg_unnorm)

            if conv_ov is not None and len(seg) >= int(0.30 * sr) and len(utterances) <= 180:
                tmp_w = diar_dir / f"u_{idx_u:03d}.wav"
                try:
                    seg_pk = float(np.max(np.abs(seg))) + 1e-8
                    sf.write(str(tmp_w), (seg / seg_pk * 0.85).astype(np.float32), sr)
                    se_t = conv_ov.extract_se(str(tmp_w))
                    se_np = se_t.detach().cpu().numpy().reshape(-1).astype(np.float32)
                    se_norm = float(np.linalg.norm(se_np))
                    if se_norm > 1e-6:
                        feat["se"] = se_np / se_norm
                except Exception:
                    pass
                finally:
                    tmp_w.unlink(missing_ok=True)

            utt.target_db = round(real_db, 2)
            utt.target_f0_hz = round(float(feat["f0_med"]), 1)
            utt.effort_label = str(feat["effort"])
            utt.emotion_arousal = float(feat["arousal"])

            utt_features.append(feat)
            utt_durations.append(utt.duration_s)
    finally:
        if diar_dir.exists():
            try:
                for p in diar_dir.glob("*"):
                    p.unlink(missing_ok=True)
                diar_dir.rmdir()
            except Exception:
                pass

    spk_ids = _cluster_speakers_if_distinct(utt_features, utt_durations, multi_speaker_mode=multi_speaker)
    for utt, sid in zip(utterances, spk_ids):
        utt.speaker_id = sid

    unique_speakers = sorted(set(spk_ids)) if spk_ids else ["SPEAKER_00"]
    profiles: dict[str, SpeakerVoiceProfile] = {}

    for sid in unique_speakers:
        spk_dir = work_dir / "speakers" / sid
        clips_dir = spk_dir / "clips"
        ref_wav = spk_dir / "reference.wav"

        spk_utts = [u for u in utterances if u.speaker_id == sid]
        dub_utts = [u for u in spk_utts if not getattr(u, "preserve_original", False)]
        ref_utts = dub_utts or spk_utts
        spans = [(u.start_s, u.end_s) for u in ref_utts] if ref_utts else [(0.0, len(y_clean) / sr)]
        clip_paths, ref_path = _build_clean_clips_from_signal(y_clean, sr, spans, clips_dir, ref_wav)

        # Aggregate speaker-level acoustics from clean conditioned clips
        ref_y, _ = librosa.load(str(ref_path), sr=sr, mono=True)
        agg = _compute_utterance_acoustics(ref_y, sr)
        f0_med = float(agg["f0_med"])
        utt_f0s = [u.target_f0_hz for u in spk_utts if u.target_f0_hz]
        min_utt_f0 = min(utt_f0s) if utt_f0s else f0_med
        gender = "female" if (f0_med >= 178.0 or (f0_med > 165.0 and min_utt_f0 >= 158.0)) else "male"
        praat_info = _extract_praat_quality(ref_path)

        # Re-anchor any short/noisy outlier utterances against the verified speaker fundamental
        if f0_med > 0.0:
            for u in spk_utts:
                if u.target_f0_hz and abs(math.log2(max(u.target_f0_hz, 40.0) / max(f0_med, 40.0))) > 0.45:
                    s_i = max(0, int(u.start_s * sr))
                    e_i = min(len(y_clean), int(u.end_s * sr))
                    re_f0, _, _ = estimate_pitch_stats(
                        y_clean[s_i:e_i], sr, fmin=55.0, fmax=480.0, prior_f0_hz=f0_med
                    )
                    base_u = re_f0 if re_f0 > 0.0 else f0_med
                    u.target_f0_hz = round(float(np.clip(base_u, f0_med * 0.78, f0_med * 1.28)), 1)

        # Unnormalized active loudness in original mix
        real_dbs = [u.target_db for u in spk_utts if u.target_db is not None]
        mean_real_db = float(np.median(real_dbs)) if real_dbs else active_db_mean(y_unnorm_mono)

        profiles[sid] = SpeakerVoiceProfile(
            speaker_id=sid,
            gender=gender,
            f0_median_hz=round(f0_med, 1),
            f0_std_semitones=round(float(agg["f0_std_semi"]), 2),
            speech_loudness_db=round(mean_real_db, 2),
            spectral_centroid_hz=round(float(agg["centroid"]), 1),
            mfcc_mean=[round(float(x), 4) for x in agg["mfcc"].tolist()],
            clips_dir=clips_dir,
            reference_wav=ref_path,
            clip_paths=clip_paths,
            praat_metrics=praat_info,
        )

    # Persist readable speaker profiles JSON
    serializable = {}
    for sid, p in profiles.items():
        d = asdict(p)
        d["clips_dir"] = str(p.clips_dir)
        d["reference_wav"] = str(p.reference_wav)
        d["clip_paths"] = [str(cp) for cp in p.clip_paths]
        d["denoised_noisereduce"] = denoised
        serializable[sid] = d
    (work_dir / "voice_profile.json").write_text(
        json.dumps(serializable, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"[VoiceProfiler] Built {len(profiles)} speaker profile(s): " + ", ".join(f"{k}({v.gender}, {v.f0_median_hz}Hz, {len(v.clip_paths)} clips)" for k, v in profiles.items()))
    return profiles, utterances
