"""
audio_timeline.py — Segment-Locked Audio Timeline Assembly, Timbre EQ & BGM Mixer.

Places every synthesized utterance precisely at its original [start_s, end_s] movie cue:
  - Prevents dialogue collision across speakers using headroom-capped FFmpeg atempo.
  - Applies gentle STFT long-term timbre EQ (+-3 dB max) toward the clean speaker ref.
  - Matches each line's active loudness (target_db) to preserve soft vs. intense scenes.
  - Outputs:
      1. dialogue_aligned.wav     (16 kHz mono pure speech for noise-free Wav2Lip driving)
      2. master_dubbed_audio.wav  (44.1 kHz stereo dialogue + untouched Demucs background)
      3. speaking_intervals       ([(start_s, end_s), ...] for SelectiveCompositor gating)
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import uniform_filter1d

from core.media_io import find_ffmpeg
from core.transcriber_translator import Utterance
from core.voice_profiler import SpeakerVoiceProfile, active_db_mean

TIMELINE_SR = 24000
LIPSYNC_SR = 16000
MIX_SR = 44100


def _avg_active_spectrum(y: np.ndarray, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
    rms = librosa.feature.rms(S=S, frame_length=n_fft, hop_length=hop)[0]
    db = librosa.amplitude_to_db(rms + 1e-9)
    active = db > np.percentile(db, 95) - 25.0
    return np.mean(S[:, active], axis=1) if active.any() else np.mean(S, axis=1)


def apply_gentle_timbre_eq(
    y: np.ndarray,
    ref_y: np.ndarray,
    sr: int = TIMELINE_SR,
    strength: float = 0.68,
    max_db: float = 4.2,
) -> np.ndarray:
    """Apply smooth band-limited spectral equalization (80 Hz - 7.8 kHz) capped at +-4.2 dB."""
    if len(y) < 1024 or len(ref_y) < 1024:
        return y.astype(np.float32)

    diff_db = 20.0 * np.log10((_avg_active_spectrum(ref_y) + 1e-8) / (_avg_active_spectrum(y) + 1e-8))
    diff_db = uniform_filter1d(diff_db, size=33, mode="nearest")
    freqs = np.linspace(0.0, sr / 2.0, diff_db.size)
    band = np.clip((freqs - 75.0) / 180.0, 0.0, 1.0) * np.clip((7800.0 - freqs) / 600.0, 0.0, 1.0)
    gain_db = np.clip(diff_db * strength, -max_db, max_db) * band

    S = librosa.stft(y, n_fft=2048, hop_length=512)
    out = librosa.istft(S * (10.0 ** (gain_db / 20.0))[:, None], hop_length=512, length=len(y))
    return out.astype(np.float32)


def _match_segment_loudness(y: np.ndarray, target_db: float, limit_db: float = 16.0) -> np.ndarray:
    cur_db = active_db_mean(y)
    gain_db = float(np.clip(target_db - cur_db, -limit_db, limit_db))
    out = (y * (10.0 ** (gain_db / 20.0))).astype(np.float32)
    peak = float(np.max(np.abs(out)))
    if peak > 0.96:
        out = out * (0.96 / peak)
    return out


def _atempo_fit_wav(in_wav: Path, max_dur_s: float, work_dir: Path, min_dur_s: float = 0.0) -> Path:
    """
    Bidirectional pitch-preserving tempo fit: compresses slightly when overflowing the
    next actor's cue, and gently paces down (>= 0.86x) when an utterance finishes far too
    early so speech lands smoothly up to the speaker's closing syllable.
    """
    y, sr = sf.read(str(in_wav), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    cur_dur = len(y) / sr
    if max_dur_s <= 0.2 or cur_dur <= 0.2:
        return in_wav

    out_wav = work_dir / f"{in_wav.stem}_fit.wav"
    if cur_dur > max_dur_s:
        speed = min(1.48, cur_dur / max_dur_s)
    elif min_dur_s > 0.6 and cur_dur < min_dur_s * 0.90:
        speed = max(0.86, cur_dur / (min_dur_s * 0.94))
    else:
        out_wav.unlink(missing_ok=True)
        return in_wav

    if abs(speed - 1.0) <= 0.04:
        out_wav.unlink(missing_ok=True)
        return in_wav

    work_dir.mkdir(parents=True, exist_ok=True)
    filters: list[str] = []
    rem = speed
    while rem > 2.0:
        filters.append("atempo=2.0")
        rem /= 2.0
    filters.append(f"atempo={rem:.4f}")

    cmd = [
        find_ffmpeg(), "-y",
        "-i", str(in_wav),
        "-filter:a", ",".join(filters),
        "-ar", str(TIMELINE_SR), "-ac", "1",
        str(out_wav),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return out_wav


def merge_intervals(raw_intervals: list[tuple[float, float]], merge_gap_s: float = 0.25) -> list[tuple[float, float]]:
    if not raw_intervals:
        return []
    sorted_iv = sorted(raw_intervals, key=lambda x: x[0])
    merged = [list(sorted_iv[0])]
    for s, e in sorted_iv[1:]:
        if s <= merged[-1][1] + merge_gap_s:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(round(s, 3), round(e, 3)) for s, e in merged]


def _extract_quiet_room_tone_bed(
    orig_src: np.ndarray,
    bg_arr: np.ndarray,
    speech_mask: np.ndarray,
    sr: int,
    target_samples: int,
    speech_db_ref: float = -28.0,
) -> Optional[np.ndarray]:
    """
    Build a seamless steady ambient/room-tone loop from quiet non-speech regions of
    orig_src whenever Demucs starved low-level background air/room hum during speech.
    """
    chunk_n = int(0.35 * sr)
    hop_n = int(0.18 * sr)
    candidates: list[tuple[float, np.ndarray]] = []
    for pos in range(0, max(0, target_samples - chunk_n), hop_n):
        if np.any(speech_mask[pos:pos + chunk_n]):
            continue
        seg = orig_src[:, pos:pos + chunk_n]
        rms = float(np.sqrt(np.mean(seg ** 2)))
        if rms > 1e-6:
            candidates.append((rms, seg))
    if not candidates:
        return None

    candidates.sort(key=lambda x: x[0])
    # Pick 20th-40th percentile quietest non-speech chunks (steady air/room hum, not footsteps/music)
    idx_lo = max(0, int(len(candidates) * 0.20))
    idx_hi = min(len(candidates), max(idx_lo + 1, int(len(candidates) * 0.42)))
    chosen = [c[1] for c in candidates[idx_lo:idx_hi]]
    room_rms = float(np.median([c[0] for c in candidates[idx_lo:idx_hi]]))
    room_db = 20.0 * np.log10(room_rms + 1e-9)

    spk_slices = bg_arr[:, speech_mask] if np.any(speech_mask) else bg_arr
    bg_spk_db = 20.0 * np.log10(float(np.sqrt(np.mean(spk_slices ** 2))) + 1e-9) if spk_slices.size else -80.0
    if room_db < -56.0 or room_db <= bg_spk_db + 4.5:
        return None

    # Tile with 40ms raised-cosine overlap-add crossfades so loop joints are inaudible
    ov = min(int(0.04 * sr), chunk_n // 4)
    step = max(1, chunk_n - ov)
    bed = np.zeros((orig_src.shape[0], target_samples + chunk_n), dtype=np.float32)
    t_ov = np.linspace(0.0, np.pi * 0.5, ov, dtype=np.float32)
    fade_in = np.sin(t_ov) ** 2
    fade_out = np.cos(t_ov) ** 2

    out_pos = 0
    ci = 0
    while out_pos < target_samples:
        blk = chosen[ci % len(chosen)].copy()
        ci += 1
        if out_pos > 0 and ov > 1:
            blk[:, :ov] *= fade_in[None, :]
            bed[:, out_pos:out_pos + ov] *= fade_out[None, :]
            bed[:, out_pos:out_pos + chunk_n] += blk
        else:
            bed[:, out_pos:out_pos + chunk_n] = blk
        out_pos += step

    bed = bed[:, :target_samples]
    # Keep steady under-voice ambient smoothly below active dubbed speech so clarity stays high
    max_room_db = speech_db_ref - 16.0
    if room_db > max_room_db:
        bed *= float(10.0 ** ((max_room_db - room_db) / 20.0))
    return bed


def assemble_master_audio(
    synthesized: list[tuple[Utterance, Path]],
    profiles: dict[str, SpeakerVoiceProfile],
    background_wav: Optional[Path],
    video_duration: float,
    work_dir: Path,
    original_vocals_wav: Optional[Path] = None,
    original_source_wav: Optional[Path] = None,
) -> tuple[Path, Path, list[tuple[float, float]]]:
    """
    Assemble full-timeline speech & mixed master tracks for 1-5 minute clips.
    Preserves original vocals + BGM intact on `preserve_original` foreign utterances,
    and blends original room tone / non-speech ambience smoothly across silent gaps.
    Returns (dialogue_16k_wav, master_mixed_wav, speaking_intervals).
    """
    total_samples = max(TIMELINE_SR, int(round(video_duration * TIMELINE_SR)))
    dialogue_buf = np.zeros(total_samples, dtype=np.float32)

    # Preload clean speaker references @ TIMELINE_SR
    ref_waves: dict[str, np.ndarray] = {}
    for sid, prof in profiles.items():
        if prof.reference_wav.exists():
            rw, _ = librosa.load(str(prof.reference_wav), sr=TIMELINE_SR, mono=True)
            ref_waves[sid] = rw

    raw_intervals: list[tuple[float, float, str]] = []
    dubbed_spans: list[tuple[float, float]] = []
    preserved_orig_spans: list[tuple[float, float]] = []
    n_utts = len(synthesized)
    prev_end_sample = 0
    dubbed_target_dbs: list[float] = []

    for idx, (utt, seg_wav) in enumerate(synthesized):
        if getattr(utt, "preserve_original", False):
            preserved_orig_spans.append((utt.start_s, utt.end_s))
            prev_end_sample = max(
                prev_end_sample,
                min(total_samples, int(round(utt.end_s * TIMELINE_SR))),
            )
            continue
        if not seg_wav or not seg_wav.exists():
            continue

        cur_start_s = utt.start_s
        if prev_end_sample > 0:
            cur_start_s = max(cur_start_s, (prev_end_sample / TIMELINE_SR) + 0.03)
        next_utt = synthesized[idx + 1][0] if idx + 1 < n_utts else None
        next_start = next_utt.start_s if next_utt is not None else video_duration
        turn_handoff = next_utt is not None and next_utt.speaker_id != utt.speaker_id
        ends_into_pause = (next_utt is None) or ((next_utt.start_s - utt.end_s) >= 0.85)
        cue_cap = (
            max(utt.duration_s * 1.08, utt.duration_s + 0.06)
            if (turn_handoff or ends_into_pause)
            else max(utt.duration_s * 1.24, utt.duration_s + 0.30)
        )
        max_slot = max(0.35, min(video_duration - cur_start_s, next_start - cur_start_s - 0.04, cue_cap))
        desired_end_dur = min(max_slot, max(0.35, utt.end_s - cur_start_s))

        fitted_wav = _atempo_fit_wav(seg_wav, max_slot, work_dir / "synth_segments", min_dur_s=desired_end_dur)
        y_seg, sr_seg = librosa.load(str(fitted_wav), sr=TIMELINE_SR, mono=True)
        # Trim pre-speech breath aggressively (top_db=38) for crisp onset sync, keep tail release (top_db=52)
        if y_seg.size > int(0.08 * TIMELINE_SR):
            _, (lead_s, _) = librosa.effects.trim(y_seg, top_db=38)
            _, (_, trail_e) = librosa.effects.trim(y_seg, top_db=52)
            if trail_e > lead_s + int(0.05 * TIMELINE_SR):
                y_seg = y_seg[lead_s:trail_e]
        else:
            y_seg, _ = librosa.effects.trim(y_seg, top_db=46)
        if y_seg.size == 0:
            continue
        tail_pad = np.zeros(int(0.015 * TIMELINE_SR), dtype=np.float32)
        y_seg = np.concatenate([y_seg, tail_pad])

        # Normalize to unit headroom first, then apply spectral warmth EQ & cinema-headroom loudness match
        y_seg = (y_seg / (np.max(np.abs(y_seg)) or 1.0) * 0.90).astype(np.float32)
        if utt.speaker_id in ref_waves:
            y_seg = apply_gentle_timbre_eq(y_seg, ref_waves[utt.speaker_id], sr=TIMELINE_SR)
        prof = profiles.get(utt.speaker_id) or next(iter(profiles.values()))
        raw_db = utt.target_db if utt.target_db is not None else prof.speech_loudness_db
        # Bound soft whispers within -4.0 dB of the speaker's conversational baseline for clear intelligibility
        clamped_db = max(prof.speech_loudness_db - 4.0, min(prof.speech_loudness_db + 4.0, raw_db))
        if prof.speech_loudness_db >= -30.0:
            clamped_db = max(clamped_db, -27.5)
        target_db = clamped_db - 1.2
        dubbed_target_dbs.append(target_db)
        y_seg = _match_segment_loudness(y_seg, target_db)

        # Short 8ms fade-in/out avoids click artifacts on placement
        fade_n = min(len(y_seg) // 4, int(0.008 * TIMELINE_SR))
        if fade_n > 1:
            ramp = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
            y_seg[:fade_n] *= ramp
            y_seg[-fade_n:] *= ramp[::-1]

        start_idx = max(prev_end_sample + (int(0.03 * TIMELINE_SR) if prev_end_sample > 0 else 0), min(total_samples - 1, int(round(cur_start_s * TIMELINE_SR))))
        start_idx = min(start_idx, total_samples - 1)
        end_idx = min(total_samples, start_idx + len(y_seg))
        copy_len = end_idx - start_idx
        if copy_len <= 0:
            continue

        dialogue_buf[start_idx:end_idx] += y_seg[:copy_len]
        prev_end_sample = end_idx
        actual_start_s = start_idx / TIMELINE_SR
        actual_end_s = end_idx / TIMELINE_SR
        dubbed_spans.append((
            max(0.0, min(actual_start_s, utt.start_s) - 0.04),
            min(video_duration, max(actual_end_s, utt.end_s) + 0.05),
        ))
        raw_intervals.append((
            max(0.0, actual_start_s - 0.07),
            min(video_duration, max(actual_end_s, utt.end_s) + 0.07),
            utt.speaker_id,
        ))

    # Guard dialogue peaks before exporting
    d_peak = float(np.max(np.abs(dialogue_buf)))
    if d_peak > 0.96:
        dialogue_buf *= 0.96 / d_peak

    # 1. Export clean 16 kHz mono WAV strictly for Wav2Lip
    dialogue_16k = librosa.resample(dialogue_buf, orig_sr=TIMELINE_SR, target_sr=LIPSYNC_SR)
    dialogue_16k_wav = work_dir / "dialogue_aligned_16k.wav"
    sf.write(str(dialogue_16k_wav), dialogue_16k.astype(np.float32), LIPSYNC_SR)

    # 2. Mix onto untouched Demucs background @ 44.1 kHz stereo
    voice_44k = librosa.resample(dialogue_buf, orig_sr=TIMELINE_SR, target_sr=MIX_SR)
    voice_stereo = np.stack([voice_44k, voice_44k])
    mix_samples = int(round(video_duration * MIX_SR))
    if voice_stereo.shape[1] < mix_samples:
        voice_stereo = np.pad(voice_stereo, ((0, 0), (0, mix_samples - voice_stereo.shape[1])))
    else:
        voice_stereo = voice_stereo[:, :mix_samples]

    def _load_stereo_mix_sr(wav_p: Path, tile_if_short: bool = False) -> np.ndarray:
        arr, a_sr = sf.read(str(wav_p), dtype="float32", always_2d=True)
        arr = arr.T
        if a_sr != MIX_SR:
            arr = librosa.resample(arr, orig_sr=a_sr, target_sr=MIX_SR)
        if arr.shape[0] == 1:
            arr = np.vstack([arr, arr])
        elif arr.shape[0] > 2:
            arr = arr[:2]
        if arr.shape[1] < mix_samples:
            if tile_if_short:
                reps = int(np.ceil(mix_samples / max(1, arr.shape[1])))
                arr = np.tile(arr, (1, reps))
            else:
                arr = np.pad(arr, ((0, 0), (0, mix_samples - arr.shape[1])))
        return arr[:, :mix_samples]

    if background_wav and Path(background_wav).is_file():
        bg = _load_stereo_mix_sr(Path(background_wav), tile_if_short=True)
        orig_src = _load_stereo_mix_sr(Path(original_source_wav), tile_if_short=False) if (original_source_wav and Path(original_source_wav).is_file()) else None
        if orig_src is not None and dubbed_spans:
            # Crossfade seamlessly into original unmodified ambient/music in every non-speech gap >=0.18s
            merged_dub = merge_intervals(dubbed_spans, merge_gap_s=0.18)
            speech_mask = np.zeros(mix_samples, dtype=bool)
            for ds, de in merged_dub:
                i0, i1 = max(0, int(round(ds * MIX_SR))), min(mix_samples, int(round(de * MIX_SR)))
                speech_mask[i0:i1] = True

            # Build smooth 60ms cosine blend: 1.0 = original source (non-speech gaps), 0.0 = Demucs bg (during dubbed speech)
            orig_weight = (~speech_mask).astype(np.float32)
            ramp_n = int(0.06 * MIX_SR)
            t_r = np.linspace(0.0, np.pi * 0.5, ramp_n, dtype=np.float32)
            s_in = np.sin(t_r) ** 2
            c_out = np.cos(t_r) ** 2
            for ds, de in merged_dub:
                i0, i1 = max(0, int(round(ds * MIX_SR))), min(mix_samples, int(round(de * MIX_SR)))
                r0 = min(ramp_n, i0)
                if r0 > 1:
                    orig_weight[i0 - r0:i0] = np.minimum(orig_weight[i0 - r0:i0], c_out[-r0:])
                r1 = min(ramp_n, mix_samples - i1)
                if r1 > 1:
                    orig_weight[i1:i1 + r1] = np.minimum(orig_weight[i1:i1 + r1], s_in[:r1])

            speech_db_ref = float(np.median(dubbed_target_dbs)) if dubbed_target_dbs else -28.0
            room_bed = _extract_quiet_room_tone_bed(orig_src, bg, speech_mask, MIX_SR, mix_samples, speech_db_ref=speech_db_ref)
            bg_during_speech = bg + room_bed if room_bed is not None else bg
            ambient = bg_during_speech * (1.0 - orig_weight[None, :]) + orig_src * orig_weight[None, :]
            mixed = ambient + voice_stereo
        elif orig_src is not None and not dubbed_spans:
            mixed = orig_src
        else:
            mixed = bg + voice_stereo
    else:
        mixed = voice_stereo

    if preserved_orig_spans and original_vocals_wav and Path(original_vocals_wav).is_file():
        # If orig_src already restored full non-dubbed original audio above, only add orig_v when orig_src was absent
        if not (background_wav and Path(background_wav).is_file() and original_source_wav and Path(original_source_wav).is_file()):
            orig_v = _load_stereo_mix_sr(Path(original_vocals_wav), tile_if_short=False)
            fade_mix_n = int(0.025 * MIX_SR)
            for ps, pe in preserved_orig_spans:
                i0 = max(0, int(round((ps - 0.05) * MIX_SR)))
                i1 = min(mix_samples, int(round((pe + 0.05) * MIX_SR)))
                seg_len = i1 - i0
                if seg_len <= 0:
                    continue
                win = np.ones(seg_len, dtype=np.float32)
                fn = min(fade_mix_n, seg_len // 3)
                if fn > 1:
                    t_f = np.linspace(0.0, np.pi * 0.5, fn, dtype=np.float32)
                    win[:fn] = np.sin(t_f) ** 2
                    win[-fn:] = np.cos(t_f) ** 2
                mixed[:, i0:i1] += orig_v[:, i0:i1] * win[None, :]

    m_peak = float(np.max(np.abs(mixed)))
    if m_peak > 0.98:
        mixed *= 0.98 / m_peak

    master_wav = work_dir / "master_dubbed_audio.wav"
    sf.write(str(master_wav), mixed.T.astype(np.float32), MIX_SR)

    # Merge tiny breath gaps (<=0.32s) ONLY within the same speaker; keep speaker turn transitions sharp
    # so listener reaction shots between alternating dialogue turns stay untouched by Wav2Lip.
    speaking_intervals: list[tuple[float, float]] = []
    if raw_intervals:
        cur_s, cur_e, cur_spk = raw_intervals[0]
        for s_iv, e_iv, spk_iv in raw_intervals[1:]:
            allowed_gap = 0.32 if spk_iv == cur_spk else 0.04
            if s_iv <= cur_e + allowed_gap:
                cur_e = max(cur_e, e_iv)
                cur_spk = spk_iv
            else:
                speaking_intervals.append((round(cur_s, 3), round(cur_e, 3)))
                cur_s, cur_e, cur_spk = s_iv, e_iv, spk_iv
        speaking_intervals.append((round(cur_s, 3), round(cur_e, 3)))

    # Split any long interval at genuine internal silent valleys (>= 0.25s) in dialogue_16k
    # so Wav2Lip passes closed-mouth frames through during internal breaths.
    refined_intervals: list[tuple[float, float]] = []
    win = max(1, int(0.02 * 16000))
    min_sil_frames = max(2, int(round(0.25 / 0.02)))
    for iv_s, iv_e in speaking_intervals:
        if iv_e - iv_s < 1.2:
            refined_intervals.append((iv_s, iv_e))
            continue
        i0 = max(0, int(round(iv_s * 16000)))
        i1 = min(len(dialogue_16k), int(round(iv_e * 16000)))
        seg = dialogue_16k[i0:i1]
        nf = len(seg) // win
        if nf < min_sil_frames + 4:
            refined_intervals.append((iv_s, iv_e))
            continue
        rms = np.sqrt(np.mean(seg[: nf * win].reshape(nf, win) ** 2, axis=1) + 1e-12)
        db = 20.0 * np.log10(rms + 1e-9)
        silent = db < -42.0
        sub_start = 0
        k = 0
        while k < nf:
            if silent[k]:
                j = k
                while j < nf and silent[j]:
                    j += 1
                if (j - k) >= min_sil_frames and k > sub_start + 2 and j < nf - 2:
                    s_t = round(iv_s + sub_start * 0.02, 3)
                    e_t = round(iv_s + k * 0.02, 3)
                    if e_t - s_t >= 0.15:
                        refined_intervals.append((s_t, e_t))
                    sub_start = j
                k = j
            else:
                k += 1
        s_t = round(iv_s + sub_start * 0.02, 3)
        if iv_e - s_t >= 0.15:
            refined_intervals.append((s_t, round(iv_e, 3)))
    speaking_intervals = refined_intervals or speaking_intervals
    print(f"[AudioTimeline] Placed {len(synthesized)} utterances into {len(speaking_intervals)} speaking interval(s).")
    return dialogue_16k_wav, master_wav, speaking_intervals
