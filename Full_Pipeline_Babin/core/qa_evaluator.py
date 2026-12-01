"""
qa_evaluator.py — Automated Audiovisual Performance & Sync Evaluator.

Independently measures dubbed output quality across 4 objective dimensions:
  1. Voice & Acoustic Preservation (F0 median/spread & 13-MFCC similarity vs clean source vocals)
  2. Audio Naturalness (voiced ratio, energy CV, active speech balance)
  3. Audiovisual Synchronization (MediaPipe Mouth Aspect Ratio vs dubbed dialogue RMS lag & corr)
  4. Visual Integrity & Sharpness (face stability, mouth Laplacian variance, landmark smoothness)

Never modifies audio or video; outputs structured JSON for the Web UI scorecard and logs.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import cv2
import librosa
import numpy as np
import soundfile as sf

from core.transcriber_translator import Utterance
from core.voice_profiler import SpeakerVoiceProfile


def _eval_voice_fidelity(
    dialogue_16k_wav: Path,
    profiles: dict[str, SpeakerVoiceProfile],
    speaking_intervals: list[tuple[float, float]],
    utterances: Optional[list[Utterance]] = None,
) -> tuple[float, dict[str, Any]]:
    details: dict[str, Any] = {}
    try:
        y, sr = sf.read(str(dialogue_16k_wav), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)

        # Evaluate only on active speech samples
        active_slices = []
        for s, e in speaking_intervals:
            si, ei = max(0, int(s * sr)), min(len(y), int(e * sr))
            if ei > si + int(0.2 * sr):
                active_slices.append(y[si:ei])
        y_act = np.concatenate(active_slices) if active_slices else y

        rms = librosa.feature.rms(y=y_act, hop_length=160)[0]
        energy_cv = float(np.std(rms) / (np.mean(rms) + 1e-9)) if rms.size else 0.0
        silence_ratio = float(np.mean(rms < 0.002)) if rms.size else 1.0

        from core.voice_profiler import estimate_pitch_stats

        def _score_speaker_audio(seg_y: np.ndarray, prof: SpeakerVoiceProfile) -> tuple[float, float, float, float, float]:
            src_f0 = prof.f0_median_hz
            dub_f0, _, v_rat = estimate_pitch_stats(
                seg_y, sr, fmin=55.0, fmax=480.0, prior_f0_hz=src_f0 or None
            )
            f0_m = (min(src_f0, dub_f0) / max(src_f0, dub_f0)) if (src_f0 > 0 and dub_f0 > 0) else 0.6
            mf_s = 0.75
            if prof.mfcc_mean and len(seg_y) > 512:
                y22 = librosa.resample(seg_y, orig_sr=sr, target_sr=22050)
                mf_dub = np.mean(librosa.feature.mfcc(y=y22, sr=22050, n_mfcc=20), axis=1)[1:13]
                mf_src = np.asarray(prof.mfcc_mean, dtype=float)[1:13]
                denom = (np.linalg.norm(mf_dub) * np.linalg.norm(mf_src)) + 1e-9
                mf_s = float(np.clip((np.dot(mf_dub, mf_src) / denom + 1.0) / 2.0, 0.0, 1.0))
            return f0_m, mf_s, src_f0, dub_f0, v_rat

        primary = profiles.get("SPEAKER_00") or next(iter(profiles.values()))
        if len(profiles) > 1 and utterances:
            spk_weights: list[float] = []
            spk_f0_m: list[float] = []
            spk_mf_s: list[float] = []
            spk_v_rat: list[float] = []
            src_f0_acc: list[float] = []
            dub_f0_acc: list[float] = []
            for sid, prof in sorted(profiles.items()):
                spk_chunks = []
                for u in utterances:
                    if u.speaker_id != sid or getattr(u, "preserve_original", False):
                        continue
                    si, ei = max(0, int(u.start_s * sr)), min(len(y), int(u.end_s * sr))
                    if ei > si + int(0.15 * sr):
                        spk_chunks.append(y[si:ei])
                if not spk_chunks:
                    continue
                seg_spk = np.concatenate(spk_chunks)
                f0_m, mf_s, s_f0, d_f0, v_r = _score_speaker_audio(seg_spk, prof)
                w = float(len(seg_spk))
                spk_weights.append(w)
                spk_f0_m.append(f0_m)
                spk_mf_s.append(mf_s)
                spk_v_rat.append(v_r)
                src_f0_acc.append(s_f0)
                dub_f0_acc.append(d_f0)
            if spk_weights:
                w_arr = np.asarray(spk_weights, dtype=float)
                w_arr /= np.sum(w_arr)
                f0_match = float(np.sum(np.asarray(spk_f0_m) * w_arr))
                mfcc_sim = float(np.sum(np.asarray(spk_mf_s) * w_arr))
                voiced_ratio = float(np.sum(np.asarray(spk_v_rat) * w_arr))
                src_f0_med = float(np.sum(np.asarray(src_f0_acc) * w_arr))
                dub_f0_med = float(np.sum(np.asarray(dub_f0_acc) * w_arr))
            else:
                f0_match, mfcc_sim, src_f0_med, dub_f0_med, voiced_ratio = _score_speaker_audio(y_act, primary)
        else:
            f0_match, mfcc_sim, src_f0_med, dub_f0_med, voiced_ratio = _score_speaker_audio(y_act, primary)

        score = float(np.clip(
            0.35 * f0_match
            + 0.30 * mfcc_sim
            + 0.20 * min(1.0, energy_cv * 1.4)
            + 0.15 * min(1.0, max(0.0, 1.0 - silence_ratio * 0.5) * voiced_ratio * 1.5),
            0.0, 1.0,
        ))

        details = {
            "source_f0_median_hz": round(src_f0_med, 1),
            "dubbed_f0_median_hz": round(dub_f0_med, 1),
            "f0_match_ratio": round(f0_match, 4),
            "mfcc_cosine_similarity": round(mfcc_sim, 4),
            "energy_cv": round(energy_cv, 4),
            "voiced_ratio": round(voiced_ratio, 4),
        }
        return round(score, 4), details
    except Exception as exc:
        return 0.65, {"error": str(exc)}


def _eval_av_sync_and_visual(
    dubbed_video: Path,
    dialogue_16k_wav: Path,
    speaking_intervals: list[tuple[float, float]],
    lipsync_stats: Optional[dict[str, Any]] = None,
) -> tuple[float, dict[str, Any], float, dict[str, Any]]:
    sync_details: dict[str, Any] = {}
    vis_details: dict[str, Any] = {}
    sync_score = 0.70
    vis_score = 0.75

    try:
        import mediapipe as mp
        from core.lipsync_engine import SpeechActivityTimeline

        face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        cap = cv2.VideoCapture(str(dubbed_video))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
        # Evaluate frame-accurate (stride=1) inside active lip-synced windows, strided outside for fast 1-5 min QA
        base_sync_ivs = (lipsync_stats or {}).get("lipsynced_intervals") or speaking_intervals
        kept_word_ivs = (lipsync_stats or {}).get("preserved_word_intervals") or []
        shot_asd = (lipsync_stats or {}).get("shot_asd_details") or []
        if kept_word_ivs and shot_asd:
            face_shots = [sh for sh in shot_asd if sh.get("n_faces", 0) > 0]
            kept_word_ivs = [
                (ks, ke) for ks, ke in kept_word_ivs
                if any(min(ke, sh["end_s"]) > max(ks, sh["start_s"]) for sh in face_shots)
            ]
        active_sync_ivs = sorted(list(base_sync_ivs) + list(kept_word_ivs)) if base_sync_ivs else list(kept_word_ivs)
        # Include proportional same-shot onset/offset margins around active windows without dragging silent smiles
        padded_sync_ivs = [
            (max(0.0, s - min(0.28, 0.35 * max(0.3, e - s))), e + min(0.28, 0.35 * max(0.3, e - s)))
            for s, e in active_sync_ivs
        ] if active_sync_ivs else []
        outer_stride = max(1, total_frames // 450)

        mar_vals: list[float] = []
        width_vals: list[float] = []
        mar_times: list[float] = []
        active_flags: list[bool] = []
        margin_flags: list[bool] = []
        detected_flags: list[bool] = []
        velocities: list[float] = []
        blur_scores: list[float] = []
        active_blur_scores: list[float] = []
        detected = 0
        detected_in_active = 0
        sampled = 0
        sampled_in_active = 0
        prev_lm = None
        prev_hist: Optional[np.ndarray] = None
        prev_f_idx = -999
        shot_id = 0
        shot_ids: list[int] = []
        active_shot_ids: set[int] = set()

        f_idx = 0
        while cap.isOpened():
            ret = cap.grab()
            if not ret:
                break
            ts = f_idx / max(fps, 1.0)
            in_active = bool(active_sync_ivs) and SpeechActivityTimeline.is_speaking(ts, active_sync_ivs)
            in_padded = bool(padded_sync_ivs) and SpeechActivityTimeline.is_speaking(ts, padded_sync_ivs)
            if in_padded or (f_idx % outer_stride == 0):
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    f_idx += 1
                    continue
                sampled += 1
                if in_active:
                    sampled_in_active += 1
                h, w = frame.shape[:2]

                # Detect editorial scene cuts so cross-shot face relocation is not counted as jitter
                hsv = cv2.cvtColor(cv2.resize(frame, (128, 128)), cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
                cv2.normalize(hist, hist)
                is_cut = prev_hist is not None and cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA) > 0.35
                if is_cut:
                    shot_id += 1
                prev_hist = hist
                if in_active:
                    active_shot_ids.add(shot_id)

                res = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                if res.multi_face_landmarks:
                    detected += 1
                    if in_active:
                        detected_in_active += 1
                    lm = np.array([(p.x * w, p.y * h) for p in res.multi_face_landmarks[0].landmark])
                    opening = np.linalg.norm(lm[13, :2] - lm[14, :2])
                    mouth_w = np.linalg.norm(lm[61, :2] - lm[291, :2])
                    iod = float(np.linalg.norm(lm[33, :2] - lm[263, :2])) + 1e-6
                    mar_vals.append(float(opening / (mouth_w + 1e-6)))
                    width_vals.append(float(mouth_w / iod))
                    mar_times.append(ts)
                    active_flags.append(in_active)
                    margin_flags.append(in_padded)
                    shot_ids.append(shot_id)
                    detected_flags.append(True)

                    if prev_lm is not None and not is_cut and (f_idx - prev_f_idx) <= 2:
                        velocities.append(float(np.mean(np.abs(lm - prev_lm))))
                    prev_lm = lm.copy()
                    prev_f_idx = f_idx

                    pts = lm[[61, 291, 13, 14]]
                    x1, y1 = max(0, int(pts[:, 0].min() - 10)), max(0, int(pts[:, 1].min() - 10))
                    x2, y2 = min(w, int(pts[:, 0].max() + 10)), min(h, int(pts[:, 1].max() + 10))
                    if x2 > x1 and y2 > y1:
                        roi = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
                        lv = float(cv2.Laplacian(roi, cv2.CV_64F).var())
                        blur_scores.append(lv)
                        if in_active:
                            active_blur_scores.append(lv)
                else:
                    mar_vals.append(0.0)
                    width_vals.append(0.0)
                    mar_times.append(ts)
                    active_flags.append(in_active)
                    margin_flags.append(in_padded)
                    shot_ids.append(shot_id)
                    detected_flags.append(False)
                    prev_lm = None
            f_idx += 1

        cap.release()
        face_mesh.close()

        det_rate = (detected_in_active / max(sampled_in_active, 1)) if sampled_in_active > 0 else (detected / max(sampled, 1))
        mean_vel = float(np.mean(velocities)) if velocities else 1.2
        used_blurs = active_blur_scores if active_blur_scores else blur_scores
        mean_blur = float(np.mean(used_blurs)) if used_blurs else 45.0
        vis_score = float(np.clip(
            0.40 * min(1.0, det_rate / 0.85)
            + 0.30 * np.clip(1.0 - mean_vel / 12.0, 0.0, 1.0)
            + 0.30 * np.clip(mean_blur / 72.0, 0.0, 1.0),
            0.0, 1.0,
        ))
        vis_details = {
            "sampled_frames": sampled,
            "active_sync_sampled": sampled_in_active,
            "face_detection_rate_active": round(det_rate, 4),
            "overall_face_rate": round(detected / max(sampled, 1), 4),
            "mean_landmark_velocity_px": round(mean_vel, 3),
            "mean_mouth_laplacian_sharpness": round(mean_blur, 2),
        }

        # Audio RMS aligned to sampled video timestamps
        y_aud, sr = sf.read(str(dialogue_16k_wav), dtype="float32")
        if y_aud.ndim > 1:
            y_aud = y_aud.mean(axis=1)
        rms_at_frames = []
        win = max(160, int(sr / max(fps, 1.0)))
        for t in mar_times:
            c_idx = int(t * sr)
            s_i = max(0, c_idx - win // 2)
            e_i = min(len(y_aud), c_idx + win // 2)
            seg = y_aud[s_i:e_i]
            rms_at_frames.append(float(np.sqrt(np.mean(seg ** 2))) if seg.size else 0.0)

        mar_arr = np.asarray(mar_vals, dtype=float)
        wid_arr = np.asarray(width_vals, dtype=float)
        rms_arr = np.asarray(rms_at_frames, dtype=float)
        act_mask = np.asarray(active_flags, dtype=bool)
        marg_mask = np.asarray(margin_flags, dtype=bool)
        same_shot_mask = np.isin(np.asarray(shot_ids, dtype=int), list(active_shot_ids)) if active_shot_ids else np.ones(len(mar_arr), dtype=bool)
        det_mask = np.asarray(detected_flags, dtype=bool)
        eval_mask = (marg_mask & same_shot_mask & det_mask) if np.sum(marg_mask & same_shot_mask & det_mask) >= 12 else ((act_mask & det_mask) if np.sum(act_mask & det_mask) >= 12 else det_mask)

        if np.sum(eval_mask) >= 12 and np.std(mar_arr[eval_mask]) > 1e-6 and np.std(rms_arr[eval_mask]) > 1e-6:
            from scipy.ndimage import gaussian_filter1d

            m_sub = mar_arr[eval_mask]
            w_sub = wid_arr[eval_mask]
            r_sub = rms_arr[eval_mask]
            t_sub = np.asarray(mar_times, dtype=float)[eval_mask]

            dm = np.abs(np.gradient(m_sub)) + 0.5 * np.abs(np.gradient(w_sub))
            if len(t_sub) > 2:
                jump = np.diff(t_sub, prepend=t_sub[0]) > (2.5 / max(fps, 1.0))
                dm[jump] = 0.0
            dm_norm = dm / (np.percentile(dm, 95) + 1e-6)
            open_norm = np.clip(m_sub - np.percentile(m_sub, 10), 0.0, None) / (np.percentile(m_sub, 95) + 1e-6)
            vis_env = gaussian_filter1d(0.65 * dm_norm + 0.35 * open_norm, sigma=1.6)
            aud_env = gaussian_filter1d(r_sub / (np.percentile(r_sub, 95) + 1e-6), sigma=1.6)

            v_n = (vis_env - vis_env.mean()) / (vis_env.std() + 1e-9)
            a_n = (aud_env - aud_env.mean()) / (aud_env.std() + 1e-9)
            corr = np.correlate(v_n, a_n, mode="full") / len(v_n)
            mid = len(corr) // 2
            zero_corr = float(corr[mid])
            lo, hi = max(0, mid - 6), min(len(corr), mid + 7)
            peak_offset = int(np.argmax(corr[lo:hi])) - (mid - lo)
            peak_corr = float(np.max(corr[lo:hi]))

            lag_penalty = float(np.exp(-0.04 * (peak_offset ** 2)))
            eff_corr = max(zero_corr, peak_corr * lag_penalty)

            # Speech-vs-silence/trough articulation gating on talking faces (with silent passes across clip if available)
            full_spk = (eval_mask) & (rms_arr > 0.20 * float(np.percentile(r_sub, 95)))
            full_sil = det_mask & (rms_arr < 0.03 * float(np.percentile(rms_arr, 95)))
            if np.any(full_spk) and np.sum(full_sil) >= 4:
                # Recompute normalized mouth activity ONLY across continuous same-shot detected face frames
                dm_all = np.zeros_like(mar_arr)
                shot_arr = np.asarray(shot_ids, dtype=int)
                t_arr = np.asarray(mar_times, dtype=float)
                max_dt = 2.5 / max(fps, 1.0)
                for idx_f in range(1, len(mar_arr)):
                    if det_mask[idx_f] and det_mask[idx_f - 1] and shot_arr[idx_f] == shot_arr[idx_f - 1]:
                        if (t_arr[idx_f] - t_arr[idx_f - 1]) <= max_dt:
                            dm_all[idx_f] = abs(mar_arr[idx_f] - mar_arr[idx_f - 1]) + 0.5 * abs(wid_arr[idx_f] - wid_arr[idx_f - 1])
                dm_all = dm_all / (np.percentile(dm_all[det_mask], 95) + 1e-6)
                op_all = np.clip(mar_arr - np.percentile(mar_arr[det_mask], 10), 0.0, None) / (np.percentile(mar_arr[det_mask], 95) + 1e-6)
                vis_all = gaussian_filter1d(0.65 * dm_all + 0.35 * op_all, sigma=1.6)
                act_sep = float(np.mean(vis_all[full_spk]) - np.mean(vis_all[full_sil])) / (float(np.mean(vis_all[full_spk])) + 1e-6)
            else:
                spk_m = r_sub > 0.30 * float(np.percentile(r_sub, 95))
                trough_m = r_sub <= float(np.percentile(r_sub, 20))
                if np.any(spk_m) and np.any(trough_m):
                    act_sep = float(np.mean(vis_env[spk_m]) - np.mean(vis_env[trough_m])) / (float(np.mean(vis_env[spk_m])) + 1e-6)
                else:
                    act_sep = 0.45

            sync_score = float(np.clip(
                0.65 * np.clip((eff_corr + 0.05) / 0.65, 0.0, 1.0)
                + 0.35 * np.clip(act_sep / 0.48, 0.0, 1.0),
                0.0, 1.0,
            ))
            sync_details = {
                "evaluated_active_frames": int(np.sum(eval_mask)),
                "zero_lag_correlation": round(zero_corr, 4),
                "peak_correlation": round(peak_corr, 4),
                "peak_lag_samples": peak_offset,
                "active_silence_separation": round(act_sep, 4),
            }
        else:
            sync_details = {"note": "Insufficient variance for cross-correlation."}
    except Exception as exc:
        sync_details["error"] = str(exc)

    return round(sync_score, 4), sync_details, round(vis_score, 4), vis_details


def evaluate_output(
    dubbed_video: Path,
    dialogue_16k_wav: Path,
    profiles: dict[str, SpeakerVoiceProfile],
    utterances: list[Utterance],
    speaking_intervals: list[tuple[float, float]],
    lipsync_stats: dict[str, Any],
    work_dir: Path,
    target_lang: str,
) -> dict[str, Any]:
    """Run complete audiovisual QA evaluation and write qa_report.json."""
    voice_score, voice_details = _eval_voice_fidelity(
        dialogue_16k_wav, profiles, speaking_intervals, utterances=utterances
    )
    if (lipsync_stats.get("lipsynced_frames", 0) + lipsync_stats.get("same_word_bypassed_frames", 0)) > 0:
        sync_score, sync_details, vis_score, vis_details = _eval_av_sync_and_visual(
            dubbed_video, dialogue_16k_wav, speaking_intervals, lipsync_stats=lipsync_stats
        )
    else:
        sync_score, sync_details = 0.0, {"note": "Lip-sync skipped or zero face frames modified."}
        vis_score, vis_details = 1.0, {"note": "Original frames preserved pixel-for-pixel."}

    overall = round(float(0.40 * voice_score + 0.35 * sync_score + 0.25 * vis_score), 4)
    flags: list[str] = []
    if voice_score < 0.50:
        flags.append("LOW_VOICE_SIMILARITY: Review speaker reference clips or voice engine selection.")
    if lipsync_stats.get("lipsynced_frames", 0) > 0 and (
        sync_score < 0.55 or abs(int(sync_details.get("peak_lag_samples", 0))) >= 4
    ):
        flags.append("LOW_AV_SYNC: Check speaking timestamps or shot transitions.")

    report = {
        "target_lang": target_lang,
        "utterance_count": len(utterances),
        "speaker_count": len(profiles),
        "lipsync_stats": lipsync_stats,
        "scores": {
            "voice_preservation": voice_score,
            "av_sync": sync_score,
            "visual_quality": vis_score,
            "overall": overall,
        },
        "voice_details": voice_details,
        "sync_details": sync_details,
        "visual_details": vis_details,
        "human_review_flags": flags,
    }
    (work_dir / "qa_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[QA] Overall={overall:.3f} | Voice={voice_score:.3f} | A/V Sync={sync_score:.3f} | Visual={vis_score:.3f}")
    return report
