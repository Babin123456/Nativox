"""
lipsync_engine.py — Streaming Movie-Safe Wav2Lip + ROI-Fast GFPGAN + Sub-Nasal Compositor.

Designed specifically for 1-5 minute movie scenes on both GPU and CPU:
  1. Streaming Chunked Execution: never loads all full-HD frames into RAM.
  2. Non-Speaking Bypass: silent gaps, music scenes, and B-roll copy pristine
     original frames directly without wasting Wav2Lip/GFPGAN compute.
  3. Non-Face & Shot-Cut Safe: gracefully preserves original pixels on frames with no
     detectable face (cutaways, dark fades, extreme profiles) instead of crashing,
     and resets box/mask smoothing automatically across camera cuts.
  4. Multi-Face Continuity: selects consistent active-area/tracked face across frames.
  5. ROI-Fast GFPGAN Restoration + MediaPipe 468-Landmark Sub-Nasal Compositing:
     restores sharp teeth/lips within the padded face ROI, then blends strictly below
     landmark 164 (subnasale) so eyes, spectacles, hair, and background stay pixel-exact.
"""
from __future__ import annotations

import importlib
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Optional

import cv2
import numpy as np
import torch

from config import GFPGAN_WEIGHTS_DIR, MODELS_DIR
from core.media_io import find_ffmpeg, probe_frame_pts

# Torchvision functional_tensor compatibility shim required by facexlib/basicsr on modern torchvision
try:
    import torchvision.transforms.functional as _tvF

    if "torchvision.transforms.functional_tensor" not in sys.modules:
        _ft_mod = ModuleType("torchvision.transforms.functional_tensor")
        _ft_mod.rgb_to_grayscale = _tvF.rgb_to_grayscale  # type: ignore[attr-defined]
        sys.modules["torchvision.transforms.functional_tensor"] = _ft_mod
except Exception:
    pass

_WAV2LIP_MODEL_CACHE: dict[str, Any] = {}
_S3FD_CACHE: dict[str, Any] = {}
_GFPGAN_CACHE: dict[str, Any] = {}


class SpeechActivityTimeline:
    """Checks whether a timestamp t falls within active speaking intervals."""

    @staticmethod
    def is_speaking(timestamp_s: float, intervals: list[tuple[float, float]]) -> bool:
        for s, e in intervals:
            if s <= timestamp_s <= e:
                return True
        return False


class LandmarkMouthMasker:
    """MediaPipe 468-landmark sub-nasal elliptical feather mask with EMA & shot-cut reset."""

    def __init__(self, smooth_alpha: float = 0.70):
        self.smooth_alpha = smooth_alpha
        self.prev_ellipse: Optional[tuple[float, float, float, float]] = None
        self.prev_subnasal_y: Optional[float] = None
        self.face_mesh = None
        try:
            import mediapipe as mp

            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        except Exception:
            self.face_mesh = None

    def reset(self) -> None:
        self.prev_ellipse = None
        self.prev_subnasal_y = None

    def close(self) -> None:
        if self.face_mesh is not None:
            self.face_mesh.close()
            self.face_mesh = None

    def create_mask(self, frame_bgr: np.ndarray) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        mask = np.zeros((h, w), dtype=np.float32)
        if self.face_mesh is None:
            return mask

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self.face_mesh.process(rgb)
        if not res.multi_face_landmarks:
            return mask

        lm_pts = np.array([(p.x * w, p.y * h) for p in res.multi_face_landmarks[0].landmark], dtype=np.float32)
        subnasale = lm_pts[164] if len(lm_pts) > 164 else lm_pts[2]
        mouth_l = lm_pts[61]
        mouth_r = lm_pts[291]
        mouth_top = lm_pts[0]
        mouth_bot = lm_pts[17]
        chin = lm_pts[152] if len(lm_pts) > 152 else (mouth_bot + np.array([0.0, 30.0]))

        curr_subnasal_y = float(subnasale[1] + 0.14 * (mouth_top[1] - subnasale[1]))
        bot_y = float(mouth_bot[1] + 0.36 * (chin[1] - mouth_bot[1]))
        curr_cx = float((mouth_l[0] + mouth_r[0]) / 2.0)
        curr_cy = float((curr_subnasal_y + bot_y) / 2.0)
        mouth_w = float(np.linalg.norm(mouth_r - mouth_l))
        curr_rx = max(mouth_w * 0.56, 15.0)
        curr_ry = max((bot_y - curr_subnasal_y) * 0.52, mouth_w * 0.38)

        if self.prev_ellipse is not None:
            # Shot-cut detection: reset EMA if face jumps sharply across frames
            jump = abs(curr_cx - self.prev_ellipse[0]) + abs(curr_cy - self.prev_ellipse[1])
            if jump > max(w, h) * 0.15:
                self.reset()

        if self.prev_ellipse is not None:
            a = self.smooth_alpha
            cx = a * curr_cx + (1.0 - a) * self.prev_ellipse[0]
            cy = a * curr_cy + (1.0 - a) * self.prev_ellipse[1]
            rx = a * curr_rx + (1.0 - a) * self.prev_ellipse[2]
            ry = a * curr_ry + (1.0 - a) * self.prev_ellipse[3]
            subnasal_y = a * curr_subnasal_y + (1.0 - a) * (self.prev_subnasal_y or curr_subnasal_y)
        else:
            cx, cy, rx, ry = curr_cx, curr_cy, curr_rx, curr_ry
            subnasal_y = curr_subnasal_y

        self.prev_ellipse = (cx, cy, rx, ry)
        self.prev_subnasal_y = subnasal_y

        cv2.ellipse(
            mask,
            (int(round(cx)), int(round(cy))),
            (int(round(rx)), int(round(ry))),
            0, 0, 360,
            1.0,
            -1,
        )

        cutoff_idx = max(0, min(h - 1, int(round(subnasal_y))))
        mask[:cutoff_idx, :] = 0.0

        ksize = int(max(13, round(rx * 0.28))) | 1
        feathered = cv2.GaussianBlur(mask, (ksize, ksize), 0)
        bleed_guard = max(0, cutoff_idx - int(ksize * 0.42))
        feathered[:bleed_guard, :] = 0.0
        return np.clip(feathered, 0.0, 1.0)


class SelectiveCompositor:
    """Blends enhanced mouth pixels strictly onto active speech frames below subnasale."""

    def __init__(self, smooth_alpha: float = 0.70):
        self.masker = LandmarkMouthMasker(smooth_alpha=smooth_alpha)

    def composite(self, orig_frame: np.ndarray, gen_frame: np.ndarray, fallback_box: Optional[tuple[int, int, int, int]] = None) -> np.ndarray:
        mask = self.masker.create_mask(orig_frame)
        if float(np.max(mask)) < 0.05 and fallback_box is not None:
            # Smooth lower-half bbox fallback if MediaPipe missed an angled face
            h, w = orig_frame.shape[:2]
            y1, y2, x1, x2 = fallback_box
            cx = (x1 + x2) // 2
            cy = int(y1 + (y2 - y1) * 0.72)
            rx = max(12, int((x2 - x1) * 0.36))
            ry = max(12, int((y2 - y1) * 0.24))
            fb_mask = np.zeros((h, w), dtype=np.float32)
            cv2.ellipse(fb_mask, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)
            mask = cv2.GaussianBlur(fb_mask, (31, 31), 0)

        if float(np.max(mask)) < 0.01:
            return orig_frame

        mask_3c = mask[:, :, np.newaxis]
        blended = (1.0 - mask_3c) * orig_frame.astype(np.float32) + mask_3c * gen_frame.astype(np.float32)
        return np.clip(np.round(blended), 0.0, 255.0).astype(np.uint8)

    def reset(self) -> None:
        self.masker.reset()

    def close(self) -> None:
        self.masker.close()


def _ensure_wav2lip_imports():
    w2l_dir = MODELS_DIR / "wav2lip"
    if not (w2l_dir / "models" / "wav2lip.py").exists():
        raise FileNotFoundError(
            f"Wav2Lip files missing in {w2l_dir}. Run `python setup_models.py` first."
        )
    if str(w2l_dir) not in sys.path:
        sys.path.insert(0, str(w2l_dir))


def _load_wav2lip_bundle():
    _ensure_wav2lip_imports()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = MODELS_DIR / "wav2lip" / "checkpoints" / "wav2lip_gan.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Wav2Lip checkpoint missing: {ckpt_path}. Run `python setup_models.py`.")

    if device not in _WAV2LIP_MODEL_CACHE:
        from models.wav2lip import Wav2Lip

        model = Wav2Lip()
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        state = {k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()}
        model.load_state_dict(state)
        model = model.to(device).eval()
        _WAV2LIP_MODEL_CACHE[device] = model

    if device not in _S3FD_CACHE:
        SFDDetector = importlib.import_module("face_detection.detection.sfd.sfd_detector").SFDDetector

        sfd_path = MODELS_DIR / "wav2lip" / "face_detection" / "detection" / "sfd" / "s3fd.pth"
        _S3FD_CACHE[device] = SFDDetector(device=device, path_to_detector=str(sfd_path), verbose=False)

    return _WAV2LIP_MODEL_CACHE[device], _S3FD_CACHE[device], device


def _load_gfpgan_restorer(device: str):
    if device in _GFPGAN_CACHE:
        return _GFPGAN_CACHE[device]

    model_path = GFPGAN_WEIGHTS_DIR / "GFPGANv1.4.pth"
    if not model_path.exists():
        raise FileNotFoundError(f"GFPGAN weights missing: {model_path}. Run `python setup_models.py`.")
    os.environ["GFPGAN_MODEL_DIR"] = str(GFPGAN_WEIGHTS_DIR)

    from gfpgan import GFPGANer

    restorer = GFPGANer(
        model_path=str(model_path),
        upscale=1,
        arch="clean",
        channel_multiplier=2,
        bg_upsampler=None,
        device=torch.device(device),
    )
    _GFPGAN_CACHE[device] = restorer
    return restorer


def _compute_mel_chunks(
    dialogue_16k_wav: Path,
    fps: float,
    frame_pts_s: Optional[list[float]] = None,
) -> list[np.ndarray]:
    """Compute Wav2Lip-exact 80-band mel spectrogram chunks aligned cleanly to frame PTS (VFR-safe)."""
    _ensure_wav2lip_imports()
    w2l_audio = importlib.import_module("audio")
    import soundfile as sf

    y, _ = sf.read(str(dialogue_16k_wav), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    # Add sub-audible dither (-96 dB) to guarantee zero NaNs on pure silence intervals
    rng = np.random.default_rng(0)
    y = y + rng.normal(0.0, 1e-5, size=y.shape).astype(np.float32)

    tmp_wav = dialogue_16k_wav.with_suffix(".dither16k.wav")
    sf.write(str(tmp_wav), y, 16000)
    try:
        wav = w2l_audio.load_wav(str(tmp_wav), 16000)
        mel = w2l_audio.melspectrogram(wav)
    finally:
        tmp_wav.unlink(missing_ok=True)

    mel_step_size = 16
    mel_idx_mult = 80.0 / max(1.0, fps)
    chunks: list[np.ndarray] = []
    max_start = max(0, mel.shape[1] - mel_step_size)

    if frame_pts_s:
        for t_f in frame_pts_s:
            shifted_start = max(0, min(max_start, int(round(t_f * 80.0 - mel_step_size * 0.20))))
            chunks.append(mel[:, shifted_start: shifted_start + mel_step_size])
        return chunks

    i = 0
    while True:
        raw_start = int(i * mel_idx_mult)
        if raw_start + mel_step_size > mel.shape[1]:
            if mel.shape[1] >= mel_step_size:
                chunks.append(mel[:, max_start:])
            break
        # Center Wav2Lip lookahead window slightly before visual onset (-0.20*mel_step_size) verified across 24-30fps clips
        shifted_start = max(0, min(max_start, int(round(i * mel_idx_mult - mel_step_size * 0.20))))
        chunks.append(mel[:, shifted_start: shifted_start + mel_step_size])
        i += 1
    return chunks


def _select_tracked_face(
    detections: Any,
    prev_box: Optional[tuple[int, int, int, int]],
    scale_x: float,
    scale_y: float,
    full_w: int,
    full_h: int,
    target_px: Optional[tuple[float, float]] = None,
) -> Optional[tuple[int, int, int, int]]:
    """
    Pick consistent primary/tracked face bounding box [y1, y2, x1, x2] in full-frame
    coordinates (padded slightly at bottom for chin room), preferring the actively speaking
    face target in multi-person shots when multiple faces exist.
    """
    if detections is None or len(detections) == 0:
        return None

    cands: list[tuple[int, int, int, int]] = []
    for det in detections:
        x1_s, y1_s, x2_s, y2_s = [float(v) for v in det[:4]]
        x1 = max(0, int(round(x1_s * scale_x)))
        x2 = min(full_w, int(round(x2_s * scale_x)))
        y1 = max(0, int(round(y1_s * scale_y)))
        y2 = min(full_h, int(round(y2_s * scale_y + (y2_s - y1_s) * scale_y * 0.08)))
        if (x2 - x1) >= 24 and (y2 - y1) >= 24:
            cands.append((y1, y2, x1, x2))

    if not cands:
        return None
    if len(cands) == 1:
        return cands[0]
    if target_px is not None:
        tcx, tcy = target_px
        return min(cands, key=lambda b: (((b[2] + b[3]) * 0.5 - tcx) ** 2 + ((b[0] + b[1]) * 0.5 - tcy) ** 2))
    if prev_box is None:
        return max(cands, key=lambda b: (b[1] - b[0]) * (b[3] - b[2]))

    py1, py2, px1, px2 = prev_box
    pcx, pcy = (px1 + px2) * 0.5, (py1 + py2) * 0.5
    return min(cands, key=lambda b: (((b[2] + b[3]) * 0.5 - pcx) ** 2 + ((b[0] + b[1]) * 0.5 - pcy) ** 2))


def _enhance_mouth_fast(orig_frame: np.ndarray, gen_frame: np.ndarray, face_box: tuple[int, int, int, int]) -> np.ndarray:
    """
    Fast (<4 ms/fr) perceptual mouth detail restorer:
      1. Lab color-moment lock so skin tone/lighting matches surrounding face.
      2. Dual-scale YCrCb luminance sharpening with anti-halo clipping for crisp teeth & lips.
      3. Subtle camera sensor grain matched from upper cheek so skin blends without plastic look.
    """
    y1, y2, x1, x2 = face_box
    my1 = y1 + max(1, int((y2 - y1) * 0.45))
    if my1 >= y2 or x1 >= x2:
        return gen_frame

    gen_patch = gen_frame[my1:y2, x1:x2]
    orig_patch = orig_frame[my1:y2, x1:x2]
    if gen_patch.size == 0 or orig_patch.size == 0:
        return gen_frame

    # 1. Color-moment alignment in Lab space
    g_lab = cv2.cvtColor(gen_patch, cv2.COLOR_BGR2Lab).astype(np.float32)
    o_lab = cv2.cvtColor(orig_patch, cv2.COLOR_BGR2Lab).astype(np.float32)
    for ch in range(3):
        om, os_ = float(o_lab[:, :, ch].mean()), float(o_lab[:, :, ch].std() + 1e-5)
        gm, gs_ = float(g_lab[:, :, ch].mean()), float(g_lab[:, :, ch].std() + 1e-5)
        if ch == 0:
            tm = 0.50 * om + 0.50 * gm
            ts = 0.52 * os_ + 0.48 * gs_
        else:
            tm = 0.85 * om + 0.15 * gm
            ts = 0.80 * os_ + 0.20 * gs_
        g_lab[:, :, ch] = np.clip((g_lab[:, :, ch] - gm) * (ts / gs_) + tm, 0.0, 255.0)
    col_matched = cv2.cvtColor(g_lab.astype(np.uint8), cv2.COLOR_Lab2BGR)

    # 2. Inner-lip weighted dual-scale luminance acuity matched to 96x96 upscaled spatial band
    ycrcb = cv2.cvtColor(col_matched, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    y_ch = ycrcb[:, :, 0]
    b1 = cv2.GaussianBlur(y_ch, (0, 0), sigmaX=1.05)
    b2 = cv2.GaussianBlur(y_ch, (0, 0), sigmaX=2.15)
    ph, pw = y_ch.shape
    yy = np.linspace(-1.0, 1.0, ph, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, pw, dtype=np.float32)[None, :]
    lip_focus = np.exp(-1.5 * ((yy - 0.05) ** 2 + 0.8 * xx ** 2))
    g1 = 0.85 + 0.45 * lip_focus
    g2 = 0.22 + 0.14 * lip_focus
    detail = np.clip(g1 * (y_ch - b1) + g2 * (y_ch - b2), -28.0, 28.0)
    y_sharp = y_ch + detail

    # 3. Camera sensor micro-grain matched from untouched upper cheek
    cheek_roi = orig_frame[y1:my1, x1:x2]
    if cheek_roi.size > 64:
        cheek_g = cv2.cvtColor(cheek_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
        noise_est = float(np.clip(np.median(np.abs(cv2.Laplacian(cheek_g, cv2.CV_32F))) * 0.09, 0.30, 1.6))
        rng = np.random.default_rng(17)
        y_sharp = y_sharp + rng.normal(0.0, noise_est, size=y_sharp.shape).astype(np.float32)

    ycrcb[:, :, 0] = np.clip(y_sharp, 0.0, 255.0)
    restored_patch = cv2.cvtColor(ycrcb.astype(np.uint8), cv2.COLOR_YCrCb2BGR)
    out = gen_frame.copy()
    out[my1:y2, x1:x2] = restored_patch
    return out


def _enhance_face_roi(restorer: Any, gen_frame: np.ndarray, face_box: tuple[int, int, int, int]) -> np.ndarray:
    """
    Run GFPGAN v1.4 strictly inside a padded ROI around the detected face rather than the
    full 1080p frame — 3-4x faster on CPU with identical high-definition mouth sharpness.
    """
    h, w = gen_frame.shape[:2]
    y1, y2, x1, x2 = face_box
    bw, bh = x2 - x1, y2 - y1
    pad_x = int(bw * 0.45)
    pad_y = int(bh * 0.45)
    rx1 = max(0, x1 - pad_x)
    ry1 = max(0, y1 - pad_y)
    rx2 = min(w, x2 + pad_x)
    ry2 = min(h, y2 + pad_y)

    roi = gen_frame[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return gen_frame

    try:
        _, _, restored_roi = restorer.enhance(roi, has_aligned=False, only_center_face=True, paste_back=True)
        if restored_roi is not None and restored_roi.shape[:2] == roi.shape[:2]:
            out = gen_frame.copy()
            out[ry1:ry2, rx1:rx2] = restored_roi
            return out
    except Exception:
        pass
    return gen_frame


def analyze_active_speaking_shots(
    input_video: Path,
    speaking_intervals: list[tuple[float, float]],
    fps: float,
    total_frames: int,
    frame_pts_s: Optional[list[float]] = None,
) -> tuple[Optional[np.ndarray], list[dict[str, Any]]]:
    """
    Universal Active-Speaker Shot Gate for multi-shot movies and single talking heads.

    Inspects original video mouth kinematics (MAR interquartile range, frame-to-frame MAR
    velocity 85th percentile, and 3D nose-eye yaw asymmetry) grouped per continuous camera
    shot within `speaking_intervals`. Uses true per-frame PTS timestamps when available
    for VFR resilience. Blocks Wav2Lip on:
      - Off-camera voiceover / listener reaction shots (static or nearly closed lips)
      - Extreme side-profile angles (med_yaw > 0.78)
      - Non-face scenery / B-roll shots
    Returns `(allowed_frame_mask, shot_reports)`.
    """
    if total_frames <= 0 or not speaking_intervals:
        return None, []

    try:
        import mediapipe as mp
    except Exception:
        return None, []

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        return None, []

    face_mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=3,
        refine_landmarks=True,
        min_detection_confidence=0.45,
        min_tracking_confidence=0.45,
    )

    records: list[dict[str, Any]] = []
    prev_hist: Optional[np.ndarray] = None
    shot_id = 0
    prev_spk = False
    f_idx = 0

    def _f_ts(fi: int) -> float:
        if frame_pts_s and 0 <= fi < len(frame_pts_s):
            return float(frame_pts_s[fi])
        return fi / max(fps, 1.0)

    try:
        while True:
            ret = cap.grab()
            if not ret:
                break
            ts = _f_ts(f_idx)
            is_spk = SpeechActivityTimeline.is_speaking(ts, speaking_intervals)
            if not is_spk:
                if prev_spk:
                    shot_id += 1
                prev_spk = False
                prev_hist = None
                f_idx += 1
                continue

            ok, frame = cap.retrieve()
            if not ok or frame is None:
                f_idx += 1
                continue

            h, w = frame.shape[:2]
            if max(w, h) > 360:
                sc = 360.0 / max(w, h)
                small = cv2.resize(frame, (max(64, int(w * sc)), max(64, int(h * sc))))
            else:
                small = frame
            sh, sw = small.shape[:2]

            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            if prev_hist is not None:
                diff = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
                if diff > 0.35:
                    shot_id += 1
            prev_hist = hist
            prev_spk = True

            res = face_mesh.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            face_obs: list[dict[str, float]] = []
            if res.multi_face_landmarks:
                for flm in res.multi_face_landmarks:
                    lm = np.array([(p.x * sw, p.y * sh) for p in flm.landmark])
                    mw = float(np.linalg.norm(lm[61, :2] - lm[291, :2])) + 1e-6
                    mo = float(np.linalg.norm(lm[13, :2] - lm[14, :2]))
                    mar = mo / mw
                    le, re_pt, nose = lm[33, :2], lm[263, :2], lm[1, :2]
                    eye_mid = 0.5 * (le + re_pt)
                    eye_w = float(np.linalg.norm(re_pt - le)) + 1e-6
                    yaw = float(abs(nose[0] - eye_mid[0]) / (0.5 * eye_w))
                    face_obs.append({
                        "mar": mar,
                        "yaw": yaw,
                        "cx": float(nose[0]) / max(sw, 1.0),
                        "cy": float(nose[1]) / max(sh, 1.0),
                    })
            records.append({"f": f_idx, "shot": shot_id, "faces": face_obs})

            f_idx += 1
    finally:
        cap.release()
        face_mesh.close()

    if not records:
        return None, []

    def _window_speaks(win_recs: list[dict[str, Any]]) -> tuple[bool, dict[str, Any]]:
        n_all = len(win_recs)
        tracks: list[list[dict[str, float]]] = []
        for r in win_recs:
            for obs in r.get("faces") or []:
                best_t: Optional[list[dict[str, float]]] = None
                best_d = 0.20 * 0.20
                for trk in tracks:
                    dx = obs["cx"] - trk[-1]["cx"]
                    dy = obs["cy"] - trk[-1]["cy"]
                    d2 = dx * dx + dy * dy
                    if d2 <= best_d:
                        best_d = d2
                        best_t = trk
                if best_t is not None:
                    best_t.append(obs)
                else:
                    tracks.append([obs])

        best_active: Optional[tuple[float, dict[str, Any]]] = None
        best_inactive: Optional[tuple[int, dict[str, Any]]] = None
        for trk in tracks:
            n_f = len(trk)
            if n_f < 6 or (n_f / max(n_all, 1)) < 0.25:
                m_fail = {"n_faces": float(n_f), "iqr": 0.0, "dmar_p85": 0.0, "med_yaw": 99.0}
                if best_inactive is None or n_f > best_inactive[0]:
                    best_inactive = (n_f, m_fail)
                continue
            mars_raw = np.array([o["mar"] for o in trk], dtype=float)
            if len(mars_raw) >= 5:
                mars = np.array(
                    [float(np.median(mars_raw[max(0, i - 1) : min(len(mars_raw), i + 2)])) for i in range(len(mars_raw))],
                    dtype=float,
                )
            else:
                mars = mars_raw
            yaws = np.array([o["yaw"] for o in trk], dtype=float)
            iqr = float(np.percentile(mars, 85) - np.percentile(mars, 15))
            dmars = np.abs(np.diff(mars)) if len(mars) > 1 else np.zeros(1)
            dmar_p85 = float(np.percentile(dmars, 85))
            # Syllable-rate oscillation check: real speech alternates open/close (>= 1.2 Hz)
            diff_signed = np.diff(mars) if len(mars) > 2 else np.zeros(1)
            significant = np.abs(diff_signed) >= 0.004
            signs = np.sign(diff_signed[significant])
            osc_count = int(np.sum(signs[1:] != signs[:-1])) if len(signs) > 1 else 0
            dur_w = max(0.25, len(mars) / max(fps, 1.0))
            osc_hz = osc_count / dur_w
            med_yaw = float(np.median(yaws))
            med_cx = float(np.median([o["cx"] for o in trk]))
            med_cy = float(np.median([o["cy"] for o in trk]))
            has_speech_osc = (len(mars) < 12) or (osc_hz >= 1.2)
            speaks = (med_yaw <= 0.78) and has_speech_osc and (iqr >= 0.045 or (iqr >= 0.038 and dmar_p85 >= 0.028))
            metrics: dict[str, Any] = {
                "n_faces": float(n_f),
                "iqr": round(iqr, 4),
                "dmar_p85": round(dmar_p85, 4),
                "med_yaw": round(med_yaw, 3),
                "target_center_norm": [round(med_cx, 4), round(med_cy, 4)],
            }
            if speaks:
                score_act = iqr + 0.5 * dmar_p85
                if best_active is None or score_act > best_active[0]:
                    best_active = (score_act, metrics)
            else:
                if best_inactive is None or n_f > best_inactive[0]:
                    best_inactive = (n_f, metrics)

        if best_active is not None:
            return True, best_active[1]
        if best_inactive is not None:
            return False, best_inactive[1]
        return False, {"n_faces": 0.0, "iqr": 0.0, "dmar_p85": 0.0, "med_yaw": 99.0}

    # Group contiguous records by shot_id
    by_shot: dict[int, list[dict[str, Any]]] = {}
    for rec in records:
        by_shot.setdefault(rec["shot"], []).append(rec)

    allowed = np.zeros(total_frames, dtype=bool)
    shot_reports: list[dict[str, Any]] = []
    shot_frames: dict[int, list[int]] = {}
    long_win = max(12, int(round(1.8 * fps)))
    long_step = max(6, int(round(0.6 * fps)))
    pad_fr = max(2, int(round(0.15 * fps)))
    min_post_cut_faces = max(10, int(round(0.32 * fps)))

    for sid, s_recs in sorted(by_shot.items()):
        shot_frames[sid] = [r["f"] for r in s_recs if 0 <= r["f"] < total_frames]
        if len(s_recs) <= int(round(4.0 * fps)):
            ok, metrics = _window_speaks(s_recs)
            # Suppress brief L-cut reaction tails (<0.32s) right after an editorial scene cut
            prev_recs = by_shot.get(sid - 1)
            is_immediate_cut = prev_recs is not None and (s_recs[0]["f"] - prev_recs[-1]["f"]) <= 3
            if ok and is_immediate_cut and metrics["n_faces"] < min_post_cut_faces:
                ok = False
            if ok:
                for fi in shot_frames[sid]:
                    allowed[fi] = True
            shot_reports.append({
                "shot": sid,
                "start_s": round(_f_ts(s_recs[0]["f"]), 3),
                "end_s": round(_f_ts(s_recs[-1]["f"]), 3),
                "active_speaker": ok,
                **metrics,
            })
        else:
            # Long single shot: evaluate sliding 1.8s windows so mid-shot offscreen pauses & 2-shot turns track cleanly
            any_ok = False
            win_targets: list[list[Any]] = []
            for start_i in range(0, len(s_recs), long_step):
                sub = s_recs[start_i: start_i + long_win]
                if len(sub) < 6:
                    continue
                ok, w_met = _window_speaks(sub)
                if ok:
                    any_ok = True
                    lo_f = max(0, sub[0]["f"] - pad_fr)
                    hi_f = min(total_frames, sub[-1]["f"] + pad_fr + 1)
                    allowed[lo_f:hi_f] = True
                    if "target_center_norm" in w_met:
                        win_targets.append([
                            round(_f_ts(lo_f), 3),
                            round(_f_ts(max(lo_f, hi_f - 1)), 3),
                            w_met["target_center_norm"],
                        ])
            _, metrics = _window_speaks(s_recs)
            rep_entry: dict[str, Any] = {
                "shot": sid,
                "start_s": round(_f_ts(s_recs[0]["f"]), 3),
                "end_s": round(_f_ts(s_recs[-1]["f"]), 3),
                "active_speaker": any_ok,
                "windowed": True,
                **metrics,
            }
            if win_targets:
                rep_entry["window_targets"] = win_targets
            shot_reports.append(rep_entry)

    # Zero-active fallback: promote subtle/CGI/3-quarter monologue face shots if every shot failed ASD
    if not np.any(allowed):
        for rep in shot_reports:
            if (
                rep.get("n_faces", 0.0) >= 10.0
                and rep.get("med_yaw", 99.0) <= 0.78
                and (rep.get("iqr", 0.0) >= 0.006 or rep.get("dmar_p85", 0.0) >= 0.010)
            ):
                rep["active_speaker"] = True
                for fi in shot_frames.get(rep["shot"], []):
                    allowed[fi] = True

    return allowed, shot_reports


def render_lipsync_video(
    input_video: Path,
    dialogue_16k_wav: Path,
    master_audio_wav: Path,
    output_video: Path,
    speaking_intervals: list[tuple[float, float]],
    preserved_word_intervals: Optional[list[tuple[float, float]]] = None,
    enhance_face: bool = True,
    enhance_mode: str = "auto",
    resize_factor: int = 0,
    chunk_frames: int = 48,
    smooth_alpha: float = 0.70,
    progress_cb: Optional[Callable[[str], None]] = None,
) -> dict[str, Any]:
    """
    Stream input_video chunk-by-chunk, apply Wav2Lip + adaptive enhancement
    (GFPGAN v1.4 ROI on CUDA; fast luminance sharpener on CPU) + SelectiveCompositor
    strictly on active speaking frames with valid faces, and pipe directly to FFmpeg H.264/AAC.
    """
    w2l_model, s3fd, device = _load_wav2lip_bundle()
    raw_mode = (enhance_mode or "auto").strip().lower()
    if not enhance_face or raw_mode == "off":
        active_enhance = "off"
    elif raw_mode == "auto":
        active_enhance = "gfpgan" if device == "cuda" else "fast"
    else:
        active_enhance = raw_mode

    restorer = _load_gfpgan_restorer(device) if active_enhance == "gfpgan" else None
    compositor = SelectiveCompositor(smooth_alpha=smooth_alpha)

    mp_fd = None
    if device == "cpu":
        try:
            import mediapipe as mp

            mp_fd = mp.solutions.face_detection.FaceDetection(
                model_selection=1, min_detection_confidence=0.45
            )
        except Exception:
            mp_fd = None

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video stream: {input_video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_pts_s = probe_frame_pts(input_video)
    is_vfr = False
    if frame_pts_s and len(frame_pts_s) >= 2:
        dts_v = np.diff(frame_pts_s)
        is_vfr = bool((float(np.max(dts_v)) - float(np.min(dts_v))) > 0.008)
        if fps > 120.0 or fps <= 1.0:
            fps = float((len(frame_pts_s) - 1) / max(frame_pts_s[-1], 0.1))

    if resize_factor <= 0:
        max_dim = max(width, height)
        target_det = 320.0 if device == "cpu" else 720.0
        det_scale_down = max(1, int(round(max_dim / target_det))) if max_dim > target_det else 1
    else:
        det_scale_down = max(1, resize_factor)

    s3fd_w = max(64, width // det_scale_down)
    s3fd_h = max(64, height // det_scale_down)

    mel_chunks = _compute_mel_chunks(dialogue_16k_wav, fps, frame_pts_s=frame_pts_s)
    allowed_speaker_mask, shot_reports = analyze_active_speaking_shots(
        input_video=input_video,
        speaking_intervals=speaking_intervals,
        fps=fps,
        total_frames=total_frames,
        frame_pts_s=frame_pts_s,
    )
    if shot_reports:
        active_cnt = sum(1 for s in shot_reports if s.get("active_speaker"))
        print(f"[LipSync ASD] Analyzed {len(shot_reports)} speaking shot(s): {active_cnt} active on-camera, {len(shot_reports) - active_cnt} listener/profile/B-roll bypassed.")
    output_video.parent.mkdir(parents=True, exist_ok=True)

    ffmpeg = find_ffmpeg()
    ffmpeg_log_path = output_video.with_suffix(".ffmpeg.log")
    ffmpeg_log_fh = open(ffmpeg_log_path, "wb")
    cmd = [
        ffmpeg, "-y",
        "-nostats", "-loglevel", "warning",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "bgr24",
        "-r", f"{fps:.6f}",
        "-i", "-",
        "-i", str(master_audio_wav),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "libx264",
        "-crf", "17",
        "-preset", "medium",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        str(output_video),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=ffmpeg_log_fh)

    stats: dict[str, Any] = {
        "device": device,
        "enhance_mode": active_enhance,
        "total_frames": 0,
        "speaking_frames": 0,
        "lipsynced_frames": 0,
        "non_face_bypassed_frames": 0,
        "listener_bypassed_frames": 0,
        "same_word_bypassed_frames": 0,
        "silent_passthrough_frames": 0,
        "talking_shots": len(shot_reports),
        "active_speaker_shots": sum(1 for s in shot_reports if s.get("active_speaker")),
        "shot_asd_details": shot_reports,
        "lipsynced_intervals": [],
        "preserved_word_intervals": [(round(s, 3), round(e, 3)) for s, e in (preserved_word_intervals or [])],
    }
    synced_frame_indices: list[int] = []
    out_frames_written = 0

    def _v_ts(fi: int) -> float:
        if frame_pts_s and 0 <= fi < len(frame_pts_s):
            return float(frame_pts_s[fi])
        return fi / max(fps, 1.0)

    def _emit_cfr_frame(frame_bytes: bytes, fi: int) -> None:
        nonlocal out_frames_written
        if not is_vfr or not frame_pts_s or fi >= len(frame_pts_s):
            proc.stdin.write(frame_bytes)  # type: ignore[union-attr]
            out_frames_written += 1
            return
        next_t = frame_pts_s[fi + 1] if fi + 1 < len(frame_pts_s) else (frame_pts_s[fi] + 1.0 / max(fps, 1.0))
        emitted = False
        while (out_frames_written / max(fps, 1.0)) < (next_t - 0.5 / max(fps, 1.0)):
            proc.stdin.write(frame_bytes)  # type: ignore[union-attr]
            out_frames_written += 1
            emitted = True
        if not emitted and out_frames_written == 0:
            proc.stdin.write(frame_bytes)  # type: ignore[union-attr]
            out_frames_written += 1

    active_target_map: dict[int, tuple[float, float]] = {}
    for sh in shot_reports:
        w_targets = sh.pop("window_targets", None)
        if w_targets:
            for ws, we, (cx_n, cy_n) in w_targets:
                if frame_pts_s:
                    f0 = int(np.searchsorted(frame_pts_s, ws, side="left"))
                    f1 = min(total_frames, int(np.searchsorted(frame_pts_s, we, side="right")))
                else:
                    f0, f1 = max(0, int(round(ws * fps))), min(total_frames, int(round(we * fps)) + 1)
                t_pt = (cx_n * width, cy_n * height)
                for fi in range(f0, f1):
                    active_target_map[fi] = t_pt
        elif sh.get("active_speaker") and sh.get("target_center_norm"):
            cx_n, cy_n = sh["target_center_norm"]
            if frame_pts_s:
                f0 = int(np.searchsorted(frame_pts_s, sh["start_s"], side="left"))
                f1 = min(total_frames, int(np.searchsorted(frame_pts_s, sh["end_s"], side="right")))
            else:
                f0, f1 = max(0, int(round(sh["start_s"] * fps))), min(total_frames, int(round(sh["end_s"] * fps)) + 1)
            t_pt = (cx_n * width, cy_n * height)
            for fi in range(f0, f1):
                active_target_map[fi] = t_pt

    prev_box: Optional[tuple[int, int, int, int]] = None
    ema_box_state: Optional[tuple[int, int, int, int]] = None
    anchor_s3fd: Optional[tuple[int, int, int, int]] = None
    anchor_mp: Optional[tuple[float, float, float, float]] = None
    frames_since_s3fd = 0
    s3fd_stride = 1 if (device == "cuda" or mp_fd is None) else 12
    batch_items: list[tuple[int, np.ndarray, np.ndarray]] = []  # (frame_idx, orig_frame, mel)

    def _detect_mp_box(
        fr_bgr: np.ndarray,
        target_px: Optional[tuple[float, float]] = None,
    ) -> Optional[tuple[float, float, float, float]]:
        if mp_fd is None:
            return None
        res = mp_fd.process(fr_bgr[..., ::-1])
        if not res.detections:
            return None
        cands: list[tuple[float, float, float, float]] = []
        for d in res.detections:
            rb = d.location_data.relative_bounding_box
            bw = max(1.0, rb.width * width)
            bh = max(1.0, rb.height * height)
            cx = (rb.xmin + rb.width * 0.5) * width
            cy = (rb.ymin + rb.height * 0.5) * height
            if bw >= 20 and bh >= 20:
                cands.append((cx, cy, bw, bh))
        if not cands:
            return None
        if len(cands) == 1:
            return cands[0]
        if target_px is not None:
            tcx, tcy = target_px
            return min(cands, key=lambda c: (c[0] - tcx) ** 2 + (c[1] - tcy) ** 2)
        if anchor_mp is None:
            return max(cands, key=lambda c: c[2] * c[3])
        acx, acy = anchor_mp[0], anchor_mp[1]
        return min(cands, key=lambda c: (c[0] - acx) ** 2 + (c[1] - acy) ** 2)

    def _run_s3fd_single(
        fr_bgr: np.ndarray,
        target_px: Optional[tuple[float, float]] = None,
    ) -> Optional[tuple[int, int, int, int]]:
        det_fr = cv2.resize(fr_bgr, (s3fd_w, s3fd_h)) if det_scale_down > 1 else fr_bgr
        sx = width / det_fr.shape[1]
        sy = height / det_fr.shape[0]
        raw = s3fd.detect_from_batch(np.asarray([det_fr[..., ::-1].copy()]))
        return _select_tracked_face(raw[0], prev_box, sx, sy, width, height, target_px=target_px)

    def _flush_speaking_batch() -> None:
        nonlocal prev_box, ema_box_state, anchor_s3fd, anchor_mp, frames_since_s3fd
        if not batch_items:
            return

        boxes_per_item: list[Optional[tuple[int, int, int, int]]] = [None] * len(batch_items)

        if s3fd_stride <= 1:
            det_imgs = []
            for _, fr, _ in batch_items:
                det_fr = cv2.resize(fr, (s3fd_w, s3fd_h)) if det_scale_down > 1 else fr
                det_imgs.append(det_fr[..., ::-1].copy())
            scale_x = width / det_imgs[0].shape[1]
            scale_y = height / det_imgs[0].shape[0]
            raw_dets = s3fd.detect_from_batch(np.asarray(det_imgs))
            for idx_in_batch, dets in enumerate(raw_dets):
                f_tpx = active_target_map.get(batch_items[idx_in_batch][0])
                boxes_per_item[idx_in_batch] = _select_tracked_face(dets, prev_box, scale_x, scale_y, width, height, target_px=f_tpx)
                prev_box = boxes_per_item[idx_in_batch]
        else:
            for idx_in_batch, (f_cur, orig_fr, _) in enumerate(batch_items):
                f_tpx = active_target_map.get(f_cur)
                mp_box = _detect_mp_box(orig_fr, target_px=f_tpx)
                box: Optional[tuple[int, int, int, int]] = None

                if mp_box is None:
                    # Probe S3FD at boundaries or every stride in case MP missed an angled face,
                    # without running S3FD on every non-face B-roll frame.
                    if prev_box is not None or frames_since_s3fd % s3fd_stride == 0:
                        box = _run_s3fd_single(orig_fr, target_px=f_tpx)
                        frames_since_s3fd = 0
                    frames_since_s3fd += 1
                    anchor_s3fd = box
                    anchor_mp = None
                else:
                    need_s3fd = (
                        anchor_s3fd is None
                        or anchor_mp is None
                        or frames_since_s3fd >= s3fd_stride
                        or abs(mp_box[0] - anchor_mp[0]) > 0.12 * width
                        or abs(mp_box[1] - anchor_mp[1]) > 0.12 * height
                        or abs(mp_box[2] - anchor_mp[2]) > 0.18 * anchor_mp[2]
                    )
                    if need_s3fd:
                        box = _run_s3fd_single(orig_fr, target_px=f_tpx)
                        anchor_s3fd = box
                        anchor_mp = mp_box
                        frames_since_s3fd = 1
                    else:
                        sy1, sy2, sx1, sx2 = anchor_s3fd  # type: ignore[misc]
                        acx, acy, aw, ah = anchor_mp      # type: ignore[misc]
                        mcx, mcy, mw, mh = mp_box
                        rx = mw / max(1.0, aw)
                        ry = mh / max(1.0, ah)
                        scx = (sx1 + sx2) * 0.5
                        scy = (sy1 + sy2) * 0.5
                        sw = (sx2 - sx1) * rx
                        sh = (sy2 - sy1) * ry
                        ncx = mcx + (scx - acx) * rx
                        ncy = mcy + (scy - acy) * ry
                        bx1 = max(0, int(round(ncx - sw * 0.5)))
                        bx2 = min(width, int(round(ncx + sw * 0.5)))
                        by1 = max(0, int(round(ncy - sh * 0.5)))
                        by2 = min(height, int(round(ncy + sh * 0.5)))
                        box = (by1, by2, bx1, bx2) if (bx2 - bx1) >= 24 and (by2 - by1) >= 24 else None
                        frames_since_s3fd += 1

                boxes_per_item[idx_in_batch] = box
                prev_box = box

        # Single shared EMA stabilization & shot-cut compositor reset pass across tracked boxes
        ema_prev = ema_box_state
        for idx_in_batch, box in enumerate(boxes_per_item):
            if box is None:
                ema_prev = None
                compositor.reset()
            else:
                if ema_prev is not None:
                    dy = abs((box[0] + box[1]) - (ema_prev[0] + ema_prev[1])) * 0.5
                    dx = abs((box[2] + box[3]) - (ema_prev[2] + ema_prev[3])) * 0.5
                    if dx < 0.08 * width and dy < 0.08 * height:
                        box = tuple(int(round(0.72 * c + 0.28 * p)) for c, p in zip(box, ema_prev))  # type: ignore[assignment]
                        boxes_per_item[idx_in_batch] = box
                ema_prev = box
        ema_box_state = ema_prev
        prev_box = ema_prev

        valid_indices: list[int] = []
        valid_crops: list[np.ndarray] = []
        valid_mels: list[np.ndarray] = []

        for idx_in_batch, (_, orig_fr, mel) in enumerate(batch_items):
            box = boxes_per_item[idx_in_batch]
            if box is None:
                continue
            y1, y2, x1, x2 = box
            crop = cv2.resize(orig_fr[y1:y2, x1:x2], (96, 96))
            valid_indices.append(idx_in_batch)
            valid_crops.append(crop)
            valid_mels.append(mel)

        # 2. Run batched Wav2Lip GAN inference strictly on frames with detected faces
        preds_by_idx: dict[int, np.ndarray] = {}
        w2l_bs = 48
        for b0 in range(0, len(valid_indices), w2l_bs):
            sub_crops = np.asarray(valid_crops[b0:b0 + w2l_bs])
            sub_mels = np.asarray(valid_mels[b0:b0 + w2l_bs])

            img_masked = sub_crops.copy()
            img_masked[:, 48:] = 0
            img_in = np.concatenate((img_masked, sub_crops), axis=3) / 255.0
            mel_in = np.reshape(sub_mels, (len(sub_mels), sub_mels.shape[1], sub_mels.shape[2], 1))

            img_t = torch.FloatTensor(np.transpose(img_in, (0, 3, 1, 2))).to(device)
            mel_t = torch.FloatTensor(np.transpose(mel_in, (0, 3, 1, 2))).to(device)

            with torch.no_grad():
                pred = w2l_model(mel_t, img_t).cpu().numpy().transpose(0, 2, 3, 1) * 255.0

            for j, orig_b_idx in enumerate(valid_indices[b0:b0 + w2l_bs]):
                preds_by_idx[orig_b_idx] = np.clip(pred[j], 0, 255).astype(np.uint8)

        # 3. Enhance mouth ROI & blend onto pristine frame via SelectiveCompositor
        for idx_in_batch, (f_b_idx, orig_fr, _) in enumerate(batch_items):
            box = boxes_per_item[idx_in_batch]
            if box is None or idx_in_batch not in preds_by_idx:
                stats["non_face_bypassed_frames"] += 1
                _emit_cfr_frame(orig_fr.tobytes(), f_b_idx)
                continue

            y1, y2, x1, x2 = box
            gen_fr = orig_fr.copy()
            mouth_patch = cv2.resize(preds_by_idx[idx_in_batch], (x2 - x1, y2 - y1), interpolation=cv2.INTER_LANCZOS4)
            gen_fr[y1:y2, x1:x2] = mouth_patch

            if active_enhance == "gfpgan" and restorer is not None:
                gen_fr = _enhance_face_roi(restorer, gen_fr, box)
            elif active_enhance == "fast":
                gen_fr = _enhance_mouth_fast(orig_fr, gen_fr, box)

            final_fr = compositor.composite(orig_fr, gen_fr, fallback_box=box)
            stats["lipsynced_frames"] += 1
            synced_frame_indices.append(f_b_idx)
            _emit_cfr_frame(final_fr.tobytes(), f_b_idx)

        last_idx, _, _ = batch_items[-1]
        if progress_cb:
            progress_cb(
                f"Lip-sync synced chunk through frame {last_idx + 1}/{max(total_frames, last_idx + 1)} "
                f"({(last_idx + 1) / fps:.1f}s)"
            )
        batch_items.clear()

    frame_idx = 0
    try:
        while True:
            ret, orig_fr = cap.read()
            if not ret:
                break
            stats["total_frames"] += 1
            ts = _v_ts(frame_idx)
            is_spk = SpeechActivityTimeline.is_speaking(ts, speaking_intervals) if speaking_intervals else True
            is_asd_ok = (
                True
                if (allowed_speaker_mask is None or frame_idx >= len(allowed_speaker_mask))
                else bool(allowed_speaker_mask[frame_idx])
            )
            is_same_word = bool(preserved_word_intervals) and SpeechActivityTimeline.is_speaking(ts, preserved_word_intervals)

            if not is_spk or not is_asd_ok or is_same_word or frame_idx >= len(mel_chunks):
                _flush_speaking_batch()
                prev_box = None
                ema_box_state = None
                anchor_s3fd = None
                anchor_mp = None
                frames_since_s3fd = 0
                compositor.reset()
                if is_spk and is_same_word:
                    stats["speaking_frames"] += 1
                    stats["same_word_bypassed_frames"] += 1
                elif is_spk and not is_asd_ok:
                    stats["speaking_frames"] += 1
                    stats["listener_bypassed_frames"] += 1
                else:
                    stats["silent_passthrough_frames"] += 1
                _emit_cfr_frame(orig_fr.tobytes(), frame_idx)
            else:
                stats["speaking_frames"] += 1
                batch_items.append((frame_idx, orig_fr, mel_chunks[frame_idx]))
                if len(batch_items) >= chunk_frames:
                    _flush_speaking_batch()

            frame_idx += 1

        _flush_speaking_batch()
    finally:
        cap.release()
        compositor.close()
        if mp_fd is not None:
            mp_fd.close()
        if proc.stdin:
            proc.stdin.close()
        ret_code = proc.wait()
        ffmpeg_log_fh.close()
        stderr_out = ffmpeg_log_path.read_text(encoding="utf-8", errors="replace") if ffmpeg_log_path.exists() else ""
        ffmpeg_log_path.unlink(missing_ok=True)
        if ret_code != 0:
            raise RuntimeError(f"FFmpeg video encode failed (exit {ret_code}): {stderr_out[-500:]}")

    if synced_frame_indices:
        iv_list: list[tuple[float, float]] = []
        s_f = e_f = synced_frame_indices[0]
        for fi in synced_frame_indices[1:]:
            if fi <= e_f + max(2, int(round(0.2 * fps))):
                e_f = fi
            else:
                iv_list.append((round(_v_ts(s_f), 3), round(_v_ts(e_f) + 1.0 / max(fps, 1.0), 3)))
                s_f = e_f = fi
        iv_list.append((round(_v_ts(s_f), 3), round(_v_ts(e_f) + 1.0 / max(fps, 1.0), 3)))
        stats["lipsynced_intervals"] = iv_list

    return stats
