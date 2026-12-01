"""
audio_separator.py — Cached Demucs neural stem separation and studio vocal conditioning.

Isolates clean human vocals (vocals.wav) from untouched background music, ambience,
and sound effects (background.wav), then cleans vocals via 70 Hz Butterworth high-pass
filtering and stationary spectral noise reduction before voice cloning.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from typing import Optional

import librosa
import numpy as np
import soundfile as sf
from scipy import signal

from core.media_io import patch_torchaudio_soundfile

BG_SR = 44100


def _source_signature(audio_path: Path) -> dict[str, object]:
    st = audio_path.stat()
    return {"source": str(audio_path.resolve()), "size": st.st_size, "mtime": st.st_mtime}


def apply_highpass(y: np.ndarray, sr: int, cutoff_hz: float = 70.0) -> np.ndarray:
    """Remove DC offset and sub-vocal rumble (<70 Hz) with zero phase distortion."""
    if len(y) < 32 or sr <= cutoff_hz * 2.2:
        return y.astype(np.float32)
    sos = signal.butter(4, cutoff_hz, btype="highpass", fs=sr, output="sos")
    return signal.sosfiltfilt(sos, y).astype(np.float32)


def reduce_stationary_noise(y: np.ndarray, sr: int, strength: float = 0.25) -> tuple[np.ndarray, bool]:
    """
    Remove mild background hiss from separated vocals without eating breath/consonants.
    Uses `noisereduce` when available, falling back cleanly to a soft FFT noise floor gate.
    """
    try:
        import noisereduce as nr

        cleaned = nr.reduce_noise(y=y, sr=sr, stationary=True, prop_decrease=strength)
        return cleaned.astype(np.float32), True
    except ImportError:
        pass
    except Exception:
        pass

    # Pure SciPy soft spectral gate fallback
    try:
        n_fft = 1024
        hop = 256
        S = librosa.stft(y, n_fft=n_fft, hop_length=hop)
        mag = np.abs(S)
        phase = np.angle(S)
        noise_profile = np.percentile(mag, 15, axis=1, keepdims=True)
        mask = np.clip((mag - noise_profile * (1.2 + strength)) / (mag + 1e-8), 0.15, 1.0)
        cleaned = librosa.istft(mag * mask * np.exp(1j * phase), hop_length=hop, length=len(y))
        return cleaned.astype(np.float32), False
    except Exception:
        return y.astype(np.float32), False


def condition_vocal_stem(
    vocals_wav: Path,
    clean_out_wav: Optional[Path] = None,
    target_sr: int = 22050,
    use_denoise: bool = True,
    denoise_strength: float = 0.25,
) -> tuple[np.ndarray, int, bool]:
    """Load separated vocals, high-pass @ 70 Hz, denoise, and peak-normalize cleanly."""
    y, sr = librosa.load(str(vocals_wav), sr=target_sr, mono=True)
    if y.size == 0:
        raise ValueError(f"Vocal stem is empty: {vocals_wav}")

    y = apply_highpass(y, sr, cutoff_hz=70.0)
    denoised = False
    if use_denoise:
        y, denoised = reduce_stationary_noise(y, sr, strength=denoise_strength)

    peak = float(np.max(np.abs(y))) or 1.0
    y = (y / peak * 0.95).astype(np.float32)

    if clean_out_wav is not None:
        clean_out_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(clean_out_wav), y, sr)

    return y, sr, denoised


def separate_audio_stems(
    source_wav: Path,
    work_dir: Path,
    model_name: str = "htdemucs",
    preserve_bgm: bool = True,
) -> tuple[Path, Optional[Path]]:
    """
    Separate master audio into `vocals.wav` and `background.wav` (44.1 kHz stereo float)
    using Demucs. Cached on disk keyed by source file signature.
    """
    patch_torchaudio_soundfile()
    source_wav = Path(source_wav).resolve()
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    vocals_path = work_dir / "vocals.wav"
    bg_path = work_dir / "background.wav"
    sig_path = work_dir / "stems_signature.json"

    if not preserve_bgm:
        y, sr = librosa.load(str(source_wav), sr=BG_SR, mono=False)
        if y.ndim == 1:
            y = np.stack([y, y])
        sf.write(str(vocals_path), y.T, BG_SR, subtype="FLOAT")
        return vocals_path, None

    sig = {**_source_signature(source_wav), "model": model_name}
    if vocals_path.is_file() and bg_path.is_file() and sig_path.is_file():
        try:
            if json.loads(sig_path.read_text(encoding="utf-8")) == sig:
                print("[AudioSeparator] Using cached Demucs stems.")
                return vocals_path, bg_path
        except Exception:
            pass

    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    print(f"[AudioSeparator] Separating stems with Demucs ({model_name})...")
    orig_load = torch.load
    torch.load = lambda *a, **k: orig_load(*a, **{**k, "weights_only": k.get("weights_only", False)})
    try:
        try:
            model = get_model(model_name)
        except Exception:
            model = get_model("htdemucs")
    finally:
        torch.load = orig_load

    model.eval()
    m_sr = int(model.samplerate)
    y, _ = librosa.load(str(source_wav), sr=m_sr, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y])
    elif y.shape[0] == 1:
        y = np.repeat(y, 2, axis=0)
    else:
        y = y[:2]

    wav = torch.from_numpy(np.ascontiguousarray(y)).float()
    std = float(wav.mean(0).std()) or 1.0
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with torch.no_grad():
        sources = apply_model(model, (wav / std)[None], device=device, split=True, overlap=0.25, progress=False)[0] * std

    names = list(model.sources)
    v_idx = names.index("vocals")
    vocals = sources[v_idx]
    background = sum(sources[i] for i in range(len(names)) if i != v_idx)

    del model, sources, wav
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    for out_p, tensor in ((vocals_path, vocals), (bg_path, background)):
        arr = tensor.cpu().numpy().astype(np.float32)
        if m_sr != BG_SR:
            arr = librosa.resample(arr, orig_sr=m_sr, target_sr=BG_SR)
        sf.write(str(out_p), arr.T, BG_SR, subtype="FLOAT")

    del vocals, background
    gc.collect()
    sig_path.write_text(json.dumps(sig, indent=2), encoding="utf-8")
    print(f"[AudioSeparator] Saved clean stems: {vocals_path.name}, {bg_path.name}")
    return vocals_path, bg_path
