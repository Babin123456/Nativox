"""
media_io.py — Standalone FFmpeg/FFprobe discovery, media probing, and TorchAudio shims.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Optional

_TORCHAUDIO_PATCHED = False


def patch_torchaudio_soundfile() -> None:
    """
    Route torchaudio.load / save through soundfile on Windows so TorchAudio 2.9+
    does not fail looking for external torchcodec FFmpeg shared DLLs.
    """
    global _TORCHAUDIO_PATCHED
    if _TORCHAUDIO_PATCHED:
        return
    try:
        import soundfile as sf
        import torch
        import torchaudio

        def _safe_load(
            uri: Any,
            frame_offset: int = 0,
            num_frames: int = -1,
            normalize: bool = True,
            channels_first: bool = True,
            **kwargs: Any,
        ):
            data, sr = sf.read(
                str(uri),
                dtype="float32",
                start=frame_offset,
                frames=num_frames if num_frames > 0 else -1,
            )
            tensor = torch.from_numpy(data)
            if tensor.ndim == 1:
                tensor = tensor.unsqueeze(0)
            elif tensor.ndim == 2 and channels_first:
                tensor = tensor.t()
            return tensor, sr

        def _safe_save(
            uri: Any,
            src: Any,
            sample_rate: int,
            channels_first: bool = True,
            **kwargs: Any,
        ) -> None:
            if isinstance(src, torch.Tensor):
                src = src.detach().cpu().numpy()
            if channels_first and src.ndim > 1:
                src = src.T
            sf.write(str(uri), src, sample_rate)

        torchaudio.load = _safe_load  # type: ignore[assignment]
        torchaudio.save = _safe_save  # type: ignore[assignment]
        _TORCHAUDIO_PATCHED = True
    except Exception:
        pass


def find_ffmpeg() -> str:
    """Locate ffmpeg executable across PATH and Windows WinGet package cache."""
    bin_path = shutil.which("ffmpeg")
    if bin_path and os.path.exists(bin_path):
        return bin_path

    winget = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    if winget.exists():
        matches = list(winget.glob("**/ffmpeg.exe"))
        if matches:
            return str(matches[0])

    raise FileNotFoundError(
        "FFmpeg executable not found on PATH. Install via `winget install Gyan.FFmpeg` "
        "(Windows), `brew install ffmpeg` (macOS), or `apt install ffmpeg` (Linux)."
    )


def find_ffprobe() -> str:
    """Locate ffprobe executable alongside ffmpeg or on PATH."""
    bin_path = shutil.which("ffprobe")
    if bin_path and os.path.exists(bin_path):
        return bin_path

    ffmpeg_path = Path(find_ffmpeg())
    candidate = ffmpeg_path.parent / ("ffprobe.exe" if os.name == "nt" else "ffprobe")
    if candidate.exists():
        return str(candidate)

    raise FileNotFoundError("FFprobe executable not found alongside FFmpeg.")


def probe_video(video_path: Path) -> dict[str, Any]:
    """Return container metadata: duration, width, height, fps, total_frames, codecs."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    ffprobe = find_ffprobe()
    cmd = [
        ffprobe, "-v", "quiet",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)

    fmt = data.get("format", {})
    duration = float(fmt.get("duration") or 0.0)
    video_stream = None
    audio_stream = None
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video" and video_stream is None:
            video_stream = stream
        elif stream.get("codec_type") == "audio" and audio_stream is None:
            audio_stream = stream

    if video_stream is None:
        raise ValueError(f"File '{video_path.name}' contains no video stream.")

    width = int(video_stream.get("width") or 0)
    height = int(video_stream.get("height") or 0)
    def _parse_rate(rate_val: Any) -> float:
        s = str(rate_val or "0/1")
        try:
            if "/" in s:
                n, d = s.split("/", 1)
                return float(n) / float(d) if float(d or 0) > 0 else 0.0
            return float(s)
        except Exception:
            return 0.0

    r_fps = _parse_rate(video_stream.get("r_frame_rate"))
    avg_fps = _parse_rate(video_stream.get("avg_frame_rate"))
    # Mobile/VFR MP4 files often carry a 90000 timebase in r_frame_rate; prefer avg_frame_rate when abnormal
    if 0 < avg_fps <= 120.0 and (r_fps <= 0 or r_fps > 120.0):
        fps = avg_fps
    elif 0 < r_fps <= 120.0:
        fps = r_fps
    elif avg_fps > 0:
        fps = avg_fps
    else:
        fps = 25.0

    nb_frames = int(video_stream.get("nb_frames") or 0)
    if nb_frames <= 0 and duration > 0:
        nb_frames = int(round(duration * fps))

    return {
        "path": str(video_path),
        "filename": video_path.name,
        "duration": duration,
        "width": width,
        "height": height,
        "fps": round(fps, 4),
        "total_frames": nb_frames,
        "has_audio": audio_stream is not None,
        "video_codec": video_stream.get("codec_name", "unknown"),
        "audio_codec": audio_stream.get("codec_name", "") if audio_stream else "",
        "size_mb": round(video_path.stat().st_size / 1_048_576, 2),
    }


def probe_frame_pts(video_path: Path) -> Optional[list[float]]:
    """Return relative per-frame PTS timestamps [0.0, ...] in seconds using FFprobe, or None on error."""
    try:
        ffprobe = find_ffprobe()
        cmd = [
            ffprobe, "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "frame=pts_time",
            "-of", "csv=p=0",
            str(video_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if res.returncode != 0:
            return None
        pts = [float(x.strip().rstrip(",")) for x in res.stdout.splitlines() if x.strip().rstrip(",")]
        if len(pts) < 2:
            return None
        t0 = pts[0]
        return [max(0.0, t - t0) for t in pts]
    except Exception:
        return None


def extract_master_wav(video_path: Path, output_wav: Path, sr: int = 44100, channels: int = 2) -> Path:
    """Demux audio from source video into lossless PCM WAV synchronized to video PTS=0."""
    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg()
    ffprobe = find_ffprobe()

    # Probe audio-vs-video container start_time offset (mobile/edited MP4s often shift audio +100-300ms)
    offset_s = 0.0
    try:
        pr = subprocess.run(
            [ffprobe, "-v", "quiet", "-print_format", "json", "-show_streams", str(video_path)],
            capture_output=True,
            text=True,
        )
        if pr.returncode == 0:
            streams = json.loads(pr.stdout).get("streams", [])
            v_st = next((float(s.get("start_time") or 0.0) for s in streams if s.get("codec_type") == "video"), 0.0)
            a_st = next((float(s.get("start_time") or 0.0) for s in streams if s.get("codec_type") == "audio"), 0.0)
            offset_s = a_st - v_st
    except Exception:
        offset_s = 0.0

    cmd = [
        ffmpeg, "-y",
        "-i", str(video_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", str(sr),
        "-ac", str(channels),
        str(output_wav),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not output_wav.exists() or output_wav.stat().st_size < 128:
        raise RuntimeError(f"FFmpeg audio extraction failed: {res.stderr[-400:]}")

    if 0.004 < abs(offset_s) < 5.0:
        import numpy as np
        import soundfile as sf

        y_w, s_w = sf.read(str(output_wav), dtype="float32", always_2d=True)
        shift_n = int(round(offset_s * s_w))
        if shift_n > 0:
            pad = np.zeros((shift_n, y_w.shape[1]), dtype=np.float32)
            y_w = np.vstack([pad, y_w])
        elif shift_n < 0 and abs(shift_n) < len(y_w):
            y_w = y_w[abs(shift_n):, :]
        sf.write(str(output_wav), y_w, s_w, subtype="PCM_16")
        print(f"[MediaIO] Aligned audio stream offset {offset_s * 1000.0:+.1f}ms cleanly to video frame 0.")

    return output_wav


def remux_video_with_audio(
    video_path: Path,
    audio_path: Path,
    output_path: Path,
    duration: Optional[float] = None,
) -> Path:
    """Replace video's audio stream via fast byte-exact video copy and AAC encoding."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg()
    cmd = [
        ffmpeg, "-y",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
    ]
    if duration and duration > 0:
        cmd.extend(["-t", f"{duration:.4f}"])
    else:
        cmd.append("-shortest")
    cmd.append(str(output_path))

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not output_path.exists():
        raise RuntimeError(f"FFmpeg remux failed: {res.stderr[-500:]}")
    return output_path
