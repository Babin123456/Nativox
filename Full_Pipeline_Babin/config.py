"""
Configuration dataclasses and global defaults for Full_Pipeline_Babin.

Designed to scale cleanly from short 5-second clips to 1-5 minute movie scenes
with bounded RAM usage, speaker-independent voice profiling, and shot-safe lip-sync.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
GFPGAN_WEIGHTS_DIR = BASE_DIR / "gfpgan" / "weights"
OUTPUTS_DIR = BASE_DIR / "outputs"
WORK_DIR = BASE_DIR / "work"
TEMPLATES_DIR = BASE_DIR / "templates"

TargetLang = Literal["hi", "bn"]
DubbingStyle = Literal["natural", "formal"]
VoiceMode = Literal["auto", "xtts", "openvoice", "fast"]
SpeakerMode = Literal["auto", "single"]
EnhanceMode = Literal["auto", "fast", "gfpgan", "off"]

SUPPORTED_TARGET_LANGUAGES: dict[str, dict[str, str]] = {
    "hi": {
        "name": "Hindi",
        "native_name": "हिन्दी",
        "edge_male": "hi-IN-MadhurNeural",
        "edge_female": "hi-IN-SwaraNeural",
        "xtts_code": "hi",
    },
    "bn": {
        "name": "Bengali",
        "native_name": "বাংলা",
        "edge_male": "bn-IN-BashkarNeural",
        "edge_female": "bn-IN-TanishaaNeural",
        "xtts_code": "hi",  # Fallback only; auto mode routes Bengali to Edge-TTS + OpenVoice V2
    },
}


@dataclass
class PipelineConfig:
    """Runtime configuration for a dubbing + lip-sync job."""

    input_video: Path
    target_lang: str = "hi"
    output_video: Optional[Path] = None
    work_dir: Optional[Path] = None

    # Voice & expression controls
    voice_mode: str = "auto"        # auto | xtts | openvoice | fast
    multi_speaker: str = "auto"     # auto | single
    xtts_candidates: int = 2        # best-of-N takes scored by MFCC + F0 distance
    xtts_temperature: float = 0.65  # conservative temperature preserves original speaker identity

    # ASR & separation controls
    source_lang: str = "en"
    dubbing_style: str = "natural"  # natural (Movie Hinglish/Banglish) | formal (pure target translation)
    whisper_model: str = "small"    # small gives higher movie-scene accuracy than base
    demucs_model: str = "htdemucs"
    preserve_bgm: bool = True

    # Lip-sync & visual enhancement controls
    lipsync_enabled: bool = True
    enhance_face: bool = True
    enhance_mode: str = "auto"      # auto (GFPGAN on CUDA, fast luma-sharpen on CPU) | fast | gfpgan | off
    resize_factor: int = 0          # 0 = auto (downscale detection to <=320px on CPU / <=720px on CUDA)
    chunk_frames: int = 48          # bounded streaming window for low RAM and responsive progress
    smooth_mask_alpha: float = 0.70

    # Diagnostics & execution
    run_qa: bool = True
    dry_run: bool = False

    def __post_init__(self) -> None:
        self.input_video = Path(self.input_video).resolve()
        self.target_lang = (self.target_lang or "hi").strip().lower()
        if self.target_lang not in SUPPORTED_TARGET_LANGUAGES:
            raise ValueError(
                f"Unsupported target language '{self.target_lang}'. Supported: {list(SUPPORTED_TARGET_LANGUAGES)}"
            )
        if self.work_dir is None:
            self.work_dir = WORK_DIR / self.input_video.stem
        self.work_dir = Path(self.work_dir).resolve()
        if self.output_video is None:
            self.output_video = OUTPUTS_DIR / f"{self.input_video.stem}_dubbed_{self.target_lang}.mp4"
        self.output_video = Path(self.output_video).resolve()
