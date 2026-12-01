"""
setup_models.py — Standalone Model & Repository Bootstrapper for Full_Pipeline_Babin.

Downloads and configures everything required inside Full_Pipeline_Babin/ so the
directory operates 100% independently of any other folder in the repository:
  1. Wav2Lip repository + librosa/PyTorch compatibility patches
  2. OpenVoice repository (ToneColorConverter runtime)
  3. Neural weights:
       - Wav2Lip GAN (wav2lip_gan.pth)
       - S3FD Face Detector (s3fd.pth)
       - GFPGAN v1.4 + FaceXLib ResNet50 + ParseNet
       - OpenVoice V2 Converter (checkpoint.pth + config.json)

Note: Faster-Whisper and Demucs/XTTS v2 weights download automatically on first use
into standard local caches (~/.cache/huggingface, ~/AppData/Local/tts).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

CHECKPOINTS: dict[str, dict[str, object]] = {
    "wav2lip_gan": {
        "url": "https://huggingface.co/Akash0423/Wav2Lip/resolve/main/wav2lip_gan.pth",
        "dest": ROOT_DIR / "models" / "wav2lip" / "checkpoints" / "wav2lip_gan.pth",
        "local_seeds": [
            ROOT_DIR.parent / "LipSync_Babin" / "models" / "wav2lip" / "checkpoints" / "wav2lip_gan.pth",
        ],
        "min_bytes": 100_000_000,
        "description": "Wav2Lip GAN Checkpoint (Lip Synchronization)",
    },
    "s3fd_detector": {
        "url": "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316842.pth",
        "dest": ROOT_DIR / "models" / "wav2lip" / "face_detection" / "detection" / "sfd" / "s3fd.pth",
        "local_seeds": [
            ROOT_DIR.parent / "LipSync_Babin" / "models" / "wav2lip" / "face_detection" / "detection" / "sfd" / "s3fd.pth",
        ],
        "min_bytes": 50_000_000,
        "description": "S3FD Face Detector Weights",
    },
    "gfpgan_v14": {
        "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
        "dest": ROOT_DIR / "gfpgan" / "weights" / "GFPGANv1.4.pth",
        "local_seeds": [
            ROOT_DIR.parent / "LipSync_Babin" / "gfpgan" / "weights" / "GFPGANv1.4.pth",
        ],
        "min_bytes": 100_000_000,
        "description": "GFPGAN v1.4 Face Restoration Weights",
    },
    "detection_resnet50": {
        "url": "https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth",
        "dest": ROOT_DIR / "gfpgan" / "weights" / "detection_Resnet50_Final.pth",
        "local_seeds": [
            ROOT_DIR.parent / "LipSync_Babin" / "gfpgan" / "weights" / "detection_Resnet50_Final.pth",
            ROOT_DIR.parent / "Dub_with_LipSync" / "gfpgan" / "weights" / "detection_Resnet50_Final.pth",
        ],
        "min_bytes": 50_000_000,
        "description": "FaceXLib ResNet50 Face Detection Weights",
    },
    "parsing_parsenet": {
        "url": "https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth",
        "dest": ROOT_DIR / "gfpgan" / "weights" / "parsing_parsenet.pth",
        "local_seeds": [
            ROOT_DIR.parent / "LipSync_Babin" / "gfpgan" / "weights" / "parsing_parsenet.pth",
            ROOT_DIR.parent / "Dub_with_LipSync" / "gfpgan" / "weights" / "parsing_parsenet.pth",
        ],
        "min_bytes": 40_000_000,
        "description": "FaceXLib ParseNet Facial Parsing Weights",
    },
    "openvoice_v2_config": {
        "url": "https://huggingface.co/myshell-ai/OpenVoiceV2/resolve/main/converter/config.json",
        "dest": ROOT_DIR / "models" / "openvoice" / "checkpoints_v2" / "converter" / "config.json",
        "local_seeds": [],
        "min_bytes": 500,
        "description": "OpenVoice V2 Tone Color Converter Config",
    },
    "openvoice_v2_ckpt": {
        "url": "https://huggingface.co/myshell-ai/OpenVoiceV2/resolve/main/converter/checkpoint.pth",
        "dest": ROOT_DIR / "models" / "openvoice" / "checkpoints_v2" / "converter" / "checkpoint.pth",
        "local_seeds": [],
        "min_bytes": 50_000_000,
        "description": "OpenVoice V2 Tone Color Converter Checkpoint (~131 MB)",
    },
}


def download_or_seed_file(
    url: str,
    dest_path: Path,
    description: str,
    local_seeds: list[Path] | None = None,
    min_bytes: int = 1024,
    allow_local_seed: bool = True,
) -> bool:
    """Ensure checkpoint file exists at dest_path via existing copy, local seed, or HTTP download."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size >= min_bytes:
        print(f"[OK] {description} -> {dest_path.relative_to(ROOT_DIR)}")
        return True

    if allow_local_seed and local_seeds:
        for seed in local_seeds:
            if seed.exists() and seed.stat().st_size >= min_bytes:
                print(f"[Copy] Seeding {description} from local cache -> {dest_path.relative_to(ROOT_DIR)}")
                shutil.copy2(str(seed), str(dest_path))
                return True

    print(f"\n[Downloading] {description}")
    print(f"  URL  : {url}")
    print(f"  Dest : {dest_path}")

    def _hook(block_num: int, block_size: int, total_size: int) -> None:
        if total_size > 0:
            done = min(total_size, block_num * block_size)
            pct = done * 100.0 / total_size
            sys.stdout.write(
                f"\r  Progress: {pct:5.1f}% [{done / 1048576:6.1f} / {total_size / 1048576:6.1f} MB]"
            )
            sys.stdout.flush()

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open("wb") as out_f:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            while chunk := resp.read(1024 * 1024):
                out_f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded * 100.0 / total
                    sys.stdout.write(
                        f"\r  Progress: {pct:5.1f}% [{downloaded / 1048576:6.1f} / {total / 1048576:6.1f} MB]"
                    )
                    sys.stdout.flush()
        print("\n  [Done]")
        tmp_path.replace(dest_path)
        return True
    except Exception as exc:
        print(f"\n  [Error] Failed downloading {description}: {exc}")
        tmp_path.unlink(missing_ok=True)
        return False


def _patch_wav2lip_tree(wav2lip_dir: Path) -> None:
    """Apply Python 3.11 / librosa>=0.10 / PyTorch>=2.6 fixes inside models/wav2lip."""
    audio_py = wav2lip_dir / "audio.py"
    if audio_py.exists():
        content = audio_py.read_text(encoding="utf-8")
        old_pos = "return librosa.filters.mel(hp.sample_rate, hp.n_fft, n_mels=hp.num_mels,"
        new_kw = "return librosa.filters.mel(sr=hp.sample_rate, n_fft=hp.n_fft, n_mels=hp.num_mels,"
        if old_pos in content and "sr=hp.sample_rate" not in content:
            audio_py.write_text(content.replace(old_pos, new_kw), encoding="utf-8")

    sfd_py = wav2lip_dir / "face_detection" / "detection" / "sfd" / "sfd_detector.py"
    if sfd_py.exists():
        content = sfd_py.read_text(encoding="utf-8")
        old_load = "model_weights = torch.load(path_to_detector)"
        new_load = "model_weights = torch.load(path_to_detector, map_location=device, weights_only=False)"
        if old_load in content:
            sfd_py.write_text(content.replace(old_load, new_load), encoding="utf-8")


def ensure_wav2lip_repo(allow_local_seed: bool = True) -> bool:
    """Clone or seed Rudrabha/Wav2Lip cleanly inside models/wav2lip."""
    wav2lip_dir = ROOT_DIR / "models" / "wav2lip"
    if (wav2lip_dir / "models" / "wav2lip.py").exists():
        _patch_wav2lip_tree(wav2lip_dir)
        print(f"[OK] Wav2Lip source present -> {wav2lip_dir.relative_to(ROOT_DIR)}")
        return True

    sibling_repo = ROOT_DIR.parent / "LipSync_Babin" / "models" / "wav2lip"
    if allow_local_seed and (sibling_repo / "models" / "wav2lip.py").exists():
        print("[Copy] Copying Wav2Lip source tree into Full_Pipeline_Babin/models/wav2lip ...")
        ignore = shutil.ignore_patterns(".git", "__pycache__", "*.pth", "*.mp4", "temp/*", "results/*")
        shutil.copytree(sibling_repo, wav2lip_dir, ignore=ignore, dirs_exist_ok=True)
        (wav2lip_dir / "temp").mkdir(exist_ok=True)
        (wav2lip_dir / "results").mkdir(exist_ok=True)
        _patch_wav2lip_tree(wav2lip_dir)
        return True

    print("[Cloning] Rudrabha/Wav2Lip repository ...")
    wav2lip_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/Rudrabha/Wav2Lip.git", str(wav2lip_dir)], check=True)
        _patch_wav2lip_tree(wav2lip_dir)
        return True
    except Exception as exc:
        print(f"[Error] Could not clone Wav2Lip: {exc}")
        return False


def ensure_openvoice_repo() -> bool:
    """Clone myshell-ai/OpenVoice cleanly into models/openvoice/OpenVoice."""
    ov_dir = ROOT_DIR / "models" / "openvoice" / "OpenVoice"
    if (ov_dir / "openvoice" / "api.py").exists():
        print(f"[OK] OpenVoice V2 source present -> {ov_dir.relative_to(ROOT_DIR)}")
        return True

    print("[Cloning] myshell-ai/OpenVoice repository (lightweight converter runtime) ...")
    ov_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/myshell-ai/OpenVoice.git", str(ov_dir)],
            check=True,
        )
        return True
    except Exception as exc:
        print(f"[Warning] Could not clone OpenVoice repo ({exc}). Bengali/OpenVoice mode will fall back to Praat PSOLA.")
        return False


def verify_setup() -> dict[str, bool]:
    """Verify all local weights and repos exist."""
    status = {
        "wav2lip_repo": (ROOT_DIR / "models" / "wav2lip" / "models" / "wav2lip.py").exists(),
        "openvoice_repo": (ROOT_DIR / "models" / "openvoice" / "OpenVoice" / "openvoice" / "api.py").exists(),
    }
    for key, spec in CHECKPOINTS.items():
        dest: Path = spec["dest"]  # type: ignore[assignment]
        min_b: int = spec["min_bytes"]  # type: ignore[assignment]
        status[key] = dest.exists() and dest.stat().st_size >= min_b
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description="Setup standalone models for Full_Pipeline_Babin")
    parser.add_argument("--no-local-seed", action="store_true", help="Force downloading directly from upstream URLs")
    parser.add_argument("--verify", action="store_true", help="Verify installed assets only without downloading")
    args = parser.parse_args()

    if args.verify:
        status = verify_setup()
        for k, ok in status.items():
            print(f"  [{'OK' if ok else 'MISSING'}] {k}")
        sys.exit(0 if all(status.values()) else 1)

    print("=================================================================")
    print("   Nativox Full_Pipeline_Babin — Standalone Model Installer      ")
    print("=================================================================")

    allow_seed = not args.no_local_seed
    ensure_wav2lip_repo(allow_local_seed=allow_seed)
    ensure_openvoice_repo()

    ok_count = 0
    for key, spec in CHECKPOINTS.items():
        ok = download_or_seed_file(
            url=str(spec["url"]),
            dest_path=spec["dest"],  # type: ignore[arg-type]
            description=str(spec["description"]),
            local_seeds=spec["local_seeds"],  # type: ignore[arg-type]
            min_bytes=int(spec["min_bytes"]),  # type: ignore[arg-type]
            allow_local_seed=allow_seed,
        )
        if ok:
            ok_count += 1

    print("\n=================================================================")
    print(f"   Setup Summary: {ok_count}/{len(CHECKPOINTS)} checkpoints ready.")
    print("   Launch Web UI:  python app.py")
    print("   Run via CLI:    python pipeline.py --input clip.mp4 --lang hi")
    print("=================================================================")


if __name__ == "__main__":
    main()
