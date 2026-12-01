# Security Policy

## Supported Versions

Security updates and bug fixes are actively maintained for the flagship standalone studio and core repository:

| Component | Version / Status | Supported |
| :--- | :--- | :---: |
| `Full_Pipeline_Babin/` | Latest (`main`) | ✅ |
| `Dubbing_Babin/` | Legacy / Research | ⚠️ Best-effort |
| `Dubbing/` & `LipSync_Babin/` | Legacy / Research | ❌ |

---

## Reporting a Vulnerability

If you discover a security vulnerability in **Nativox** (such as arbitrary file write, command injection via media filenames, path traversal in the web studio, or unsafe deserialization), please report it responsibly:

1. **Do not** open a public GitHub issue with exploit details.
2. **Email / Private Advisory**: Open a [GitHub Security Advisory](https://github.com/sagnikkkkkkkk/Nativox/security/advisories/new) on the repository with:
   - A clear description of the issue and affected component (`Full_Pipeline_Babin/app.py`, `core/media_io.py`, etc.).
   - Steps to reproduce or a minimal proof-of-concept.
   - Potential impact assessment.
3. **Response Timeline**: We aim to acknowledge reports within **48 hours** and provide a fix or mitigation plan within **7 business days**.

---

## Security & Privacy Practices

- **Local-First Processing**: `Full_Pipeline_Babin` processes video, audio stems (`vocals.wav`, `background.wav`), speaker profiles, and lip-sync frames locally on your machine.
- **No Hardcoded Credentials**: The pipeline requires zero paid cloud API keys; never commit `.env` files, HuggingFace tokens, or private media samples.
- **Upload & Path Safety**: `Full_Pipeline_Babin/app.py` enforces upload size limits (`1500 MB`) and isolates per-job artifacts under `work/<job_id>/` and `outputs/`.
- **Model Weights**: Only download weights from verified official sources via `setup_models.py` (Wav2Lip, S3FD, GFPGAN v1.4, OpenVoice V2, Demucs, Faster-Whisper).

---

## Responsible Use

Nativox performs neural voice cloning and facial lip synchronization. Users must ensure they have explicit permission or rights to the source audio/video before dubbing, and must not use this software for impersonation, fraud, or non-consensual synthetic media.
