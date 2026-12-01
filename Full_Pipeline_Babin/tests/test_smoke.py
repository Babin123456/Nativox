"""
Standalone unit & integration smoke tests for Full_Pipeline_Babin.

Run inside Full_Pipeline_Babin/:
    .venv/Scripts/python.exe -m pytest tests/test_smoke.py -v
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import app
from config import PipelineConfig
from core.audio_separator import apply_highpass, reduce_stationary_noise
from core.audio_timeline import assemble_master_audio, merge_intervals
from core.lipsync_engine import SelectiveCompositor, SpeechActivityTimeline, _enhance_mouth_fast
from core.media_io import extract_master_wav, find_ffmpeg, probe_video
from core.transcriber_translator import (
    Utterance,
    _looks_like_asr_gibberish,
    _polish_dubbing_translation,
    _prepare_dubbing_source,
    _trim_filler_verbosity,
    detect_preserved_word_intervals,
    group_utterances,
    refine_utterance_acoustics,
)
from core.voice_profiler import SpeakerVoiceProfile, _cluster_speakers_if_distinct, estimate_pitch_stats
from core.voice_synthesizer import _insert_internal_pauses, _load_openvoice_converter


def test_config_validation(tmp_path: Path):
    dummy = tmp_path / "demo.mp4"
    dummy.write_bytes(b"fake")
    cfg = PipelineConfig(input_video=dummy, target_lang="bn")
    assert cfg.target_lang == "bn"
    assert cfg.source_lang == "en"
    assert cfg.dubbing_style == "natural"
    assert cfg.enhance_mode == "auto"
    assert cfg.chunk_frames == 48
    assert cfg.output_video.name.endswith("_dubbed_bn.mp4")

    with pytest.raises(ValueError):
        PipelineConfig(input_video=dummy, target_lang="xx")


def test_utterance_grouping_preserves_pauses():
    raw = [
        {"start": 1.2, "end": 2.4, "text": "Hello everyone"},
        {"start": 2.55, "end": 3.8, "text": "welcome back."},
        {"start": 5.6, "end": 7.1, "text": "Let's test a long pause."},
    ]
    grouped = group_utterances(raw)
    assert len(grouped) == 2
    assert grouped[0].start_s == 1.2
    assert grouped[0].end_s == 3.8
    assert "Hello everyone welcome back." == grouped[0].source_text
    assert grouped[1].start_s == 5.6


def test_filler_trim_hindi_and_bengali():
    hi_tr = _trim_filler_verbosity("वास्तव में यह बहुत अच्छा है", "hi", max_chars=12)
    assert "वास्तव में" not in hi_tr
    bn_tr = _trim_filler_verbosity("আসলে এটি খুব সুন্দর", "bn", max_chars=8)
    assert "আসলে" not in bn_tr


def test_audio_dsp_conditioning():
    sr = 22050
    t = np.linspace(0, 1.0, sr, endpoint=False)
    sig = (0.3 * np.sin(2 * np.pi * 220 * t) + 0.05 * np.sin(2 * np.pi * 20 * t)).astype(np.float32)
    hp = apply_highpass(sig, sr, cutoff_hz=70.0)
    assert hp.shape == sig.shape
    clean, _ = reduce_stationary_noise(hp, sr)
    assert clean.shape == sig.shape
    assert np.isfinite(clean).all()


def test_speaker_clustering_keeps_single_speaker_stable():
    feats = [
        {"mfcc": np.ones(20), "f0_med": 140.0},
        {"mfcc": np.ones(20) * 1.02, "f0_med": 146.0},
        {"mfcc": np.ones(20) * 0.99, "f0_med": 138.0},
        {"mfcc": np.ones(20) * 1.01, "f0_med": 144.0},
    ]
    ids = _cluster_speakers_if_distinct(feats, [3.0, 3.0, 3.0, 3.0], multi_speaker_mode="auto")
    assert set(ids) == {"SPEAKER_00"}


def test_timeline_assembly_and_intervals(tmp_path: Path):
    sr = 24000
    ref_wav = tmp_path / "ref.wav"
    t = np.linspace(0, 1.2, int(1.2 * sr), endpoint=False)
    sf.write(str(ref_wav), (0.25 * np.sin(2 * np.pi * 160 * t)).astype(np.float32), sr)

    seg_wav = tmp_path / "utt0.wav"
    sf.write(str(seg_wav), (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32), sr)

    profile = SpeakerVoiceProfile(
        speaker_id="SPEAKER_00",
        gender="male",
        f0_median_hz=150.0,
        f0_std_semitones=2.0,
        speech_loudness_db=-18.0,
        spectral_centroid_hz=1500.0,
        mfcc_mean=[0.0] * 20,
        clips_dir=tmp_path,
        reference_wav=ref_wav,
        clip_paths=[ref_wav],
        praat_metrics={},
    )
    utt = Utterance(index=0, start_s=1.0, end_s=2.2, source_text="Hello", translated_text="नमस्ते")
    d16, master, ivs = assemble_master_audio([(utt, seg_wav)], {"SPEAKER_00": profile}, None, 4.0, tmp_path)
    assert d16.exists()
    assert master.exists()
    assert len(ivs) == 1
    assert ivs[0][0] >= 0.9 and ivs[0][1] <= 2.4

    # Leading second must remain digital silence
    y16, sr16 = sf.read(str(d16))
    assert np.max(np.abs(y16[: int(0.8 * sr16)])) < 1e-4


def test_selective_compositor_and_nonface_fallback():
    comp = SelectiveCompositor()
    orig = np.full((120, 120, 3), 50, dtype=np.uint8)
    gen = np.full((120, 120, 3), 200, dtype=np.uint8)
    # Without landmarks or bbox, compositor preserves orig frame pixel-exact
    out = comp.composite(orig, gen, fallback_box=None)
    assert np.array_equal(out, orig)
    # With bbox fallback, upper region [0:50] stays closer to orig while mouth changes
    out_fb = comp.composite(orig, gen, fallback_box=(20, 100, 20, 100))
    assert out_fb.shape == orig.shape
    sharp = _enhance_mouth_fast(orig, gen, (20, 100, 20, 100))
    assert sharp.shape == orig.shape and np.array_equal(sharp[:20], gen[:20])
    comp.close()
    assert _load_openvoice_converter() is not None
    assert SpeechActivityTimeline.is_speaking(1.5, [(1.0, 2.0)])
    assert not SpeechActivityTimeline.is_speaking(0.5, [(1.0, 2.0)])


def test_ffmpeg_probe_and_dry_run(tmp_path: Path):
    ffmpeg = find_ffmpeg()
    vid = tmp_path / "sample.mp4"
    cmd = [
        ffmpeg, "-y",
        "-f", "lavfi", "-i", "color=c=blue:s=320x240:d=1.5",
        "-f", "lavfi", "-i", "sine=frequency=220:duration=1.5",
        "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
        "-pix_fmt", "yuv420p", str(vid),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    info = probe_video(vid)
    assert info["width"] == 320
    assert info["has_audio"] is True
    wav = extract_master_wav(vid, tmp_path / "out.wav")
    assert wav.exists()


def test_web_api_health_and_404():
    client = TestClient(app)
    r = client.get("/")
    assert r.status_code == 200
    h = client.get("/api/health")
    assert h.status_code == 200
    data = h.json()
    assert data["status"] == "ok"
    assert "hi" in data["languages"] and "bn" in data["languages"]
    assert client.get("/api/status/nonexistent").status_code == 404


def test_acoustic_boundary_snap_and_pause_insertion(tmp_path: Path):
    sr = 16000
    t = np.linspace(0.0, 4.0, 4 * sr, endpoint=False)
    wav = np.zeros_like(t, dtype=np.float32)
    # 0.0-0.5s silence, 0.5-1.6s speech, 1.6-2.2s pause (0.6s), 2.2-3.5s speech
    wav[int(0.5 * sr):int(1.6 * sr)] = 0.2 * np.sin(2 * np.pi * 220 * t[int(0.5 * sr):int(1.6 * sr)])
    wav[int(2.2 * sr):int(3.5 * sr)] = 0.2 * np.sin(2 * np.pi * 220 * t[int(2.2 * sr):int(3.5 * sr)])
    vp = tmp_path / "vocals.wav"
    sf.write(str(vp), wav, sr)

    u = Utterance(index=0, start_s=0.0, end_s=4.0, source_text="Part one and part two.")
    refined = refine_utterance_acoustics([u], vp)
    assert refined[0].start_s >= 0.40
    assert refined[0].end_s <= 3.70
    assert len(refined[0].internal_pauses) >= 1
    assert refined[0].active_speech_s is not None and refined[0].active_speech_s < 2.8

    # Test pause insertion inside a two-word synthetic audio signal with a low-energy middle dip
    sr_s = 24000
    ts = np.linspace(0.0, 2.0, 2 * sr_s, endpoint=False)
    synth = 0.25 * np.sin(2 * np.pi * 180 * ts).astype(np.float32)
    synth[int(0.92 * sr_s):int(1.08 * sr_s)] *= 0.02
    u_slot = Utterance(index=0, start_s=0.45, end_s=3.5, source_text="x", internal_pauses=[(0.5, 0.65)])
    paused = _insert_internal_pauses(synth, sr_s, u_slot)
    assert len(paused) > len(synth) + int(0.45 * sr_s)


def test_word_level_sentence_split_and_monotonic_cues():
    raw = [
        {
            "start": 0.1,
            "end": 4.6,
            "text": "Your instructor is a top-gun graduate with experience in",
            "words": [
                {"word": "Your", "start": 0.1, "end": 0.4},
                {"word": "instructor", "start": 0.4, "end": 1.1},
                {"word": "is", "start": 1.1, "end": 1.3},
                {"word": "a", "start": 1.3, "end": 1.5},
                {"word": "top-gun", "start": 1.5, "end": 2.2},
                {"word": "graduate", "start": 2.2, "end": 2.8},
                {"word": "with", "start": 2.8, "end": 3.3},
                {"word": "experience", "start": 3.3, "end": 4.1},
                {"word": "in", "start": 4.1, "end": 4.6},
            ],
        },
        {
            "start": 4.6,
            "end": 8.2,
            "text": "every aspect and is one of the finest pilots",
            "words": [
                {"word": "every", "start": 4.6, "end": 5.0},
                {"word": "aspect", "start": 5.0, "end": 5.6},
                {"word": "and", "start": 5.6, "end": 5.9},
                {"word": "is", "start": 5.9, "end": 6.2},
                {"word": "one", "start": 6.2, "end": 6.5},
                {"word": "of", "start": 6.5, "end": 6.7},
                {"word": "the", "start": 6.7, "end": 6.9},
                {"word": "finest", "start": 6.9, "end": 7.5},
                {"word": "pilots", "start": 7.5, "end": 8.2},
            ],
        },
        {
            "start": 8.2,
            "end": 15.0,
            "text": "this program has produced. I give you Capt. Mitchell. Call sign Maverick.",
            "words": [
                {"word": "this", "start": 8.2, "end": 8.6},
                {"word": "program", "start": 8.6, "end": 9.2},
                {"word": "has", "start": 9.2, "end": 9.6},
                {"word": "produced.", "start": 9.6, "end": 10.4},
                {"word": "I", "start": 10.9, "end": 11.1},
                {"word": "give", "start": 11.1, "end": 11.4},
                {"word": "you", "start": 11.4, "end": 11.7},
                {"word": "Capt.", "start": 11.7, "end": 12.1},
                {"word": "Mitchell.", "start": 12.1, "end": 12.9},
                {"word": "Call", "start": 13.4, "end": 13.8},
                {"word": "sign", "start": 13.8, "end": 14.3},
                {"word": "Maverick.", "start": 14.3, "end": 15.0},
            ],
        },
    ]
    utts = group_utterances(raw)
    assert len(utts) == 3
    assert utts[0].source_text.endswith("this program has produced.")
    assert utts[1].source_text == "I give you Capt. Mitchell."
    assert utts[2].source_text == "Call sign Maverick."
    for a, b in zip(utts, utts[1:]):
        assert a.end_s <= b.start_s
    polished = _polish_dubbing_translation("वह एक शीर्ष बंदूकधारी और कॉल चिह्न वाला पायलट है", "hi")
    assert "टॉप गन" in polished and "कॉल साइन" in polished


def test_deep_baritone_pitch_estimation_avoids_octave_doubling():
    sr = 22050
    t = np.linspace(0.0, 2.0, 2 * sr, endpoint=False)
    # 98 Hz deep voice with prominent 2nd and 3rd harmonics
    y = (0.45 * np.sin(2 * np.pi * 98.0 * t) + 0.55 * np.sin(2 * np.pi * 196.0 * t) + 0.35 * np.sin(2 * np.pi * 294.0 * t)).astype(np.float32)
    med, std_s, vr = estimate_pitch_stats(y, sr, fmin=55.0, fmax=480.0, prior_f0_hz=100.0)
    assert 85.0 <= med <= 112.0
    assert vr > 0.50


def test_timeline_blocks_overlapping_cues(tmp_path: Path):
    sr = 24000
    t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False)
    w0 = tmp_path / "u0.wav"
    w1 = tmp_path / "u1.wav"
    sf.write(str(w0), (0.25 * np.sin(2 * np.pi * 150 * t)).astype(np.float32), sr)
    sf.write(str(w1), (0.25 * np.sin(2 * np.pi * 170 * t)).astype(np.float32), sr)
    profile = SpeakerVoiceProfile(
        speaker_id="SPEAKER_00",
        gender="male",
        f0_median_hz=150.0,
        f0_std_semitones=2.0,
        speech_loudness_db=-18.0,
        spectral_centroid_hz=1400.0,
        mfcc_mean=[0.0] * 20,
        clips_dir=tmp_path,
        reference_wav=w0,
        clip_paths=[w0],
        praat_metrics={},
    )
    # u0 is 2.6s long at 0.5s, overflowing u1's nominal 1.8s start (even after 1.42x speed-up -> ~1.83s):
    # assemble_master_audio must shift u1 right instead of double-adding on top of u0!
    t_long = np.linspace(0, 2.6, int(2.6 * sr), endpoint=False)
    sf.write(str(w0), (0.25 * np.sin(2 * np.pi * 150 * t_long)).astype(np.float32), sr)
    u0 = Utterance(index=0, start_s=0.5, end_s=2.0, source_text="A", translated_text="क")
    u1 = Utterance(index=1, start_s=1.8, end_s=3.4, source_text="B", translated_text="ख")
    d16, _, ivs = assemble_master_audio([(u0, w0), (u1, w1)], {"SPEAKER_00": profile}, None, 5.0, tmp_path)
    assert len(ivs) >= 1
    assert u1.start_s < ivs[-1][1]
    y16, _ = sf.read(str(d16))
    # Peak in overlap window [1.7..2.6] must never exceed 1.4x steady-state segment peak (no 2x overlap mix)
    seg_peak = float(np.percentile(np.abs(y16[int(0.7 * 16000):int(1.4 * 16000)]), 99))
    ov_peak = float(np.max(np.abs(y16[int(1.7 * 16000):int(2.6 * 16000)])))
    assert ov_peak <= seg_peak * 1.45


def test_asr_gibberish_detector_catches_mixed_script_hallucinations():
    assert _looks_like_asr_gibberish([{"text": "बाजा एандी yond लो hangi \ufffd ಈ ಈ ಈ"}])
    assert _looks_like_asr_gibberish([{"text": "ఈ ఈ ఈ ఈ ఈ"}])
    assert not _looks_like_asr_gibberish([{"text": "Hello guys, I am Rohit and this is my project."}])


def test_natural_movie_dubbing_transcreation_style():
    op, body = _prepare_dubbing_source("Hello guys, I am Babin and this is my AI Dabbing project.", "en", style="natural")
    assert op != ""
    assert body.startswith("I am Babin") and "AI dubbing" in body

    nat_hi = _polish_dubbing_translation(
        "मैं बाबिन हूं और यह मेरा प्रोजेक्ट बहुभाषी एआई डबिंग सिस्टम है।",
        "hi",
        source_text="Hello guys, I am Babin and this is my project multilingual AI dubbing system.",
        style="natural",
        opening_pat=op,
    )
    assert nat_hi.startswith("हेलो गाइज़,")
    assert "ये मेरा" in nat_hi
    assert "मल्टीलिंगुअल" in nat_hi

    nat_bn = _polish_dubbing_translation(
        "আমি বাবিন এবং এটি আমার প্রকল্প বহুভাষিক এআই ডাবিং সিস্টেম।",
        "bn",
        source_text="Hello guys, I am Babin and this is my project multilingual AI dubbing system.",
        style="natural",
        opening_pat=op,
    )
    assert nat_bn.startswith("হ্যালো গাইজ,")
    assert "প্রজেক্ট" in nat_bn and "মাল্টিলিঙ্গুয়াল" in nat_bn

    # Formal style must NOT rewrite greeting or colloquialize
    formal_hi = _polish_dubbing_translation(
        "नमस्कार दोस्तों, यह मेरा प्रयास है।",
        "hi",
        source_text="Hello guys, this is my effort.",
        style="formal",
    )
    assert "नमस्कार दोस्तों" in formal_hi and "यह" in formal_hi


def test_universal_same_word_lip_bypass_and_alignment_guards(tmp_path: Path):
    sr = 16000
    t = np.linspace(0, 8.0, 8 * sr, endpoint=False)
    wav = np.zeros_like(t, dtype=np.float32)
    # Active dubbed audio covering [1.5..7.7s]
    wav[int(1.5 * sr):int(7.7 * sr)] = 0.2 * np.sin(2 * np.pi * 160 * t[int(1.5 * sr):int(7.7 * sr)])
    d16 = tmp_path / "dub.wav"
    sf.write(str(d16), wav, sr)

    u = Utterance(
        index=0,
        start_s=1.6,
        end_s=7.6,
        source_text="Hello guys, I am Babin and this is my multilingual AI dubbing system.",
        translated_text="हेलो गाइज़, मैं बाबिन हूं और ये मेरा मल्टीलिंगुअल एआई डबिंग सिस्टम है।",
        word_spans=[
            ("Hello", 1.6, 2.0),
            ("guys,", 2.0, 2.4),
            ("I", 2.5, 2.6),
            ("am", 2.6, 2.8),
            ("Babin", 2.8, 3.3),
            ("and", 3.4, 3.6),
            ("this", 3.7, 3.9),
            ("is", 4.0, 4.2),
            ("my", 4.3, 4.6),
            ("multilingual", 4.7, 5.8),
            ("AI", 5.8, 6.3),
            ("dubbing", 6.3, 6.9),
            ("system.", 6.9, 7.6),
        ],
    )
    spans = detect_preserved_word_intervals([u], "hi", dialogue_16k_wav=d16)
    assert len(spans) == 2
    assert spans[0][0] <= 1.6 and spans[0][1] >= 2.35  # Hello guys edge-padded
    assert spans[1][0] <= 4.75 and spans[1][1] >= 7.6  # multilingual AI dubbing system edge-padded

    # SOV positional shift guard: moving a kept word across opposite ends of a sentence must NOT bypass
    u_shift = Utterance(
        index=1,
        start_s=0.5,
        end_s=5.0,
        source_text="Multilingual systems work cleanly everywhere in modern videos.",
        translated_text="आधुनिक वीडियो में हर जगह काम करना संभव है मल्टीलिंगुअल।",
        word_spans=[("Multilingual", 0.5, 1.4), ("systems", 1.4, 2.0)],
    )
    assert detect_preserved_word_intervals([u_shift], "hi", dialogue_16k_wav=d16) == []


def test_multi_speaker_short_dialogue_and_dialogue_fixes():
    from core.transcriber_translator import _resolve_ellipsis_for_translation

    rng = np.random.default_rng(7)
    base_a = np.zeros(256, dtype=np.float32)
    base_a[:128] = 1.0
    base_b = np.zeros(256, dtype=np.float32)
    base_b[128:] = 1.0
    se_a1 = (base_a + 0.15 * rng.normal(size=256)).astype(np.float32)
    se_a2 = (base_a + 0.15 * rng.normal(size=256)).astype(np.float32)
    se_b1 = (base_b + 0.15 * rng.normal(size=256)).astype(np.float32)
    se_b2 = (base_b + 0.15 * rng.normal(size=256)).astype(np.float32)
    feats_two = [
        {"mfcc": np.ones(20), "f0_med": 250.0, "se": se_a1},
        {"mfcc": np.ones(20), "f0_med": 125.0, "se": se_b1},
        {"mfcc": np.ones(20), "f0_med": 270.0, "se": se_a2},
        {"mfcc": np.ones(20), "f0_med": 175.0, "se": se_b2},
    ]
    ids_two = _cluster_speakers_if_distinct(feats_two, [0.68, 1.04, 0.46, 1.62], multi_speaker_mode="auto")
    assert ids_two == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01"]

    feats_one = [
        {"mfcc": np.ones(20), "f0_med": 140.0, "se": se_a1},
        {"mfcc": np.ones(20), "f0_med": 150.0, "se": (base_a + 0.10 * rng.normal(size=256)).astype(np.float32)},
    ]
    assert set(_cluster_speakers_if_distinct(feats_one, [1.5, 1.8], multi_speaker_mode="auto")) == {"SPEAKER_00"}

    # Matrix clause 'You know who I am.' must NEVER be amputated by filler trimmer
    assert _trim_filler_verbosity("आप जानते हैं मैं कौन हूं।", "hi", max_chars=12) == "आप जानते हैं मैं कौन हूं।"
    assert _resolve_ellipsis_for_translation("I do?", "You know who I am.") == "I know?"


def test_possessive_self_intro_gender_inflection_and_multiface_target():
    from core.lipsync_engine import _select_tracked_face
    from core.transcriber_translator import _infer_addressee_gender, _inflect_hindi_gender

    _, prepped = _prepare_dubbing_source("You friendly neighborhood spider-man!", "en", style="natural")
    assert prepped.lower().startswith("your friendly neighborhood")

    # Addressee female -> 2nd-person inflection; speaker female -> 1st-person inflection
    hi_addr = _inflect_hindi_gender("आप जानते हैं मैं कौन हूं।", "You know who I am.", speaker_gender="male", addressee_gender="female")
    assert "आप जानती हैं" in hi_addr
    hi_spk = _inflect_hindi_gender("मैं जानता हूं?", "I know?", speaker_gender="female", addressee_gender="male")
    assert "मैं जानती हूं" in hi_spk
    # Plural group guard preserves generic plural 'आप जानते हैं'
    hi_plural = _inflect_hindi_gender("हेलो गाइज़, आप जानते हैं", "Hello guys, you know", speaker_gender="male", addressee_gender="female")
    assert "आप जानते हैं" in hi_plural

    utts = [
        Utterance(index=0, start_s=0.3, end_s=1.0, source_text="A", speaker_id="SPEAKER_00"),
        Utterance(index=1, start_s=1.8, end_s=2.8, source_text="B", speaker_id="SPEAKER_01"),
    ]
    assert _infer_addressee_gender(utts, 1, {"SPEAKER_00": "female", "SPEAKER_01": "male"}) == "female"

    # Multi-face shot: larger foreground right face vs smaller speaking left face near target_px=(80, 100)
    dets = [[40, 60, 120, 160], [180, 20, 340, 240]]
    chosen = _select_tracked_face(dets, prev_box=None, scale_x=1.0, scale_y=1.0, full_w=400, full_h=300, target_px=(80.0, 105.0))
    assert chosen is not None and chosen[2] < 100  # x1 belongs to speaking left face


def test_foreign_language_passthrough_gates_and_audio_preservation(tmp_path: Path):
    from core.transcriber_translator import _should_preserve_foreign_segment

    # 1. Precision gates: accept genuine Japanese/Chinese, reject accented/short/loanword false positives
    assert _should_preserve_foreign_segment(2.0, 1.8, "ja", 0.94, 0.02, -0.20, -0.75, "君の名前は何ですか")
    assert _should_preserve_foreign_segment(2.0, 1.8, "zh", 0.91, 0.03, -0.25, -0.80, "你好很高兴认识你")
    assert not _should_preserve_foreign_segment(0.7, 0.7, "ja", 0.96, 0.01, -0.15, -0.90, "はい")  # too short
    assert not _should_preserve_foreign_segment(2.0, 1.8, "ja", 0.92, 0.12, -0.20, -0.65, "こんにちは")  # en_prob >= 0.08
    assert not _should_preserve_foreign_segment(2.0, 1.8, "fr", 0.87, 0.02, -0.20, -0.60, "c'est la vie")  # Latin < 0.90
    assert not _should_preserve_foreign_segment(2.0, 1.8, "hi", 0.97, 0.01, -0.15, -0.85, "नमस्ते", target_lang="hi")

    # 2. Timeline + lip-sync bypass: Japanese utt stays silent in dialogue_16k & preserves original stereo vocal stem
    sr24 = 24000
    t1 = np.linspace(0.0, 1.0, sr24, endpoint=False)
    ref_w = tmp_path / "ref.wav"
    seg0_w = tmp_path / "seg0.wav"
    sf.write(str(ref_w), (0.2 * np.sin(2 * np.pi * 150 * t1)).astype(np.float32), sr24)
    sf.write(str(seg0_w), (0.3 * np.sin(2 * np.pi * 165 * t1)).astype(np.float32), sr24)

    sr44 = 44100
    t6 = np.linspace(0.0, 6.0, 6 * sr44, endpoint=False)
    orig_v = np.zeros((6 * sr44, 2), dtype=np.float32)
    orig_v[int(2.6 * sr44):int(4.4 * sr44), :] = 0.35 * np.sin(2 * np.pi * 440 * t6[int(2.6 * sr44):int(4.4 * sr44)])[:, None]
    orig_vocals_wav = tmp_path / "orig_vocals.wav"
    sf.write(str(orig_vocals_wav), orig_v, sr44)

    profile = SpeakerVoiceProfile(
        speaker_id="SPEAKER_00",
        gender="male",
        f0_median_hz=150.0,
        f0_std_semitones=2.0,
        speech_loudness_db=-18.0,
        spectral_centroid_hz=1400.0,
        mfcc_mean=[0.0] * 20,
        clips_dir=tmp_path,
        reference_wav=ref_w,
        clip_paths=[ref_w],
        praat_metrics={},
    )
    u0 = Utterance(index=0, start_s=0.3, end_s=1.3, source_text="Hello there.", translated_text="नमस्ते।")
    u_ja = Utterance(index=1, start_s=2.5, end_s=4.5, source_text="お元気ですか", translated_text="お元気ですか", preserve_original=True, detected_lang="ja")

    d16, master, ivs = assemble_master_audio(
        [(u0, seg0_w), (u_ja, Path(""))],
        {"SPEAKER_00": profile},
        background_wav=None,
        video_duration=6.0,
        work_dir=tmp_path,
        original_vocals_wav=orig_vocals_wav,
    )
    # Wav2Lip speaking_intervals skips Japanese [2.5..4.5] completely
    assert all(not (s <= 3.5 <= e) for s, e in ivs)
    y16, _ = sf.read(str(d16))
    assert np.max(np.abs(y16[int(2.6 * 16000):int(4.4 * 16000)])) < 1e-4
    y_master, _ = sf.read(str(master))
    assert float(np.sqrt(np.mean(y_master[int(2.8 * 44100):int(4.2 * 44100)] ** 2))) > 0.10


def test_long_pause_split_and_ambient_room_tone_restoration(tmp_path: Path):
    from core.transcriber_translator import _split_long_utterances_at_pauses

    sr16 = 16000
    hop = 160
    t_len = int(9.0 * sr16 / hop)
    db = np.full(t_len, -65.0, dtype=np.float32)
    db[int(0.5 * sr16 / hop):int(3.2 * sr16 / hop)] = -22.0
    db[int(4.2 * sr16 / hop):int(8.2 * sr16 / hop)] = -22.0  # 1.0s valley [3.2..4.2]
    words = [
        ("Today", 0.5, 1.0), ("I", 1.0, 1.4), ("travel", 1.4, 2.2), ("one", 2.2, 2.7), ("hour", 2.7, 3.1),
        ("from", 3.1, 4.1), ("Habra", 4.2, 5.2), ("to", 5.2, 5.8), ("campus", 5.8, 7.0), ("safely.", 7.0, 8.2),
    ]
    u_long = Utterance(index=0, start_s=0.5, end_s=8.2, source_text=" ".join(w[0] for w in words), word_spans=words)
    parts = _split_long_utterances_at_pauses([u_long], db, sr16, hop, split_pause_s=0.50)
    assert len(parts) == 2
    assert parts[0].source_text.endswith("hour")
    assert parts[1].source_text.startswith("from Habra")

    # Medium single cleft sentence must NOT chop right after hanging 'is'/'that' across pauses
    tata_words = [
        ("The", 0.0, 0.3), ("greatest", 0.3, 0.6), ("pleasure", 0.6, 1.1), ("I've", 1.1, 1.5),
        ("had", 1.5, 1.7), ("is", 1.7, 2.1), ("trying", 3.0, 3.3), ("to", 3.3, 3.5),
        ("do", 3.5, 3.7), ("something", 3.7, 4.1), ("that", 4.1, 4.5), ("everybody", 5.0, 5.4),
        ("says", 5.4, 5.8), ("could", 6.4, 7.0), ("not", 7.0, 7.2), ("be", 7.2, 7.4), ("done.", 7.4, 7.8),
    ]
    db_tata = np.full(int(8.2 * sr16 / hop), -65.0, dtype=np.float32)
    db_tata[0:int(2.1 * sr16 / hop)] = -22.0
    db_tata[int(3.0 * sr16 / hop):int(4.5 * sr16 / hop)] = -22.0
    db_tata[int(5.0 * sr16 / hop):int(7.8 * sr16 / hop)] = -22.0
    u_tata = Utterance(index=0, start_s=0.0, end_s=7.8, source_text=" ".join(w[0] for w in tata_words), word_spans=tata_words)
    tata_parts = _split_long_utterances_at_pauses([u_tata], db_tata, sr16, hop, split_pause_s=0.50)
    assert len(tata_parts) == 1

    # Ambient preservation when Demucs background stem is starved (-70 dB) while source had steady -34 dB room air
    sr24 = 24000
    ref_w = tmp_path / "ref2.wav"
    seg_w = tmp_path / "seg2.wav"
    t1 = np.linspace(0.0, 1.0, sr24, endpoint=False)
    sf.write(str(ref_w), (0.2 * np.sin(2 * np.pi * 140 * t1)).astype(np.float32), sr24)
    sf.write(str(seg_w), (0.3 * np.sin(2 * np.pi * 150 * t1)).astype(np.float32), sr24)

    sr44 = 44100
    rng = np.random.default_rng(11)
    src_amb = (0.020 * rng.normal(size=(5 * sr44, 2))).astype(np.float32)  # ~ -34 dB room tone
    starved_bg = (0.0003 * rng.normal(size=(5 * sr44, 2))).astype(np.float32)  # ~ -70 dB Demucs artifact
    src_p = tmp_path / "source_44k.wav"
    bg_p = tmp_path / "background.wav"
    sf.write(str(src_p), src_amb, sr44)
    sf.write(str(bg_p), starved_bg, sr44)

    prof = SpeakerVoiceProfile(
        speaker_id="SPEAKER_00", gender="male", f0_median_hz=140.0, f0_std_semitones=2.0,
        speech_loudness_db=-20.0, spectral_centroid_hz=1500.0, mfcc_mean=[0.0] * 20,
        clips_dir=tmp_path, reference_wav=ref_w, clip_paths=[ref_w], praat_metrics={},
    )
    u_say = Utterance(index=0, start_s=2.0, end_s=3.2, source_text="Hello.", translated_text="नमस्ते।", target_db=-20.0)
    _, m_wav, _ = assemble_master_audio([(u_say, seg_w)], {"SPEAKER_00": prof}, bg_p, 5.0, tmp_path, original_source_wav=src_p)
    ym, _ = sf.read(str(m_wav))
    gap_db = 20.0 * np.log10(float(np.sqrt(np.mean(ym[int(0.3 * sr44):int(1.6 * sr44)] ** 2))) + 1e-9)
    assert gap_db > -45.0  # Original non-speech ambient preserved cleanly instead of -70 dB void!

    # Boundary bleed burst + >=0.28s silence guard: don't anchor utterance onset on prior word bleed
    from core.transcriber_translator import refine_utterance_acoustics

    bleed_wav = tmp_path / "bleed_vocals.wav"
    sig = np.zeros(int(5.0 * 16000), dtype=np.float32)
    t_b = np.arange(int(0.06 * 16000)) / 16000.0
    sig[int(1.00 * 16000):int(1.06 * 16000)] = (0.3 * np.sin(2 * np.pi * 180 * t_b)).astype(np.float32)
    t_m = np.arange(int(1.50 * 16000)) / 16000.0
    sig[int(2.00 * 16000):int(3.50 * 16000)] = (0.4 * np.sin(2 * np.pi * 180 * t_m)).astype(np.float32)
    sf.write(str(bleed_wav), sig, 16000)
    u_bleed = Utterance(index=0, start_s=1.00, end_s=3.55, source_text="and this is my project")
    refined = refine_utterance_acoustics([u_bleed], bleed_wav)
    assert refined[0].start_s >= 1.90  # Bleed burst at 1.00-1.06s trimmed past the 0.94s silence gap!

    # _insert_internal_pauses must never split inside a shallow -10 dB consonant dip mid-word
    from core.voice_synthesizer import _insert_internal_pauses

    sr_p = 24000
    t_p = np.arange(int(3.0 * sr_p)) / sr_p
    w_speech = (0.3 * np.sin(2 * np.pi * 160 * t_p)).astype(np.float32)
    w_speech[int(1.20 * sr_p):int(1.24 * sr_p)] *= 0.30  # Shallow ~ -10.5 dB stop consonant inside a word
    u_shallow = Utterance(index=0, start_s=0.0, end_s=4.5, source_text="test", internal_pauses=[(0.41, 0.80)])
    out_unchanged = _insert_internal_pauses(w_speech, sr_p, u_shallow)
    assert abs(len(out_unchanged) - len(w_speech)) < int(0.05 * sr_p)


def test_phrasal_verbs_indic_boundaries_and_speaker_engine_lock():
    from core.transcriber_translator import _harmonize_hindi_register, _polish_dubbing_translation, _prepare_dubbing_source
    from core.voice_profiler import _cluster_speakers_if_distinct
    from core.voice_synthesizer import _speaker_prefers_openvoice_only

    # 1. Indic boundary guard: 'यह -> ये' must NOT corrupt 'यही' into 'येी'
    polished = _polish_dubbing_translation("मेरे लिए सबसे बड़ी ख़ुशी यही है", "hi", source_text="The greatest pleasure I've had is")
    assert "यही" in polished and "येी" not in polished

    # 2. Phrasal verb disambiguation: 'look for <person/noun>' becomes 'search for', not 'look on behalf of'
    _, prep_taken = _prepare_dubbing_source("I will look for you.", "en", style="natural")
    assert "search for you" in prep_taken.lower()
    _, prep_out = _prepare_dubbing_source("Look out for him!", "en", style="natural")
    assert "search" not in prep_out.lower()

    # 3. Register consistency across a scene: outlier 'आप' harmonizes to 'तुम' alongside 'तुम्हें' threats
    u_mix = [
        Utterance(index=0, start_s=0.0, end_s=1.2, source_text="I will look for you.", translated_text="मैं आपको खोजूंगा।", speaker_id="SPEAKER_00"),
        Utterance(index=1, start_s=1.4, end_s=3.0, source_text="I will find you.", translated_text="मैं तुम्हें ढूंढ लूंगा।", speaker_id="SPEAKER_00"),
        Utterance(index=2, start_s=3.2, end_s=5.0, source_text="And I will kill you.", translated_text="और तुम्हें मार डालूंगा।", speaker_id="SPEAKER_00"),
    ]
    _harmonize_hindi_register(u_mix)
    assert "तुम्हें" in u_mix[0].translated_text and "आप" not in u_mix[0].translated_text

    # 4. Per-speaker XTTS lock & whispered singleton guard
    assert _speaker_prefers_openvoice_only(u_mix, "hi")["SPEAKER_00"] is False
    montage = [
        Utterance(index=i, start_s=float(i), end_s=i + 0.7, source_text="One.", translated_text="एक।", active_speech_s=0.6)
        for i in range(4)
    ]
    assert _speaker_prefers_openvoice_only(montage, "hi")["SPEAKER_00"] is True

    rng = np.random.default_rng(7)
    base_m = np.zeros(256, dtype=np.float32); base_m[:128] = 1.0
    whisper_m = np.zeros(256, dtype=np.float32); whisper_m[128:] = 1.0
    feats_whisper_monologue = [
        {"mfcc": np.ones(20), "f0_med": 116.0, "se": whisper_m + 0.05 * rng.normal(size=256).astype(np.float32)},
        {"mfcc": np.ones(20), "f0_med": 110.0, "se": base_m + 0.05 * rng.normal(size=256).astype(np.float32)},
        {"mfcc": np.ones(20), "f0_med": 112.0, "se": base_m + 0.05 * rng.normal(size=256).astype(np.float32)},
    ]
    assert set(_cluster_speakers_if_distinct(feats_whisper_monologue, [1.3, 1.5, 1.8], multi_speaker_mode="auto")) == {"SPEAKER_00"}

    # 5. Whispered creaky segment reference must NOT drag clean TTS below 0.80*prior F0
    from tempfile import TemporaryDirectory
    from core.voice_profiler import estimate_pitch_stats
    from core.voice_synthesizer import _apply_segment_prosody_morph

    with TemporaryDirectory() as td:
        tp = Path(td)
        sr_t = 22050
        t_t = np.linspace(0.0, 1.2, int(1.2 * sr_t), endpoint=False)
        tts_w = tp / "tts.wav"
        ref_creak = tp / "creak.wav"
        out_w = tp / "morph.wav"
        sf.write(str(tts_w), (0.3 * np.sin(2 * np.pi * 120.0 * t_t)).astype(np.float32), sr_t)
        sf.write(str(ref_creak), (0.2 * np.sin(2 * np.pi * 68.0 * t_t)).astype(np.float32), sr_t)
        _apply_segment_prosody_morph(tts_w, ref_creak, out_w, apply_formant_shift=False, prior_f0_hz=112.0)
        y_m, _ = sf.read(str(out_w), dtype="float32")
        morphed_f0, _, _ = estimate_pitch_stats(y_m, sr_t, prior_f0_hz=112.0)
        assert morphed_f0 >= 90.0


def test_punctuation_prosody_cues_contours_and_pauses(tmp_path: Path):
    from core.transcriber_translator import _polish_dubbing_translation, _sync_terminal_punctuation
    from core.voice_profiler import estimate_pitch_stats
    from core.voice_synthesizer import (
        _align_cues_to_audio,
        _anchor_xtts_pitch,
        _apply_segment_prosody_morph,
        _extract_punctuation_cues,
        _insert_internal_pauses,
        _normalize_boundary_pauses,
    )

    # 1. Greeting polish preserves singular "Hi" without plural "दोस्तों" & preserves ASCII->danda & ?/!
    hi_hi = _polish_dubbing_translation("नमस्ते, मेरा नाम पैट्रिक है.", "hi", source_text="Hi, my name is Patrick.", style="natural")
    assert hi_hi.startswith("हाय,") and "दोस्तों" not in hi_hi and hi_hi.endswith("।")
    hi_need = _polish_dubbing_translation("हमें एक अनुवादक की आवश्यकता होगी.", "hi", source_text="We're gonna need a translator.", style="natural")
    assert "ज़रूरत" in hi_need and hi_need.endswith("।")
    assert _sync_terminal_punctuation("क्या बात है।", "What?!", "hi").endswith("?!")
    assert _sync_terminal_punctuation("तुम जा रहे हो।", "Are you going?", "hi").endswith("?")

    # 2. Punctuation cue classification across Hindi & Bengali
    _, tag_cues = _extract_punctuation_cues("वो बस थोड़ी शर्मीली है, है ना?", "hi", source_text="She's just a little bit shy, right?")
    assert [c.punct for c in tag_cues] == [",", "?"]
    assert tag_cues[1].question_kind == "tag"

    _, wh_cues = _extract_punctuation_cues("उसके कंधे पर वो भयानक चीज़ क्या है?", "hi", source_text="What is that thing?")
    assert len(wh_cues) == 1 and wh_cues[0].question_kind == "wh" and wh_cues[0].wh_word_idx is not None

    _, yn_cues = _extract_punctuation_cues("क्या तुम तैयार हो?", "hi", source_text="Are you ready?")
    assert yn_cues[0].question_kind == "yn"

    _, bn_multi = _extract_punctuation_cues("দাঁড়াও! তুমি কোথায় যাচ্ছো?", "bn", source_text="Wait! Where are you going?")
    assert [(c.punct, c.question_kind) for c in bn_multi] == [("!", ""), ("?", "wh")]

    # 3. Declining ref F0 must NOT suppress rising tag-question intonation (?); tail rises cleanly
    sr = 24000
    dur = 1.6
    t = np.linspace(0.0, dur, int(dur * sr), endpoint=False)
    # Build two voiced phrases separated by a short comma breath around 0.9s
    f_tts = np.where(t < 1.0, 130.0 - 15.0 * t, 120.0 - 25.0 * (t - 1.0))
    y_tts = (0.30 * np.sin(2.0 * np.pi * np.cumsum(f_tts) / sr)).astype(np.float32)
    y_tts[int(0.86 * sr):int(0.96 * sr)] *= 0.01  # natural comma breath
    f_ref = 140.0 - 28.0 * t  # declining English reference
    y_ref = (0.28 * np.sin(2.0 * np.pi * np.cumsum(f_ref) / sr)).astype(np.float32)

    tts_w = tmp_path / "q_tts.wav"
    ref_w = tmp_path / "q_ref.wav"
    out_q = tmp_path / "q_morph.wav"
    sf.write(str(tts_w), y_tts, sr)
    sf.write(str(ref_w), y_ref, sr)

    words_q, cues_q = _extract_punctuation_cues("वो बस थोड़ी शर्मीली है, है ना?", "hi", source_text="She's just a little bit shy, right?")
    wb_q = [
        (0.05, 0.20, "वो"), (0.21, 0.35, "बस"), (0.36, 0.52, "थोड़ी"),
        (0.53, 0.72, "शर्मीली"), (0.73, 0.85, "है"), (0.98, 1.25, "है"), (1.26, 1.55, "ना"),
    ]
    aligned_q = _align_cues_to_audio(words_q, cues_q, y_tts, sr, wb_words=wb_q)
    _apply_segment_prosody_morph(tts_w, ref_w, out_q, prior_f0_hz=122.0, aligned_cues=aligned_q, arousal=0.7)
    yq, _ = sf.read(str(out_q), dtype="float32")
    body_f0, _, _ = estimate_pitch_stats(yq[int(0.10 * sr):int(0.80 * sr)], sr, prior_f0_hz=122.0)
    tail_f0, _, _ = estimate_pitch_stats(yq[int(1.22 * sr):int(1.56 * sr)], sr, prior_f0_hz=135.0)
    assert tail_f0 > body_f0 + 12.0  # Clear rising question intonation at "है ना?"!

    # 4. Exclamation (!) lifts late-phrase energy & keeps tone emphatic instead of flat decay
    y_flat = (0.20 * np.sin(2.0 * np.pi * 125.0 * t)).astype(np.float32)
    flat_w = tmp_path / "ex_tts.wav"
    out_ex = tmp_path / "ex_morph.wav"
    sf.write(str(flat_w), y_flat, sr)
    words_ex, cues_ex = _extract_punctuation_cues("आपका फ़्रेंडली नेबरहुड स्पाइडर-मैन!", "hi", source_text="Your friendly neighborhood spider-man!")
    aligned_ex = _align_cues_to_audio(words_ex, cues_ex, y_flat, sr, wb_words=None)
    _apply_segment_prosody_morph(flat_w, flat_w, out_ex, prior_f0_hz=125.0, aligned_cues=aligned_ex, arousal=0.9)
    yex, _ = sf.read(str(out_ex), dtype="float32")
    rms_early = float(np.sqrt(np.mean(yex[int(0.05 * sr):int(0.45 * sr)] ** 2)))
    rms_late = float(np.sqrt(np.mean(yex[int(0.95 * sr):int(1.45 * sr)] ** 2)))
    assert rms_late > rms_early * 1.06

    # 5. XTTS anchor flattens erroneous question-like pitch rise at a calm declarative period "।"
    f_stmt_err = np.where(t < 1.1, 120.0, 120.0 + 45.0 * (t - 1.1) / 0.5)
    y_stmt_err = (0.30 * np.sin(2.0 * np.pi * np.cumsum(f_stmt_err) / sr)).astype(np.float32)
    u_stmt = Utterance(index=0, start_s=0.0, end_s=1.6, source_text="You know who I am.", translated_text="आप जानती हैं मैं कौन हूं।", emotion_arousal=0.38)
    y_stmt_fix = _anchor_xtts_pitch(y_stmt_err, sr, target_f0_hz=120.0, utt=u_stmt, target_lang="hi")
    f0_mid_s, _, _ = estimate_pitch_stats(y_stmt_fix[int(0.2 * sr):int(0.9 * sr)], sr, prior_f0_hz=120.0)
    f0_end_s, _, _ = estimate_pitch_stats(y_stmt_fix[int(1.2 * sr):int(1.55 * sr)], sr, prior_f0_hz=120.0)
    assert f0_end_s <= f0_mid_s + 2.0

    # 6. WordBoundary gap normalization trims bloated sentence gaps & inserts crisp comma pause on short turn
    words_p, cues_p = _extract_punctuation_cues("हाय, मेरा नाम पैट्रिक है।", "hi")
    y_p = (0.25 * np.sin(2.0 * np.pi * 140.0 * np.linspace(0, 1.3, int(1.3 * sr), endpoint=False))).astype(np.float32)
    y_p[int(0.26 * sr):int(0.32 * sr)] *= 0.01  # tiny 60ms Edge comma dip
    wb_p = [(0.02, 0.27, "हाय"), (0.31, 0.52, "मेरा"), (0.53, 0.72, "नाम"), (0.73, 1.02, "पैट्रिक"), (1.03, 1.25, "है")]
    u_p = Utterance(index=0, start_s=0.4, end_s=2.1, source_text="Hi, my name is Patrick.", translated_text="हाय, मेरा नाम पैट्रिक है।")
    y_norm, wb_shifted, handled = _normalize_boundary_pauses(y_p, sr, words_p, cues_p, wb_p, u_p)
    assert len(handled) == 1
    assert (wb_shifted[1][0] - wb_shifted[0][1]) >= 0.11  # Expanded crisp pause right after "हाय,"
    assert len(y_norm) > len(y_p) + int(0.05 * sr)
    # Also test punctuation valley insertion on < 2.6s clip when no WordBoundary was used (XTTS path)
    y_xt_p = _insert_internal_pauses(y_p, sr, u_p, punct_cues=cues_p)
    assert len(y_xt_p) > len(y_p) + int(0.05 * sr)


def test_dangling_determiner_dramatic_pause_split_register_tie_and_baritone(tmp_path: Path):
    from core.transcriber_translator import (
        _harmonize_hindi_register,
        _rebalance_dangling_utterance_boundaries,
        _split_long_utterances_at_pauses,
        _sync_terminal_punctuation,
    )
    from core.voice_profiler import estimate_pitch_stats
    from core.voice_synthesizer import _apply_segment_prosody_morph, _semi_to_hz

    # 1. Dangling determiner "the" stranded after pause shifts onto the noun phrase
    u0 = Utterance(
        index=0, start_s=0.86, end_s=4.23,
        source_text="I thought by eliminating half of life, the",
        word_spans=[("I", 0.86, 1.0), ("thought", 1.0, 1.3), ("life,", 2.3, 2.66), ("the", 3.99, 4.23)],
    )
    u1 = Utterance(
        index=1, start_s=4.23, end_s=5.31,
        source_text="other half would thrive,",
        word_spans=[("other", 4.23, 4.45), ("half", 4.45, 4.7), ("would", 4.7, 4.9), ("thrive,", 4.9, 5.31)],
    )
    rebal = _rebalance_dangling_utterance_boundaries([u0, u1])
    assert len(rebal) == 2
    assert rebal[0].source_text.endswith("life,") and rebal[0].end_s <= 2.7
    assert rebal[1].source_text.startswith("the other") and abs(rebal[1].start_s - 3.99) < 0.05

    # 2. Dramatic 1.4s pause inside <4.2s clip ("I will find you, | <1.9s> | and I will kill you.") splits cleanly
    sr16 = 16000
    hop = 160
    db = np.full(int(4.2 * sr16 / hop), -65.0, dtype=np.float32)
    db[int(0.05 * sr16 / hop):int(1.00 * sr16 / hop)] = -22.0
    db[int(2.90 * sr16 / hop):int(3.85 * sr16 / hop)] = -22.0  # 1.9s pause [1.00..2.90]
    w_taken = [
        ("I", 0.05, 0.25), ("will", 0.25, 0.45), ("find", 0.45, 0.75), ("you,", 0.75, 1.00),
        ("and", 2.90, 3.05), ("I", 3.05, 3.25), ("will", 3.25, 3.45), ("kill", 3.45, 3.65), ("you.", 3.65, 3.85),
    ]
    u_tk = Utterance(index=0, start_s=0.05, end_s=3.85, source_text=" ".join(w[0] for w in w_taken), word_spans=w_taken)
    tk_parts = _split_long_utterances_at_pauses([u_tk], db, sr16, hop)
    assert len(tk_parts) == 2
    assert tk_parts[0].source_text.endswith("you,")
    assert tk_parts[1].source_text.startswith("and I will kill")

    # 3. 1:1 Hindi register tie harmonizes & trailing comma survives sync
    assert _sync_terminal_punctuation("मैं तुम्हें ढूंढूंगा", "I will look for you,", "hi").endswith(",")
    u_tie = [
        Utterance(index=0, start_s=0.0, end_s=1.8, source_text="You could not live with your own failure.", translated_text="आप अपनी असफलता के साथ नहीं जी सकते।", speaker_id="SPEAKER_00"),
        Utterance(index=1, start_s=3.0, end_s=4.0, source_text="Where did that bring you?", translated_text="वो तुम्हें कहां ले आया?", speaker_id="SPEAKER_00"),
    ]
    _harmonize_hindi_register(u_tie)
    assert "तुम " in u_tie[0].translated_text and "आप " not in u_tie[0].translated_text

    # 4. Deep baritone soft-knee floor preserves smooth slope without flat-line clipping at 68 Hz
    hz_a = _semi_to_hz(-3.8, 78.0, 56.0, 240.0)
    hz_b = _semi_to_hz(-4.5, 78.0, 56.0, 240.0)
    assert 56.0 < hz_b < hz_a < 68.0
    sr = 24000
    t = np.linspace(0.0, 1.5, int(1.5 * sr), endpoint=False)
    f_edge = np.where(t < 0.35, 155.0, 105.0)  # +5.5 st artificial word-1 Edge spike
    y_edge = (0.3 * np.sin(2.0 * np.pi * np.cumsum(f_edge) / sr)).astype(np.float32)
    y_ref = (0.3 * np.sin(2.0 * np.pi * 85.0 * t)).astype(np.float32)
    w_in = tmp_path / "bar_in.wav"
    w_rf = tmp_path / "bar_rf.wav"
    w_out = tmp_path / "bar_out.wav"
    sf.write(str(w_in), y_edge, sr)
    sf.write(str(w_rf), y_ref, sr)
    _apply_segment_prosody_morph(w_in, w_rf, w_out, prior_f0_hz=85.0)
    yb, _ = sf.read(str(w_out), dtype="float32")
    f0_q1, _, _ = estimate_pitch_stats(yb[: int(0.35 * sr)], sr, prior_f0_hz=85.0)
    assert f0_q1 <= 112.0  # Word-1 spike tamed into natural 85 Hz baritone range!
