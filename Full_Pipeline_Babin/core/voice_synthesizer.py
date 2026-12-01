"""
voice_synthesizer.py — Hybrid Expressive Multilingual Voice Cloning Engine.

Combines:
  1. XTTS v2 Multi-Clip Native Cloning (Default for Hindi 'hi'):
       Uses Stage-08-grade multi-clip conditioning (clip_01..clip_06.wav),
       conservative temperature (0.65), best-of-N MFCC/F0 candidate scoring,
       and native XTTS speed fitting without destructive phase-vocoder stretching.
  2. Edge-TTS + OpenVoice V2 + Segment-Locked Praat Dynamic Prosody Transfer
     (Default for Bengali 'bn' & Fast Mode for Hindi):
       Synthesizes authentic Bengali/Hindi phonemes via Edge Neural TTS at
       pre-matched rate, transfers speaker vocal-tract identity via OpenVoice V2
       ToneColorConverter, and transfers the original utterance's live F0 melody
       and RMS effort contour onto the target speech.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import gc
import importlib
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Optional

import librosa
import numpy as np
import soundfile as sf

from config import MODELS_DIR, SUPPORTED_TARGET_LANGUAGES
from core.media_io import patch_torchaudio_soundfile
from core.transcriber_translator import Utterance
from core.voice_profiler import SpeakerVoiceProfile

SYNTH_SR = 24000
DURATION_TOLERANCE = 0.10
MIN_SPEED = 0.85
MAX_SPEED = 1.30

_XTTS_CACHE: dict[str, tuple[Any, str, Any]] = {}
_OPENVOICE_CACHE: dict[str, Any] = {}


def release_tts_caches(keep_openvoice: bool = False) -> None:
    """Release XTTS v2 (and optionally OpenVoice) weights from memory cleanly."""
    _XTTS_CACHE.clear()
    if not keep_openvoice:
        _OPENVOICE_CACHE.clear()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def resolve_synthesis_engine(target_lang: str, voice_mode: str) -> str:
    """Resolve effective synthesis backend ('xtts' | 'openvoice' | 'fast')."""
    mode = (voice_mode or "auto").strip().lower()
    if mode in ("xtts", "openvoice", "fast"):
        return mode
    # Auto: XTTS v2 gives unmatched timbre for Hindi; OpenVoice + Edge-TTS gives authentic Bengali
    return "openvoice" if target_lang == "bn" else "xtts"


_HI_WH_WORDS = frozenset({
    "क्या", "कौन", "किसने", "किसका", "किसकी", "किसके", "किसे", "किस", "किसको",
    "कहाँ", "कहां", "कब", "क्यों", "कैसे", "कैसा", "कैसी", "कितना", "कितनी", "कितने", "किधर",
})
_BN_WH_WORDS = frozenset({
    "কে", "কার", "কাকে", "কী", "কোথায়", "কখন", "কেন", "কীভাবে", "কেমন", "কত", "কোন",
})
_TAG_PHRASES_HI = ("है ना", "हैं ना", "हो ना", "हूँ ना", "ठीक है", "सही है", "सही ना", "ना", "क्या", "क्यों")
_TAG_PHRASES_BN = ("তাই না", "ঠিক তো", "ঠিক আছে", "না", "কি")
_SRC_TAG_RE = re.compile(
    r",\s*(?:right|isn'?t\s+it|aren'?t\s+(?:you|they|we)|don'?t\s+(?:you|they)|"
    r"didn'?t\s+(?:you|he|she|they)|won'?t\s+you|okay|ok|no|yes|eh|huh)\s*[?!]*$",
    flags=re.I,
)
_PUNCT_STRIP_RE = re.compile(r"^[\s,;:\u0964.?!\u2026\u2014\u2013\"'()]+|[\s,;:\u0964.?!\u2026\u2014\u2013\"'()]+$")


@dataclass
class _PunctCue:
    """Phrase/sentence span with its trailing punctuation cue and prosodic classification."""

    start_word_idx: int
    end_word_idx: int
    rel_char_start: float
    rel_char_end: float
    punct: str
    target_pause_s: float
    question_kind: str = ""
    wh_word_idx: Optional[int] = None


@dataclass
class _AlignedCue:
    """Punctuation cue anchored to concrete audio timestamps (in seconds)."""

    cue: _PunctCue
    span_start_s: float
    span_end_s: float
    tail_start_s: float
    wh_start_s: Optional[float] = None
    wh_end_s: Optional[float] = None
    next_word_start_s: Optional[float] = None


def _expand_numbers_and_quotes(text: str, lang: str) -> str:
    """Strip wrapper noise quotes/brackets and expand digits into target-language words cleanly."""
    t = (text or "").strip()
    t = re.sub(r"\.{3,}", "\u2026", t)
    t = re.sub(r'["""\'\'«»()\[\]{}*_#~^|\\<>]', " ", t)
    t = re.sub(r"\s+", " ", t)
    try:
        from num2words import num2words

        nw_lang = "bn" if lang == "bn" else ("hi" if lang == "hi" else "en")

        def _conv(m: re.Match[str]) -> str:
            try:
                return num2words(int(m.group()), lang=nw_lang)
            except Exception:
                return m.group()

        t = re.sub(r"\d+", _conv, t)
    except Exception:
        pass
    t = re.sub(r"\s+([,;:.?!\u0964\u2026\u2014\u2013])", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def normalize_for_tts(text: str, lang: str) -> str:
    """Clean punctuation and expand numbers cleanly for TTS engines without reading symbols literally."""
    t = _expand_numbers_and_quotes(text, lang)
    # Convert mid-sentence ellipsis/dashes to comma pauses; trailing ellipsis to terminal period/danda
    t = re.sub(r"\u2026(?=\s*\S)", ", ", t)
    t = t.replace("\u2026", ".").replace("\u2014", ", ").replace("\u2013", ", ")
    t = re.sub(r"!{2,}", "!", t)
    t = re.sub(r"\?{2,}", "?", t)
    t = re.sub(r"(?:\?!|!\?)+", "?", t)
    t = re.sub(r"\s+([,;:.?!\u0964])", r"\1", t)
    t = re.sub(r"\s+", " ", t)
    if lang in ("hi", "bn"):
        t = re.sub(r"(?<!\d)\.(?!\d)(?=\s|$)", "\u0964", t)
    return t.strip()


def _extract_punctuation_cues(
    raw_text: str,
    lang: str,
    source_text: str = "",
) -> tuple[list[str], list[_PunctCue]]:
    """
    Parse raw translated text into spoken words and structured punctuation cues
    (comma/dash/ellipsis/period/question/exclamation) preserving tag & WH question types.
    """
    prep = _expand_numbers_and_quotes(raw_text, lang)
    if not prep:
        return [], []
    # Treat inline em-dash/en-dash around spaces or words as clause separators
    prep = re.sub(r"\s*[\u2014\u2013]\s*", "\u2014 ", prep)
    prep = re.sub(r"\s*([\u2026])\s*", r"\1 ", prep)
    raw_toks = [tok for tok in prep.split() if tok.strip()]

    words: list[str] = []
    word_puncts: list[str] = []
    for tok in raw_toks:
        m_trail = re.search(r"([,;:\u0964.?!\u2026\u2014\u2013]+)$", tok)
        trail = m_trail.group(1) if m_trail else ""
        spoken = _PUNCT_STRIP_RE.sub("", tok)
        if not spoken:
            if trail and word_puncts:
                word_puncts[-1] += trail
            continue
        words.append(spoken)
        word_puncts.append(trail)

    if not words:
        return [], []

    char_ends: list[int] = []
    tot_chars = 0
    for w in words:
        # Count base/non-matra characters so Indic vowel signs don't skew phrase ratios
        base_n = sum(1 for ch in w if not (0x0900 <= ord(ch) <= 0x0903 or 0x093A <= ord(ch) <= 0x094F or 0x09BE <= ord(ch) <= 0x09CD))
        tot_chars += max(1, base_n)
        char_ends.append(tot_chars)

    def _classify_punct(p_str: str) -> str:
        if "?" in p_str and "!" in p_str:
            return "?!"
        if "?" in p_str:
            return "?"
        if "!" in p_str:
            return "!"
        if "\u2026" in p_str:
            return "..."
        if "\u0964" in p_str or "." in p_str:
            return "\u0964"
        if any(c in p_str for c in (";", ":", "\u2014", "\u2013")):
            return "\u2014"
        if "," in p_str:
            return ","
        return "\u0964"

    wh_vocab = _BN_WH_WORDS if lang == "bn" else _HI_WH_WORDS
    tag_phrases = _TAG_PHRASES_BN if lang == "bn" else _TAG_PHRASES_HI
    cues: list[_PunctCue] = []
    clause_start = 0
    sent_start = 0
    last_idx = len(words) - 1

    for wi, p_raw in enumerate(word_puncts):
        is_end = (wi == last_idx)
        if not p_raw and not is_end:
            continue
        p_kind = _classify_punct(p_raw or "\u0964")
        is_terminal = p_kind in ("\u0964", "?", "!", "?!") or is_end
        if p_kind == "..." and is_end:
            is_terminal = True

        q_kind = ""
        wh_idx: Optional[int] = None
        if "?" in p_kind:
            clause_str = " ".join(words[clause_start : wi + 1])
            sent_words = words[sent_start : wi + 1]
            # Check trailing tag question after comma or matching source tag
            if clause_start > sent_start and (
                any(clause_str == tp or clause_str.endswith(" " + tp) for tp in tag_phrases)
                or (is_end and bool(_SRC_TAG_RE.search(source_text or "")))
            ):
                q_kind = "tag"
            else:
                wh_hits = [sent_start + off for off, sw in enumerate(sent_words) if sw in wh_vocab]
                # Leading "क्या ...?" in Hindi is a polar yes/no question rather than WH-question
                if lang == "hi" and sent_words and sent_words[0] == "क्या":
                    wh_hits = [idx_h for idx_h in wh_hits if idx_h != sent_start]
                if wh_hits:
                    q_kind = "wh"
                    wh_idx = wh_hits[-1]
                else:
                    q_kind = "yn"

        if is_end:
            pause_s = 0.0
        elif p_kind in ("\u0964", "?", "!", "?!"):
            pause_s = 0.24
        elif p_kind in ("\u2014", "..."):
            pause_s = 0.20
        else:
            pause_s = 0.14

        rel_s = 0.0 if clause_start == 0 else char_ends[clause_start - 1] / max(1, tot_chars)
        rel_e = char_ends[wi] / max(1, tot_chars)
        cues.append(
            _PunctCue(
                start_word_idx=clause_start,
                end_word_idx=wi,
                rel_char_start=rel_s,
                rel_char_end=rel_e,
                punct=p_kind,
                target_pause_s=pause_s,
                question_kind=q_kind,
                wh_word_idx=wh_idx,
            )
        )
        clause_start = wi + 1
        if is_terminal:
            sent_start = wi + 1

    return words, cues


def _align_cues_to_audio(
    words: list[str],
    cues: list[_PunctCue],
    y: np.ndarray,
    sr: int,
    wb_words: Optional[list[tuple[float, float, str]]] = None,
) -> list[_AlignedCue]:
    """Map parsed punctuation cues onto concrete audio timestamps using WordBoundary or energy fallback."""
    if not cues:
        return []
    dur_s = len(y) / max(1, sr)
    n_words = max(1, len(words))

    if wb_words:
        n_wb = len(wb_words)
        if n_wb == n_words:
            idx_map = list(range(n_words))
        else:
            w_cum = np.cumsum([max(1, len(w)) for w in words]).astype(float)
            w_rel = w_cum / max(1.0, float(w_cum[-1]))
            wb_cum = np.cumsum([max(1, len(w[2])) for w in wb_words]).astype(float)
            wb_rel = wb_cum / max(1.0, float(wb_cum[-1]))
            idx_map = [int(np.argmin(np.abs(wb_rel - wr))) for wr in w_rel]
            for k in range(1, len(idx_map)):
                idx_map[k] = max(idx_map[k], min(n_wb - 1, idx_map[k - 1]))

        aligned: list[_AlignedCue] = []
        for cue in cues:
            wb_s = wb_words[idx_map[min(cue.start_word_idx, n_words - 1)]][0]
            wb_e_idx = idx_map[min(cue.end_word_idx, n_words - 1)]
            wb_e = wb_words[wb_e_idx][1]
            span_w = cue.end_word_idx - cue.start_word_idx + 1
            tail_cnt = 2 if (span_w >= 4 and "?" in cue.punct) else 1
            if cue.question_kind == "tag" and span_w <= 3:
                tail_cnt = span_w
            tail_w_idx = max(cue.start_word_idx, cue.end_word_idx - tail_cnt + 1)
            tail_s = wb_words[idx_map[tail_w_idx]][0]
            wh_s, wh_e = None, None
            if cue.wh_word_idx is not None:
                wb_wh = wb_words[idx_map[min(cue.wh_word_idx, n_words - 1)]]
                wh_s, wh_e = wb_wh[0], wb_wh[1]
            nxt_s = wb_words[wb_e_idx + 1][0] if (wb_e_idx + 1) < n_wb else None
            aligned.append(
                _AlignedCue(
                    cue=cue,
                    span_start_s=max(0.0, wb_s),
                    span_end_s=min(dur_s, max(wb_s + 0.06, wb_e)),
                    tail_start_s=max(wb_s, min(tail_s, wb_e)),
                    wh_start_s=wh_s,
                    wh_end_s=wh_e,
                    next_word_start_s=nxt_s,
                )
            )
        return aligned

    # Energy-bounded fallback for engines without per-word metadata (e.g., XTTS)
    rms = librosa.feature.rms(y=y, frame_length=max(1, int(0.025 * sr)), hop_length=max(1, int(0.010 * sr)))[0]
    if rms.size >= 4 and np.max(rms) > 0:
        act = np.where(rms > float(np.percentile(rms, 95)) * 0.10)[0]
        act_s = (int(act[0]) * 0.010) if act.size else 0.0
        act_e = min(dur_s, ((int(act[-1]) + 1) * 0.010)) if act.size else dur_s
    else:
        act_s, act_e = 0.0, dur_s
    act_span = max(0.15, act_e - act_s)

    out: list[_AlignedCue] = []
    for cue in cues:
        s_t = act_s + cue.rel_char_start * act_span
        e_t = act_s + cue.rel_char_end * act_span
        c_span = max(0.08, e_t - s_t)
        tail_frac = 0.34 if ("?" in cue.punct or "!" in cue.punct) else 0.24
        tail_t = max(s_t, e_t - max(0.14, tail_frac * c_span))
        wh_s, wh_e = None, None
        if cue.wh_word_idx is not None:
            wh_rel = (cue.wh_word_idx + 0.5) / n_words
            wh_c = act_s + wh_rel * act_span
            wh_s = max(s_t, wh_c - 0.14)
            wh_e = min(e_t, wh_c + 0.16)
        out.append(
            _AlignedCue(
                cue=cue,
                span_start_s=s_t,
                span_end_s=e_t,
                tail_start_s=tail_t,
                wh_start_s=wh_s,
                wh_end_s=wh_e,
            )
        )
    return out


def _split_subchunks(text: str, lang: str, max_len: int = 78) -> list[tuple[str, float]]:
    """Split long utterances at sentence and clause boundaries so XTTS never truncates endings."""
    end_mark = "\u0964" if lang in ("hi", "bn") else "."
    raw_parts = re.split(r"(?<=[.!?\u0964\u3002\uff01\uff1f])\s+", text.strip())
    out: list[tuple[str, float]] = []
    for p in raw_parts:
        p = p.strip()
        if not p:
            continue
        if len(p) <= max_len:
            if not re.search(r"[.!?\u0964\u3002\uff01\uff1f]$", p):
                p += end_mark
            out.append((p, 0.16))
            continue

        cur = ""
        sub: list[tuple[str, float]] = []
        # Split long Indic clauses at punctuation or common clause conjunctions with minimal gap
        clause_pat = (
            r"(?<=[,;:\u0964\uff0c\u3001])\s+|"
            r"\s+(?=(?:है|हैं|था|थे|कि|और|लेकिन|पर|जिसके|जिससे|जो|যে|এবং|কিন্তু|যাতে)\s)"
        )
        for pc in re.split(clause_pat, p):
            pc = pc.strip()
            if not pc:
                continue
            if len(cur) + len(pc) + 1 <= max_len:
                cur = f"{cur} {pc}".strip()
            else:
                if cur:
                    sub.append((cur, 0.03))
                cur = pc
        if cur:
            words, buf = cur.split(), ""
            for w in words:
                if len(buf) + len(w) + 1 > max_len and buf:
                    sub.append((buf, 0.03))
                    buf = w
                else:
                    buf = f"{buf} {w}".strip()
            if buf:
                sub.append((buf, 0.16))
        if sub:
            txt, pause = sub[-1]
            if not re.search(r"[.!?\u0964\u3002\uff01\uff1f]$", txt):
                sub[-1] = (txt + end_mark, pause)
            out.extend(sub)
    return out


# ---------------------------------------------------------------------------
# Engine A: Coqui XTTS v2 Multi-Clip Cloner (Cached)
# ---------------------------------------------------------------------------

def _get_xtts_model():
    patch_torchaudio_soundfile()
    os.environ.setdefault("COQUI_TOS_AGREED", "1")
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device in _XTTS_CACHE:
        return _XTTS_CACHE[device]

    # Coqui TTS >= 0.27 raises ImportError on PyTorch >= 2.9 unless torchcodec spec exists,
    # even though actual audio IO is already safely handled via soundfile above.
    if "torchcodec" not in sys.modules:
        from importlib.machinery import ModuleSpec

        tc_stub = ModuleType("torchcodec")
        tc_stub.__spec__ = ModuleSpec("torchcodec", None)
        sys.modules["torchcodec"] = tc_stub

    # Coqui XTTS GPT2InferenceModel uses `past_key_values` while transformers >= 5.20 passes `cache`
    from TTS.tts.layers.xtts.gpt_inference import GPT2InferenceModel

    if not getattr(GPT2InferenceModel, "_cache_kwarg_patched", False):
        _orig_gpt2_fwd = GPT2InferenceModel.forward

        def _compat_gpt2_fwd(self_m, *args, past_key_values=None, **kwargs):
            if past_key_values is None and "cache" in kwargs:
                past_key_values = kwargs.pop("cache")
            return _orig_gpt2_fwd(self_m, *args, past_key_values=past_key_values, **kwargs)

        GPT2InferenceModel.forward = _compat_gpt2_fwd  # type: ignore[method-assign]
        GPT2InferenceModel._cache_kwarg_patched = True  # type: ignore[attr-defined]

    from TTS.api import TTS

    print(f"[XTTS] Loading XTTS v2 on {device}...")
    tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
    bundle = (tts.synthesizer.tts_model, device, torch)
    _XTTS_CACHE[device] = bundle
    return bundle


def _get_xtts_latents(model: Any, device: str, torch_mod: Any, profile: SpeakerVoiceProfile):
    sources = [str(p) for p in profile.clip_paths if p.exists()]
    if not sources and profile.reference_wav.exists():
        sources = [str(profile.reference_wav)]
    if not sources:
        raise FileNotFoundError(f"No reference audio clips for {profile.speaker_id}")

    cache_pt = profile.clips_dir.parent / "voice_latents.pt"
    newest = max(os.path.getmtime(p) for p in sources)
    if cache_pt.is_file() and os.path.getmtime(str(cache_pt)) > newest:
        try:
            try:
                d = torch_mod.load(str(cache_pt), map_location=device, weights_only=False)
            except TypeError:
                d = torch_mod.load(str(cache_pt), map_location=device)
            return d["gpt"].to(device), d["spk"].to(device)
        except Exception:
            pass

    try:
        gpt, spk = model.get_conditioning_latents(
            audio_path=sources,
            gpt_cond_len=30,
            gpt_cond_chunk_len=6,
            max_ref_length=60,
        )
    except TypeError:
        gpt, spk = model.get_conditioning_latents(audio_path=sources)

    try:
        torch_mod.save({"gpt": gpt.detach().cpu(), "spk": spk.detach().cpu()}, str(cache_pt))
    except Exception:
        pass
    return gpt, spk


def _tidy_xtts_chunk(w: np.ndarray, sr: int = SYNTH_SR) -> np.ndarray:
    w = np.asarray(w, dtype=np.float32).squeeze()
    if w.size == 0:
        return w
    # Keep soft final aspirated consonant releases intact (top_db=48 + 25ms tail pad)
    w, _ = librosa.effects.trim(w, top_db=48)
    pad = np.zeros(int(sr * 0.025), dtype=np.float32)
    w = np.concatenate([w, pad])
    n = int(sr * 0.012)
    if w.size > 2 * n:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        w = w.copy()
        w[:n] *= ramp
        w[-n:] *= ramp[::-1]
    return w


def _insert_internal_pauses(
    y: np.ndarray,
    sr: int,
    utt: Utterance,
    skip_near_rels: Optional[list[float]] = None,
    punct_cues: Optional[list[_PunctCue]] = None,
) -> np.ndarray:
    """
    Insert breath and dramatic pauses cleanly at low-energy inter-word valleys from both
    original actor silence valleys (`utt.internal_pauses`) and unplaced punctuation cues.
    """
    orig_pauses = list(getattr(utt, "internal_pauses", None) or [])
    candidate_pauses: list[tuple[float, float, bool]] = []  # (rel_pos, dur_s, is_punct)
    for rel_p, dur_p in orig_pauses:
        if skip_near_rels and any(abs(rel_p - s) <= 0.20 for s in skip_near_rels):
            continue
        candidate_pauses.append((float(rel_p), float(dur_p), False))

    if punct_cues:
        for cue in punct_cues:
            if cue.target_pause_s <= 0.0:
                continue
            if skip_near_rels and any(abs(cue.rel_char_end - s) <= 0.20 for s in skip_near_rels):
                continue
            # Merge with an existing acoustic pause near the same clause boundary instead of double-cutting
            merged_near = False
            for idx_e, (er, ed, ep) in enumerate(candidate_pauses):
                if abs(er - cue.rel_char_end) <= 0.22:
                    candidate_pauses[idx_e] = (cue.rel_char_end, max(ed, cue.target_pause_s), True)
                    merged_near = True
                    break
            if not merged_near:
                candidate_pauses.append((cue.rel_char_end, cue.target_pause_s, True))

    if not candidate_pauses or len(y) < int(0.75 * sr):
        return y
    has_punct_only = any(is_p for _, _, is_p in candidate_pauses)
    if utt.duration_s < (1.2 if has_punct_only else 2.6):
        return y

    cur_dur = len(y) / sr
    avail_room = max(0.0, utt.duration_s - cur_dur - 0.04)
    min_req_room = 0.10 if has_punct_only else 0.18
    if avail_room < min_req_room:
        return y

    req_total = sum(d for _, d, _ in candidate_pauses)
    scale = min(1.0, avail_room / max(req_total, 1e-6))

    hop = max(1, int(0.010 * sr))
    win = max(hop * 2, int(0.050 * sr))
    rms = librosa.feature.rms(y=y, frame_length=win, hop_length=hop, center=True)[0]
    win_fine = max(hop * 2, int(0.025 * sr))
    rms_fine = librosa.feature.rms(y=y, frame_length=win_fine, hop_length=hop, center=True)[0]
    from scipy.ndimage import uniform_filter1d

    smooth_rms = uniform_filter1d(rms, size=7, mode="nearest")
    smooth_fine = uniform_filter1d(rms_fine, size=3, mode="nearest")
    med_act = float(np.median(smooth_rms[smooth_rms > (np.max(smooth_rms) * 0.08)])) if np.any(smooth_rms > 0) else 1.0
    med_fine = float(np.median(smooth_fine[smooth_fine > (np.max(smooth_fine) * 0.08)])) if np.any(smooth_fine > 0) else 1.0

    cuts: list[tuple[int, float]] = []
    n_len = len(y)
    min_gap_samples = int(0.55 * sr) if has_punct_only else int(0.90 * sr)
    for rel_pos, dur_s, is_punct in sorted(candidate_pauses, key=lambda p: p[0]):
        eff_gap = dur_s * scale
        if eff_gap < (0.09 if is_punct else 0.16):
            continue
        lo_clip = 0.08 if is_punct else 0.14
        hi_clip = 0.90 if is_punct else 0.86
        target_s = int(np.clip(rel_pos, lo_clip, hi_clip) * n_len)
        rad = int((0.12 if is_punct else 0.18) * n_len)
        margin_s = int((0.15 if is_punct else 0.30) * sr)
        s0 = max(margin_s, target_s - rad)
        s1 = min(n_len - margin_s, target_s + rad)
        if s1 <= s0:
            continue
        env_use = smooth_fine if is_punct else smooth_rms
        ref_use = med_fine if is_punct else med_act
        f0 = max(0, s0 // hop)
        f1 = min(len(env_use), s1 // hop)
        if f1 <= f0:
            continue
        best_f = f0 + int(np.argmin(env_use[f0:f1]))
        # Require a true inter-word silence dip so stop-consonants never split mid-word
        max_ratio = 0.16 if is_punct else 0.10
        if float(env_use[best_f]) > max_ratio * ref_use:
            continue
        cut_s = min(n_len - 1, best_f * hop)
        if cuts and (cut_s - cuts[-1][0]) < min_gap_samples:
            continue
        cuts.append((cut_s, eff_gap))

    if not cuts:
        return y

    fade_out = int(0.024 * sr)
    fade_in = int(0.016 * sr)
    parts: list[np.ndarray] = []
    prev = 0
    for cut_idx, gap_sec in cuts:
        seg = y[prev:cut_idx].copy()
        if len(seg) > 2 * fade_out:
            seg[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
        parts.append(seg)
        parts.append(np.zeros(int(round(gap_sec * sr)), dtype=np.float32))
        prev = cut_idx

    tail = y[prev:].copy()
    if len(tail) > 2 * fade_in:
        tail[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    parts.append(tail)
    return np.concatenate(parts).astype(np.float32)


def _normalize_boundary_pauses(
    y: np.ndarray,
    sr: int,
    words: list[str],
    cues: list[_PunctCue],
    wb_words: list[tuple[float, float, str]],
    utt: Utterance,
) -> tuple[np.ndarray, list[tuple[float, float, str]], list[float]]:
    """
    Normalize exact WordBoundary gaps in Edge-TTS audio before OpenVoice conversion:
      - Trims oversized Edge-TTS dead sentence breaks (~0.95s) down to crisp breath gaps (~0.24s)
      - Expands swallowed comma/dash pauses up to natural clause cadence (~0.13-0.24s)
    Returns (adjusted_y, shifted_wb_words, handled_rel_positions).
    """
    if not wb_words or not cues or len(y) < int(0.4 * sr):
        return y, wb_words, []

    aligned = _align_cues_to_audio(words, cues, y, sr, wb_words=wb_words)
    orig_pauses = list(getattr(utt, "internal_pauses", None) or [])
    planned_targets: list[tuple[_AlignedCue, float]] = []
    for ac in aligned:
        if ac.cue.target_pause_s <= 0.0 or ac.next_word_start_s is None:
            continue
        t_pause = ac.cue.target_pause_s
        for rel_o, dur_o in orig_pauses:
            if abs(rel_o - ac.cue.rel_char_end) <= 0.24:
                t_pause = max(t_pause, min(0.42, dur_o * 0.78))
        planned_targets.append((ac, t_pause))

    if not planned_targets:
        return y, wb_words, []

    cur_dur = len(y) / sr
    cur_gaps = sum(max(0.0, (ac.next_word_start_s or ac.span_end_s) - ac.span_end_s) for ac, _ in planned_targets)
    spoken_dur = max(0.25, cur_dur - cur_gaps)
    avail_pauses = max(0.24, utt.duration_s * 1.12 - spoken_dur)
    tot_target = sum(tp for _, tp in planned_targets)
    scale = min(1.0, avail_pauses / max(tot_target, 1e-6))

    hop = max(1, int(0.005 * sr))
    rms = librosa.feature.rms(y=y, frame_length=max(hop * 2, int(0.020 * sr)), hop_length=hop, center=True)[0]
    fade_out = int(0.014 * sr)
    fade_in = int(0.012 * sr)

    parts: list[np.ndarray] = []
    handled_rels: list[float] = []
    shift_events: list[tuple[float, float]] = []  # (orig_cut_s, time_delta_s)
    prev_samp = 0
    n_len = len(y)

    for ac, tp in planned_targets:
        nxt_s = ac.next_word_start_s
        if nxt_s is None:
            continue
        cur_gap = nxt_s - ac.span_end_s
        eff_target = max(0.09, tp * scale)
        # Leave small well-paced gaps untouched unless notably too long or too short
        if abs(cur_gap - eff_target) <= 0.035 and cur_gap <= 0.36:
            handled_rels.append(ac.cue.rel_char_end)
            continue

        # Locate quietest sample between trailing consonant release and next word onset
        left_s = min(nxt_s, ac.span_end_s + 0.012)
        right_s = max(left_s, nxt_s - 0.008)
        f0 = max(0, int(left_s * sr) // hop)
        f1 = min(len(rms), max(f0 + 1, int(right_s * sr) // hop + 1))
        if cur_gap > eff_target + 0.04:
            # Trim bloated Edge-TTS silence gap down cleanly while preserving word release & onset margin
            cut_a = max(prev_samp, int(left_s * sr))
            cut_b = max(cut_a, min(n_len, int(right_s * sr)))
            rem_sil_s = max(0.0, eff_target - 0.020)
        else:
            best_f = f0 + int(np.argmin(rms[f0:f1])) if f1 > f0 else int(0.5 * (left_s + right_s) * sr) // hop
            cut_a = max(prev_samp, min(n_len - 1, best_f * hop))
            cut_b = cut_a
            rem_sil_s = max(0.0, eff_target - cur_gap)

        if cut_a < prev_samp:
            continue
        seg = y[prev_samp:cut_a].copy()
        if len(seg) > 2 * fade_out:
            seg[-fade_out:] *= np.linspace(1.0, 0.0, fade_out, dtype=np.float32)
        parts.append(seg)
        sil_len = int(round(rem_sil_s * sr))
        if sil_len > 0:
            parts.append(np.zeros(sil_len, dtype=np.float32))
        delta_s = (sil_len - (cut_b - cut_a)) / sr
        shift_events.append((cut_b / sr, delta_s))
        handled_rels.append(ac.cue.rel_char_end)
        prev_samp = cut_b

    if not parts:
        return y, wb_words, handled_rels

    tail = y[prev_samp:].copy()
    if len(tail) > 2 * fade_in:
        tail[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
    parts.append(tail)
    y_out = np.concatenate(parts).astype(np.float32)

    shifted_wb: list[tuple[float, float, str]] = []
    for ws, we, tok in wb_words:
        off_delta = sum(d for t_cut, d in shift_events if ws >= t_cut - 0.02)
        shifted_wb.append((max(0.0, ws + off_delta), max(0.0, we + off_delta), tok))

    return y_out, shifted_wb, handled_rels


def _shape_f0_and_effort_for_cues(
    t_tts: np.ndarray,
    base_semi: np.ndarray,
    v_mask: np.ndarray,
    ref_med: float,
    aligned_cues: list[_AlignedCue],
    arousal: float = 0.65,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Universally apply punctuation-specific intonation contours (? rising/WH-focus,
    ! exclamative climax & energy, , continuative lift, . declarative settle, ... trail)
    on top of base semitones without overriding already expressive TTS contours.
    Returns (shaped_voiced_semi, per_frame_gain_db).
    """
    from scipy.ndimage import gaussian_filter1d

    out_semi = np.asarray(base_semi, dtype=np.float64).copy()
    db_frames = np.zeros(len(t_tts), dtype=np.float32)
    if out_semi.size < 4 or not aligned_cues:
        return out_semi, db_frames

    t_v = t_tts[v_mask]
    delta_semi = np.zeros_like(out_semi)
    utter_ref_semi = float(np.clip(np.median(out_semi), -0.8, 1.2))

    for ac in aligned_cues:
        in_phrase = (t_v >= ac.span_start_s - 0.025) & (t_v <= ac.span_end_s + 0.025)
        p_idx = np.where(in_phrase)[0]
        if p_idx.size < 3:
            continue

        tail_idx = p_idx[t_v[p_idx] >= (ac.tail_start_s - 0.015)]
        if tail_idx.size < 2:
            tail_idx = p_idx[-max(2, p_idx.size // 3):]
        body_idx = p_idx[t_v[p_idx] < t_v[tail_idx[0]]]
        if body_idx.size < 2:
            body_idx = p_idx[: max(2, (p_idx.size * 2) // 3)]

        body_semi = float(np.clip(np.median(out_semi[body_idx]), -1.8, 1.8))
        tag_anchor_semi = max(body_semi, utter_ref_semi) if ac.cue.question_kind == "tag" else max(body_semi, utter_ref_semi - 0.4)
        cur_tail_semi = float(np.median(out_semi[tail_idx[-max(2, tail_idx.size // 2):]]))
        frac_tail = np.linspace(0.0, 1.0, tail_idx.size)
        ease_tail = 0.5 * (1.0 - np.cos(np.pi * np.minimum(1.0, frac_tail / 0.85)))

        p_type = ac.cue.punct
        if "?" in p_type:
            is_emph = (p_type == "?!")
            if ac.cue.question_kind in ("tag", "yn", ""):
                tgt = min(4.6, tag_anchor_semi + (3.6 if ac.cue.question_kind == "tag" else 3.1) + (0.6 if is_emph else 0.0))
                need = tgt - cur_tail_semi
                if need > 0.25:
                    delta_semi[tail_idx] += min(need, 6.2) * ease_tail
                # Prevent final syllable sag inside a polar/tag question tail
                hi_half = tail_idx[tail_idx.size // 2 :]
                floor_tail = min(tgt - 0.3, tag_anchor_semi + 2.2)
                proj = out_semi[hi_half] + delta_semi[hi_half]
                delta_semi[hi_half] += np.maximum(0.0, floor_tail - proj)
            else:
                # WH-question: lift WH focus + sustain inquisitive ending instead of SVO period fall
                wh_s = ac.wh_start_s if ac.wh_start_s is not None else float(t_v[tail_idx[0]])
                focus_idx = p_idx[(t_v[p_idx] >= wh_s - 0.03) & (t_v[p_idx] <= ac.span_end_s + 0.03)]
                if focus_idx.size < 2:
                    focus_idx = tail_idx
                cur_focus = float(np.median(out_semi[focus_idx[-max(2, focus_idx.size // 2):]]))
                tgt_wh = min(3.8, body_semi + 2.2 + (0.6 if is_emph else 0.0))
                if cur_focus < tgt_wh - 0.3:
                    f_frac = np.linspace(0.0, 1.0, focus_idx.size)
                    f_ease = 0.5 * (1.0 - np.cos(np.pi * np.minimum(1.0, f_frac * 1.25)))
                    delta_semi[focus_idx] += min(tgt_wh - cur_focus, 4.8) * f_ease
                hi_wh = tail_idx[tail_idx.size // 2 :]
                floor_wh = min(tgt_wh - 0.3, body_semi + 1.3)
                proj_wh = out_semi[hi_wh] + delta_semi[hi_wh]
                delta_semi[hi_wh] += np.maximum(0.0, floor_wh - proj_wh)

            f_q = (t_tts >= max(ac.span_start_s, ac.tail_start_s - 0.08)) & (t_tts <= ac.span_end_s + 0.04)
            db_frames[f_q] = np.maximum(db_frames[f_q], 1.5 if is_emph else 0.7)

        elif p_type == "!":
            out_semi[p_idx] = np.clip(body_semi + 1.18 * (out_semi[p_idx] - body_semi), -3.6, 4.8)
            late_idx = p_idx[int(p_idx.size * 0.35):] if p_idx.size >= 5 else p_idx
            cur_late = float(np.median(out_semi[late_idx]))
            if cur_late < body_semi + 1.1:
                u_l = np.linspace(0.0, 1.0, late_idx.size)
                # Expressive peak on late body tapering cleanly to assertive finish
                arc = np.sin(np.pi * np.clip(u_l * 0.85 + 0.08, 0.0, 1.0)) ** 0.85
                delta_semi[late_idx] += min((body_semi + 2.1) - cur_late, 3.8) * arc
            f_ex = (t_tts >= ac.span_start_s - 0.02) & (t_tts <= ac.span_end_s + 0.04)
            if np.any(f_ex):
                idx_ex = np.where(f_ex)[0]
                gain_prof = np.linspace(0.4, 2.3, idx_ex.size, dtype=np.float32)
                db_frames[idx_ex] = np.maximum(db_frames[idx_ex], gain_prof)

        elif p_type in (",", "\u2014"):
            pre_idx = p_idx[t_v[p_idx] >= max(ac.span_start_s, ac.span_end_s - 0.18)]
            if pre_idx.size >= 2:
                cur_pre = float(np.median(out_semi[pre_idx]))
                if cur_pre < body_semi - 0.5:
                    u_c = np.linspace(0.0, 1.0, pre_idx.size)
                    delta_semi[pre_idx] += min((body_semi + 0.55) - cur_pre, 2.4) * (0.5 * (1.0 - np.cos(np.pi * u_c)))

        elif p_type == "...":
            # Soft suspension plateau without hard downward drop or rising question
            u_e = np.linspace(0.0, 1.0, tail_idx.size)
            e_ramp = 0.5 * (1.0 - np.cos(np.pi * u_e))
            delta_semi[tail_idx] += float(np.clip((body_semi + 0.1) - cur_tail_semi, -2.0, 2.0)) * e_ramp
            f_tr = (t_tts >= ac.tail_start_s) & (t_tts <= ac.span_end_s + 0.04)
            db_frames[f_tr] = np.minimum(db_frames[f_tr], -1.4)

        else:
            # Declarative period: settle calmly downward when TTS accidentally spiked up like a question
            if arousal < 1.15 and cur_tail_semi > body_semi + 0.5:
                tgt_d = max(-2.4, body_semi - 1.2)
                delta_semi[tail_idx] += float(np.clip(tgt_d - cur_tail_semi, -5.0, 0.0)) * ease_tail

    if delta_semi.size >= 4:
        delta_semi = gaussian_filter1d(delta_semi, sigma=1.4, mode="nearest")
    shaped_semi = np.clip(out_semi + delta_semi, -3.8, 4.9)
    if db_frames.size >= 4 and np.any(db_frames != 0):
        db_frames = gaussian_filter1d(db_frames, sigma=2.5, mode="nearest").astype(np.float32)
    return shaped_semi, db_frames


def _semi_to_hz(semi_pt: float, ref_med: float, hz_floor: float, hz_ceil: float) -> float:
    """Convert semitone offset to Hz with smooth soft-knee compression for deep baritone voices."""
    if semi_pt < -2.4:
        semi_pt = -2.4 + 0.45 * (semi_pt + 2.4)
    return float(np.clip(ref_med * (2.0 ** (semi_pt / 12.0)), hz_floor, hz_ceil))


def _apply_db_curve(y: np.ndarray, sr: int, t_tts: np.ndarray, db_frames: np.ndarray) -> np.ndarray:
    """Apply smooth framewise gain curve (dB) with soft peak protection."""
    if db_frames.size == 0 or not np.any(np.abs(db_frames) > 0.05) or len(y) < 16:
        return y
    t_samp = np.linspace(0.0, max(len(y) / sr, 1e-6), len(y), endpoint=False)
    gain_db = np.interp(t_samp, t_tts, db_frames, left=float(db_frames[0]), right=float(db_frames[-1]))
    out = (y * (10.0 ** (gain_db / 20.0))).astype(np.float32)
    pk = float(np.max(np.abs(out))) or 1.0
    return out * (0.94 / pk) if pk > 0.95 else out


def _apply_tail_energy_floor(y: np.ndarray, sr: int, max_boost_db: float = 4.0) -> np.ndarray:
    """Gently lift the final 20% of a synthesized line if it drops >6 dB below its active median."""
    if len(y) < int(1.2 * sr):
        return y
    win = max(1, int(0.05 * sr))
    n_frames = len(y) // win
    if n_frames < 10:
        return y
    frames = y[: n_frames * win].reshape(n_frames, win)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms + 1e-9)
    active = db[db > (float(np.max(db)) - 22.0)]
    if active.size < 4:
        return y
    med_db = float(np.median(active))
    tail_start = int(0.80 * n_frames)
    tail_active = db[tail_start:][db[tail_start:] > (float(np.max(db)) - 26.0)]
    if tail_active.size == 0:
        return y
    drop_db = med_db - float(np.median(tail_active))
    if drop_db <= 6.0:
        return y
    boost = min(max_boost_db, (drop_db - 6.0) * 0.65)
    t_samp = np.linspace(0.0, 1.0, len(y), endpoint=False)
    gain_db = np.interp(t_samp, [0.0, 0.78, 0.90, 1.0], [0.0, 0.0, boost, boost])
    out = (y * (10.0 ** (gain_db / 20.0))).astype(np.float32)
    pk = float(np.max(np.abs(out))) or 1.0
    return out * (0.94 / pk) if pk > 0.95 else out


def _apply_active_effort_envelope(
    y: np.ndarray,
    sr: int,
    ref_segment_wav: Optional[Path],
    exponent: float = 0.25,
    lo: float = 0.80,
    hi: float = 1.25,
) -> np.ndarray:
    """
    Shape active-speech loudness dynamics strictly from the reference speaker's active
    syllables (ignoring silent pause valleys to prevent mid-word pumping).
    """
    if ref_segment_wav is None or not ref_segment_wav.exists() or len(y) < int(0.4 * sr):
        return y
    try:
        from scipy.ndimage import gaussian_filter1d

        y_r, sr_r = sf.read(str(ref_segment_wav), dtype="float32", always_2d=True)
        y_r_m = y_r.mean(axis=1)
        if sr_r != sr:
            y_r_m = librosa.resample(y_r_m, orig_sr=sr_r, target_sr=sr)

        rms_r = librosa.feature.rms(y=y_r_m, frame_length=int(0.025 * sr), hop_length=int(0.010 * sr))[0]
        if rms_r.size < 6:
            return y
        # Active speech frames ONLY — silent pauses excluded
        act_thresh_r = max(1e-4, float(np.percentile(rms_r, 95)) * 0.14)
        rms_r_act = rms_r[rms_r > act_thresh_r]
        if rms_r_act.size < 4:
            return y

        rms_t = librosa.feature.rms(y=y, frame_length=int(0.025 * sr), hop_length=int(0.010 * sr))[0]
        if rms_t.size < 4:
            return y
        act_thresh_t = max(1e-4, float(np.percentile(rms_t, 95)) * 0.10)
        mean_r = float(np.mean(rms_r_act)) or 1.0
        mean_t = float(np.mean(rms_t[rms_t > act_thresh_t])) if np.any(rms_t > act_thresh_t) else (float(np.mean(rms_t)) or 1.0)

        rel_r = gaussian_filter1d(rms_r_act / mean_r, sigma=4.5)
        mapped_rel = np.interp(np.linspace(0, 1, len(rms_t)), np.linspace(0, 1, len(rel_r)), rel_r)
        rel_t = gaussian_filter1d(rms_t / mean_t, sigma=4.5)
        gain_curve = np.clip((np.maximum(mapped_rel, 0.25) / np.maximum(rel_t, 0.25)) ** exponent, lo, hi)
        sample_gain = np.interp(np.arange(len(y)), np.linspace(0, len(y), len(gain_curve)), gain_curve)
        out = (y * sample_gain).astype(np.float32)
        pk = float(np.max(np.abs(out))) or 1.0
        return out * (0.94 / pk) if pk > 0.95 else out
    except Exception:
        return y


def _anchor_xtts_pitch(
    y: np.ndarray,
    sr: int,
    target_f0_hz: Optional[float],
    utt: Optional[Utterance] = None,
    target_lang: str = "hi",
) -> np.ndarray:
    """
    Stabilize XTTS macro pitch & upper-octave excursions toward target_f0_hz while applying
    universal punctuation intonation (? rising/WH-focus, ! emphasis, , lift, . settle).
    """
    if not target_f0_hz or target_f0_hz < 60.0 or len(y) < int(0.4 * sr):
        return y
    try:
        import parselmouth
        call = importlib.import_module("parselmouth.praat").call

        from core.voice_profiler import estimate_pitch_stats

        cur_med, _, vr = estimate_pitch_stats(y, sr, fmin=55.0, fmax=480.0, prior_f0_hz=target_f0_hz)
        if cur_med <= 0.0 or vr < 0.04:
            return y

        peak = float(np.max(np.abs(y))) or 1.0
        ceil = min(480.0, max(260.0, float(target_f0_hz) * 2.4))
        snd = parselmouth.Sound((y / peak).astype(np.float64), sampling_frequency=float(sr))
        pitch = snd.to_pitch_ac(pitch_floor=55.0, pitch_ceiling=ceil, octave_cost=0.04, voiced_unvoiced_cost=0.14)
        f0 = pitch.selected_array["frequency"]
        t = pitch.xs()
        v_mask = f0 > 0
        v = f0[v_mask]
        if v.size < 6:
            return y

        aligned_cues: list[_AlignedCue] = []
        if utt is not None and (getattr(utt, "translated_text", "") or "").strip():
            words, cues = _extract_punctuation_cues(utt.translated_text, target_lang, source_text=utt.source_text)
            aligned_cues = _align_cues_to_audio(words, cues, y, sr, wb_words=None)

        semi_diff = 12.0 * np.log2(max(target_f0_hz, 1e-6) / max(cur_med, 1e-6))
        p85 = float(np.percentile(v, 85))
        if abs(semi_diff) <= 0.45 and p85 <= target_f0_hz * 1.42 and not aligned_cues:
            return y

        low_floor = max(56.0, float(target_f0_hz) * 0.74)
        hz_ceil = min(465.0, max(240.0, float(target_f0_hz) * 1.55))
        adj_f0 = np.zeros_like(v, dtype=np.float64)
        for idx_v, fo in enumerate(v):
            if fo > target_f0_hz * 1.48:
                fo_adj = fo * 0.5 if fo * 0.5 >= low_floor else target_f0_hz * 1.22
                adj_f0[idx_v] = float(np.clip(0.55 * fo_adj + 0.45 * target_f0_hz, low_floor, target_f0_hz * 1.38))
            elif fo > target_f0_hz * 1.18:
                adj_f0[idx_v] = float(np.clip(target_f0_hz + (fo - target_f0_hz) * 0.48, low_floor, target_f0_hz * 1.35))
            elif fo < target_f0_hz * 0.72:
                adj_f0[idx_v] = float(np.clip(0.65 * fo + 0.35 * target_f0_hz, 62.0, target_f0_hz * 1.28))
            else:
                adj_f0[idx_v] = float(np.clip(0.78 * fo + 0.22 * target_f0_hz, low_floor, target_f0_hz * 1.26))

        base_semi = 12.0 * np.log2(np.maximum(adj_f0, 1e-6) / max(float(target_f0_hz), 1e-6))
        arousal = float(getattr(utt, "emotion_arousal", 0.65)) if utt is not None else 0.65
        shaped_semi, db_frames = _shape_f0_and_effort_for_cues(
            t_tts=t,
            base_semi=base_semi,
            v_mask=v_mask,
            ref_med=float(target_f0_hz),
            aligned_cues=aligned_cues,
            arousal=arousal,
        )

        manip = call(snd, "To Manipulation", 0.01, 55.0, ceil)
        pt = call("Create PitchTier", "anchor", 0.0, snd.duration)
        v_idx = 0
        for tv, fo in zip(t, f0):
            if fo > 0:
                new_f = _semi_to_hz(float(shaped_semi[v_idx]), float(target_f0_hz), low_floor, hz_ceil)
                call(pt, "Add point", float(tv), new_f)
                v_idx += 1

        call([manip, pt], "Replace pitch tier")
        res = call(manip, "Get resynthesis (overlap-add)")
        out = (res.values[0] * peak).astype(np.float32)
        if len(out) < len(y) // 2:
            return y
        return _apply_db_curve(out, sr, t, db_frames)
    except Exception:
        return y


def _score_candidate(
    w: np.ndarray,
    profile: SpeakerVoiceProfile,
    target_f0: Optional[float],
    min_sec: float = 0.35,
    max_sec: Optional[float] = None,
) -> float:
    from core.voice_profiler import estimate_pitch_stats

    dur = len(w) / SYNTH_SR
    y22 = librosa.resample(w, orig_sr=SYNTH_SR, target_sr=22050)
    score = 0.0
    # Penalize both clipped/truncated takes AND trailing XTTS hallucinations on short clauses
    if dur < min_sec:
        score += 12.0 * (min_sec - dur)
    if max_sec is not None and dur > max_sec:
        score += 7.0 * (dur - max_sec)
    if profile.mfcc_mean:
        ref_mfcc = np.asarray(profile.mfcc_mean, dtype=float)
        mf = np.mean(librosa.feature.mfcc(y=y22, sr=22050, n_mfcc=20), axis=1)
        score += 0.16 * float(np.linalg.norm(mf[1:13] - ref_mfcc[1:13]))

    ref_f0 = target_f0 or profile.f0_median_hz
    med, std_semi, vr = estimate_pitch_stats(y22, 22050, fmin=55.0, fmax=480.0, prior_f0_hz=ref_f0)
    if vr < 0.15:
        score += 4.0 * (0.15 - vr)
    if med > 0.0 and ref_f0 > 0.0:
        score += abs(12.0 * np.log2(max(med, 1e-6) / max(ref_f0, 1e-6)))
        score += 1.8 * abs(std_semi - profile.f0_std_semitones)
    return score


def _synthesize_xtts_utterance(
    utt: Utterance,
    target_lang: str,
    profile: SpeakerVoiceProfile,
    out_wav: Path,
    ref_segment_wav: Optional[Path] = None,
    n_candidates: int = 2,
    temperature: float = 0.65,
) -> Path:
    model, device, torch_mod = _get_xtts_model()
    gpt, spk = _get_xtts_latents(model, device, torch_mod, profile)

    xtts_lang = SUPPORTED_TARGET_LANGUAGES.get(target_lang, {}).get("xtts_code", "hi")
    norm_text = normalize_for_tts(utt.translated_text, xtts_lang)
    subchunks = _split_subchunks(norm_text, xtts_lang, max_len=145)
    if not subchunks:
        sf.write(str(out_wav), np.zeros(int(0.25 * SYNTH_SR), dtype=np.float32), SYNTH_SR)
        return out_wav

    def _run_pass(speed_val: float) -> np.ndarray:
        print(f"[XTTS] Utterance {utt.index}: synthesizing {len(subchunks)} clause(s) at speed={speed_val:.2f}...")
        pieces: list[np.ndarray] = []
        for idx, (chunk_txt, pause_s) in enumerate(subchunks):
            takes = []
            is_short = len(chunk_txt) <= 45
            max_short_speed = 1.18 if target_dur < 1.8 else 1.12
            c_speed = float(np.clip(speed_val, 0.96, max_short_speed)) if is_short else speed_val
            c_temp = min(temperature, 0.45) if is_short else temperature
            c_rep = 2.6 if is_short else 2.2
            exp_sec = max(0.35, len(chunk_txt) / 19.0 / max(c_speed, 0.7))
            max_exp_sec = max(1.9, len(chunk_txt) / 8.0 / max(c_speed, 0.7))
            for k in range(max(1, n_candidates)):
                torch_mod.manual_seed(42 + utt.index * 17 + k * 101 + idx)
                kwargs = dict(text=chunk_txt, language=xtts_lang, gpt_cond_latent=gpt, speaker_embedding=spk)
                try:
                    res = model.inference(
                        **kwargs,
                        temperature=c_temp,
                        length_penalty=1.0,
                        repetition_penalty=c_rep,
                        top_k=50,
                        top_p=0.88,
                        speed=c_speed,
                        enable_text_splitting=False,
                    )
                except TypeError:
                    res = model.inference(**kwargs)
                wav_arr = _tidy_xtts_chunk(np.asarray(res["wav"], dtype=np.float32))
                if wav_arr.size > int(0.15 * SYNTH_SR):
                    takes.append(wav_arr)
            if not takes:
                continue
            best = (
                takes[0]
                if len(takes) == 1
                else min(takes, key=lambda c: _score_candidate(c, profile, utt.target_f0_hz, min_sec=exp_sec, max_sec=max_exp_sec))
            )
            gap = np.zeros(int(pause_s / max(c_speed, 0.5) * SYNTH_SR), dtype=np.float32)
            pieces.extend([best, gap])
        if not pieces:
            return np.zeros(int(0.25 * SYNTH_SR), dtype=np.float32)
        return np.concatenate(pieces[:-1])

    # Cap XTTS speed inside [0.96, 1.12] to prevent short-phrase phoneme skips/tail hallucinations,
    # leaving remaining slot fit cleanly to pitch-preserving FFmpeg atempo.
    target_dur = utt.active_speech_s if getattr(utt, "active_speech_s", None) else utt.duration_s
    est_xtts_sec = max(0.35, len(norm_text) / 13.5)
    max_init = 1.18 if target_dur < 1.8 else 1.12
    init_speed = float(np.clip(est_xtts_sec / max(0.55, target_dur), 0.96, max_init))

    y = _run_pass(init_speed)
    cur_dur = len(y) / SYNTH_SR

    if cur_dur > max(2.4, target_dur * 1.85):
        if device == "cpu" and cur_dur > max(3.2, target_dur * 2.1):
            pass  # Avoid spending minutes on a slow CPU XTTS retry that will hit sanity fallback anyway
        else:
            y_retry = _run_pass(min(MAX_SPEED, max(init_speed + 0.08, 1.20)))
            if 0.25 <= (len(y_retry) / SYNTH_SR) < cur_dur:
                y = y_retry
                cur_dur = len(y) / SYNTH_SR
    elif device == "cuda" and target_dur >= 0.6 and cur_dur > 0 and abs(cur_dur - target_dur) / target_dur > DURATION_TOLERANCE:
        adj_speed = float(np.clip(init_speed * (cur_dur / target_dur), MIN_SPEED, MAX_SPEED))
        if abs(adj_speed - init_speed) > 0.06:
            y = _run_pass(adj_speed)

    _, p_cues = _extract_punctuation_cues(utt.translated_text, target_lang, source_text=utt.source_text)
    y = _anchor_xtts_pitch(y, SYNTH_SR, utt.target_f0_hz or profile.f0_median_hz, utt=utt, target_lang=target_lang)
    y = _apply_active_effort_envelope(y, SYNTH_SR, ref_segment_wav, exponent=0.26, lo=0.82, hi=1.24)
    y = _insert_internal_pauses(y, SYNTH_SR, utt, punct_cues=p_cues)
    y = _apply_tail_energy_floor(y, SYNTH_SR)
    sf.write(str(out_wav), y.astype(np.float32), SYNTH_SR)
    return out_wav


# ---------------------------------------------------------------------------
# Engine B: Edge-TTS + OpenVoice V2 + Segment-Locked Dynamic Praat Prosody
# ---------------------------------------------------------------------------

def _run_async(coro: Any) -> Any:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if loop and loop.is_running():
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result(timeout=120)
    return asyncio.run(coro)


async def _edgetts_save_with_boundaries(
    text: str,
    voice: str,
    rate: str,
    pitch: str,
    dest: Path,
) -> list[tuple[float, float, str]]:
    """Synthesize via Edge-TTS streaming audio and exact millisecond WordBoundary events."""
    import edge_tts

    clean_text = (text or "").strip() or "।"
    attempts = [
        (clean_text, rate, pitch),
        (clean_text, rate, pitch),
        (clean_text, "+0%", "+0Hz"),
        (f"{clean_text} ", "+0%", "+0Hz"),
    ]
    last_exc: Optional[Exception] = None
    for idx, (t_txt, t_rate, t_pitch) in enumerate(attempts):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.unlink(missing_ok=True)
        try:
            comm = edge_tts.Communicate(
                text=t_txt,
                voice=voice,
                rate=t_rate,
                pitch=t_pitch,
                boundary="WordBoundary",
            )
            audio_buf = bytearray()
            wb_list: list[tuple[float, float, str]] = []
            async for chunk in comm.stream():
                ctype = chunk.get("type")
                if ctype == "audio":
                    audio_buf.extend(chunk.get("data", b""))
                elif ctype == "WordBoundary":
                    off_s = float(chunk.get("offset", 0)) / 1e7
                    dur_s = float(chunk.get("duration", 0)) / 1e7
                    wb_list.append((off_s, off_s + max(0.02, dur_s), str(chunk.get("text") or "")))
            if audio_buf:
                dest.write_bytes(bytes(audio_buf))
            if dest.exists() and dest.stat().st_size > 100:
                await asyncio.sleep(0.15)
                return wb_list
        except Exception as exc:
            last_exc = exc
        await asyncio.sleep(0.6 * (idx + 1))
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"Edge-TTS produced empty audio for {voice}: {clean_text!r}")


async def _edgetts_save(text: str, voice: str, rate: str, pitch: str, dest: Path) -> None:
    await _edgetts_save_with_boundaries(text, voice, rate, pitch, dest)


def _load_openvoice_converter():
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device in _OPENVOICE_CACHE:
        return _OPENVOICE_CACHE[device]

    ov_repo = MODELS_DIR / "openvoice" / "OpenVoice"
    ckpt_dir = MODELS_DIR / "openvoice" / "checkpoints_v2" / "converter"
    cfg_p = ckpt_dir / "config.json"
    ckpt_p = ckpt_dir / "checkpoint.pth"

    if not (ov_repo / "openvoice" / "api.py").exists() or not ckpt_p.exists() or not cfg_p.exists():
        return None

    if str(ov_repo) not in sys.path:
        sys.path.insert(0, str(ov_repo))

    # Avoid importing heavy/optional wavmark dependency when watermark=False
    if "wavmark" not in sys.modules:
        class _DummyWatermark:
            def to(self, *a, **k):
                return None

        stub = ModuleType("wavmark")
        stub.load_model = lambda *a, **k: _DummyWatermark()  # type: ignore[attr-defined]
        sys.modules["wavmark"] = stub

    # ToneColorConverter does not use openvoice.text (V1 BaseSpeakerTTS text cleaners),
    # so stub openvoice.text before importing openvoice.api to avoid unidecode/eng_to_ipa deps.
    importlib.import_module("openvoice")
    if "openvoice.text" not in sys.modules:
        text_stub = ModuleType("openvoice.text")
        text_stub.text_to_sequence = lambda *a, **k: []  # type: ignore[attr-defined]
        sys.modules["openvoice.text"] = text_stub

    ToneColorConverter = importlib.import_module("openvoice.api").ToneColorConverter

    # OpenVoiceBaseClass.__init__ only accepts (config_path, device), not enable_watermark
    conv = ToneColorConverter(str(cfg_p), device=device)
    conv.watermark_model = None
    orig_torch_load = torch.load

    def _compat_load(*args, **kwargs):
        try:
            return orig_torch_load(*args, **dict(kwargs, weights_only=kwargs.get("weights_only", False)))
        except TypeError:
            return orig_torch_load(*args, **kwargs)

    torch.load = _compat_load  # type: ignore[assignment]
    try:
        conv.load_ckpt(str(ckpt_p))
    finally:
        torch.load = orig_torch_load

    _OPENVOICE_CACHE[device] = conv
    print(f"[OpenVoice] V2 ToneColorConverter loaded cleanly on {device}.")
    return conv


def _apply_segment_prosody_morph(
    synth_wav: Path,
    ref_segment_wav: Path,
    out_wav: Path,
    apply_formant_shift: bool = False,
    prior_f0_hz: Optional[float] = None,
    aligned_cues: Optional[list[_AlignedCue]] = None,
    arousal: float = 0.65,
) -> Path:
    """
    Transfer the original movie line's F0 intonation dynamics and RMS amplitude
    envelope onto the synthesized target utterance using single-pass octave-guarded
    Praat PSOLA while enforcing target-language punctuation contours & emphasis.
    """
    try:
        import parselmouth
        call = importlib.import_module("parselmouth.praat").call
        from scipy.ndimage import gaussian_filter1d
        from core.voice_profiler import estimate_pitch_stats

        snd_tts = parselmouth.Sound(str(synth_wav))
        if snd_tts.n_channels > 1:
            snd_tts = snd_tts.convert_to_mono()

        snd_ref = parselmouth.Sound(str(ref_segment_wav))
        if snd_ref.n_channels > 1:
            snd_ref = snd_ref.convert_to_mono()

        y_ref, sr_ref = sf.read(str(ref_segment_wav), dtype="float32")
        if y_ref.ndim > 1:
            y_ref = y_ref.mean(axis=1)
        est_med, _, est_vr = estimate_pitch_stats(y_ref, sr_ref, fmin=55.0, fmax=480.0, prior_f0_hz=prior_f0_hz)
        if prior_f0_hz and prior_f0_hz > 50.0:
            if est_med > 50.0 and est_vr >= 0.10:
                clamped_est = float(np.clip(est_med, prior_f0_hz * 0.84, prior_f0_hz * 1.24))
                ref_med = 0.65 * float(prior_f0_hz) + 0.35 * clamped_est
            else:
                ref_med = float(prior_f0_hz)
        else:
            ref_med = est_med if est_med > 50.0 else 140.0

        pitch_tts = snd_tts.to_pitch(pitch_floor=65.0, pitch_ceiling=480.0)
        f0_tts = pitch_tts.selected_array["frequency"]
        t_tts = pitch_tts.xs()
        dur_tts = snd_tts.duration

        eff_ceil = min(480.0, max(240.0, ref_med * 2.1))
        pitch_ref = snd_ref.to_pitch_ac(
            pitch_floor=max(55.0, ref_med * 0.55),
            pitch_ceiling=eff_ceil,
            octave_cost=0.04,
            voiced_unvoiced_cost=0.14,
        )
        f0_ref = pitch_ref.selected_array["frequency"]

        v_mask = f0_tts > 0
        t_v = t_tts[v_mask]
        voiced_ref = (f0_ref >= ref_med * 0.72) & (f0_ref <= ref_med * 1.42)
        if np.sum(v_mask) > 2:
            t_med = float(np.median(f0_tts[v_mask]))
            raw_t_semi = 12.0 * np.log2(np.maximum(f0_tts[v_mask], 1e-6) / max(t_med, 1e-6))
            ref_spread = (
                float(np.std(12.0 * np.log2(np.maximum(f0_ref[voiced_ref], 1e-6) / max(ref_med, 1e-6))))
                if np.sum(voiced_ref) > 4
                else 2.2
            )
            if not np.isfinite(ref_spread) or ref_spread < 0.8:
                ref_spread = 2.2
            t_std = float(np.std(raw_t_semi)) if raw_t_semi.size > 4 else 2.0
            cal_scale = float(np.clip(ref_spread / max(t_std, 1.8), 0.58, 1.05))
            t_semi = np.clip(raw_t_semi * cal_scale, -2.8, 3.0)
        else:
            t_semi = np.zeros(max(1, int(np.sum(v_mask))), dtype=float)

        cues_list = aligned_cues or []
        if np.sum(voiced_ref) > 2:
            f0_v = f0_ref[voiced_ref]
            semi_v = np.clip(12.0 * np.log2(np.maximum(f0_v, 1e-6) / max(ref_med, 1e-6)), -3.8, 4.5)
            p_src = np.linspace(0.0, 1.0, len(semi_v))
            p_tgt = np.linspace(0.0, 1.0, max(1, int(np.sum(v_mask))))
            macro = gaussian_filter1d(np.interp(p_tgt, p_src, semi_v), sigma=4.0)

            macro_w = np.full(macro.shape, 0.42, dtype=np.float64)
            if cues_list and t_v.size == macro.size:
                for ac in cues_list:
                    span_w = (t_v >= ac.tail_start_s - 0.02) & (t_v <= ac.span_end_s + 0.03)
                    if not np.any(span_w):
                        continue
                    if "?" in ac.cue.punct:
                        wh_l = ac.wh_start_s if (ac.cue.question_kind == "wh" and ac.wh_start_s is not None) else ac.tail_start_s
                        q_zone = (t_v >= wh_l - 0.02) & (t_v <= ac.span_end_s + 0.03)
                        macro_w[q_zone] = np.minimum(macro_w[q_zone], 0.05)
                    elif ac.cue.punct == "!":
                        macro_w[span_w] = np.minimum(macro_w[span_w], 0.16)
                    elif ac.cue.punct in (",", "\u2014"):
                        pre_w = (t_v >= max(ac.span_start_s, ac.span_end_s - 0.18)) & (t_v <= ac.span_end_s + 0.02)
                        macro_w[pre_w & (macro < -0.5)] = np.minimum(macro_w[pre_w & (macro < -0.5)], 0.14)
                    elif ac.cue.punct in ("\u0964", ".") and arousal < 1.15:
                        macro_w[span_w & (macro > 0.5)] = np.minimum(macro_w[span_w & (macro > 0.5)], 0.18)

            base_semi = np.clip(macro_w * macro + (1.0 - macro_w) * t_semi, -3.8, 4.5)
        elif cues_list and np.sum(v_mask) > 2:
            base_semi = np.clip(t_semi, -3.8, 4.5)
        else:
            base_semi = None

        db_frames = np.zeros(len(t_tts), dtype=np.float32)
        if base_semi is not None and cues_list and np.sum(v_mask) > 2:
            blended_semi, db_frames = _shape_f0_and_effort_for_cues(
                t_tts=t_tts,
                base_semi=base_semi,
                v_mask=v_mask,
                ref_med=ref_med,
                aligned_cues=cues_list,
                arousal=arousal,
            )
        else:
            blended_semi = base_semi

        manip = call(snd_tts, "To Manipulation", 0.01, 65.0, 480.0)
        pt = call("Create PitchTier", "prosody", 0.0, dur_tts)
        hz_floor = max(56.0, ref_med * 0.78)
        hz_ceil = min(465.0, max(240.0, ref_med * 1.55))
        v_idx = 0
        for tv, fo in zip(t_tts, f0_tts):
            if fo > 0:
                semi_pt = float(blended_semi[min(v_idx, len(blended_semi) - 1)]) if blended_semi is not None and len(blended_semi) else 0.0
                hz_pt = _semi_to_hz(semi_pt, ref_med, hz_floor, hz_ceil)
                call(pt, "Add point", float(tv), hz_pt)
                v_idx += 1
        call([manip, pt], "Replace pitch tier")
        resynth = call(manip, "Get resynthesis (overlap-add)")

        tmp_psola = out_wav.with_suffix(".psola_tmp.wav")
        resynth.save(str(tmp_psola), "WAV")

        # Active-speech-only RMS effort envelope transfer + punctuation effort accents
        y_t, sr = sf.read(str(tmp_psola), dtype="float32")
        y_out = _apply_active_effort_envelope(y_t, sr, ref_segment_wav, exponent=0.34, lo=0.78, hi=1.32)
        y_out = _apply_db_curve(y_out, sr, t_tts, db_frames)
        sf.write(str(out_wav), y_out, sr)
        tmp_psola.unlink(missing_ok=True)
        return out_wav
    except Exception:
        if synth_wav != out_wav:
            sf.write(str(out_wav), *sf.read(str(synth_wav), dtype="float32"))
        return out_wav


def _synthesize_openvoice_or_fast_utterance(
    utt: Utterance,
    target_lang: str,
    profile: SpeakerVoiceProfile,
    ref_segment_wav: Path,
    work_dir: Path,
    out_wav: Path,
    use_openvoice: bool = True,
) -> Path:
    lang_cfg = SUPPORTED_TARGET_LANGUAGES[target_lang]
    voice = lang_cfg["edge_female"] if profile.gender == "female" else lang_cfg["edge_male"]
    text = normalize_for_tts(utt.translated_text, target_lang)
    norm_words, cues = _extract_punctuation_cues(utt.translated_text, target_lang, source_text=utt.source_text)

    raw_mp3 = work_dir / f"edge_{utt.index:03d}.mp3"
    raw_wav = work_dir / f"edge_{utt.index:03d}.wav"

    # Pre-estimate spoken rate & vocal register shift toward actor's natural F0
    planned_pauses = sum(c.target_pause_s for c in cues)
    est_dur = max(0.3, len(text) / (13.0 if target_lang == "hi" else 12.2))
    act_target = utt.active_speech_s if getattr(utt, "active_speech_s", None) else utt.duration_s
    speak_budget = max(0.35, min(act_target, utt.duration_s - planned_pauses * 0.85))
    ratio = est_dur / speak_budget
    rate_pct = int(np.clip(round((ratio - 1.0) * 85), -18, 34))
    rate_str = f"{rate_pct:+d}%"

    edge_base_f0 = 205.0 if profile.gender == "female" else 122.0
    pitch_shift_hz = int(np.clip(round((profile.f0_median_hz - edge_base_f0) * 0.55), -26, 24)) if profile.f0_median_hz > 50.0 else 0
    pitch_str = f"{pitch_shift_hz:+d}Hz"

    wb_raw = _run_async(_edgetts_save_with_boundaries(text, voice, rate_str, pitch_str, raw_mp3))
    y_edge, sr_edge = librosa.load(str(raw_mp3), sr=24000, mono=True)
    y_edge_trim, trim_idx = librosa.effects.trim(y_edge, top_db=40)
    trim_shift_s = int(trim_idx[0]) / max(1, sr_edge)
    wb_words = [
        (max(0.0, s - trim_shift_s), max(0.0, e - trim_shift_s), tok)
        for s, e, tok in wb_raw
    ]
    y_edge = np.concatenate([y_edge_trim, np.zeros(int(sr_edge * 0.015), dtype=np.float32)])

    y_edge, wb_words, handled_rels = _normalize_boundary_pauses(y_edge, sr_edge, norm_words, cues, wb_words, utt)
    raw_dur_s = max(0.1, len(y_edge) / sr_edge)
    sf.write(str(raw_wav), y_edge.astype(np.float32), sr_edge)

    converted_wav = work_dir / f"ov_{utt.index:03d}.wav"
    used_neural_ov = False
    if use_openvoice:
        conv = _load_openvoice_converter()
        if conv is not None and profile.reference_wav.exists():
            try:
                src_se = conv.extract_se(str(raw_wav))
                tgt_se = conv.extract_se(str(profile.reference_wav))
                conv.convert(
                    audio_src_path=str(raw_wav),
                    src_se=src_se,
                    tgt_se=tgt_se,
                    output_path=str(converted_wav),
                    tau=0.25,
                )
                used_neural_ov = converted_wav.exists() and converted_wav.stat().st_size > 100
            except Exception as exc:
                print(f"[OpenVoice] Conversion fallback for utt {utt.index}: {exc}")

    src_for_prosody = converted_wav if used_neural_ov else raw_wav
    y_src, sr_src = sf.read(str(src_for_prosody), dtype="float32")
    if y_src.ndim > 1:
        y_src = y_src.mean(axis=1)
    src_dur_s = len(y_src) / max(1, sr_src)
    scale_t = (src_dur_s / raw_dur_s) if (raw_dur_s > 0.1 and src_dur_s > 0.1) else 1.0
    wb_scaled = [(s * scale_t, e * scale_t, tok) for s, e, tok in wb_words] if wb_words else None
    aligned_cues = _align_cues_to_audio(norm_words, cues, y_src, sr_src, wb_words=wb_scaled)

    _apply_segment_prosody_morph(
        synth_wav=src_for_prosody,
        ref_segment_wav=ref_segment_wav,
        out_wav=out_wav,
        apply_formant_shift=(not used_neural_ov),
        prior_f0_hz=profile.f0_median_hz,
        aligned_cues=aligned_cues,
        arousal=float(getattr(utt, "emotion_arousal", 0.65)),
    )
    if out_wav.exists():
        y_m, sr_m = sf.read(str(out_wav), dtype="float32")
        fallback_cues = None if wb_scaled else cues
        y_m = _insert_internal_pauses(y_m, sr_m, utt, skip_near_rels=handled_rels, punct_cues=fallback_cues)
        sf.write(str(out_wav), y_m.astype(np.float32), sr_m)

    for p in (raw_mp3, raw_wav, converted_wav):
        p.unlink(missing_ok=True)
    return out_wav


def _speaker_prefers_openvoice_only(utterances: list[Utterance], target_lang: str) -> dict[str, bool]:
    """
    Keep voice synthesis consistent per speaker: only route an entire speaker to Edge-TTS+OpenVoice
    when they are a single-word/micro-turn montage, preventing jarring mid-actor XTTS<->Edge jumps.
    """
    by_spk: dict[str, list[Utterance]] = {}
    for u in utterances:
        if not getattr(u, "preserve_original", False):
            by_spk.setdefault(u.speaker_id, []).append(u)
    out: dict[str, bool] = {}
    for sid, spk_u in by_spk.items():
        durs = [u.active_speech_s if getattr(u, "active_speech_s", None) else u.duration_s for u in spk_u]
        lens = [len(normalize_for_tts(u.translated_text, target_lang)) for u in spk_u]
        out[sid] = bool(
            (max(durs, default=0.0) < 1.20 and np.median(lens or [0]) < 16)
            or (np.median(durs or [0.0]) <= 1.35 and max(durs, default=0.0) <= 2.35)
        )
    return out


def synthesize_all_utterances(
    utterances: list[Utterance],
    profiles: dict[str, SpeakerVoiceProfile],
    conditioned_vocals_wav: Path,
    target_lang: str,
    voice_mode: str,
    work_dir: Path,
    xtts_candidates: int = 2,
    xtts_temperature: float = 0.65,
) -> list[tuple[Utterance, Path]]:
    """Synthesize every utterance cleanly using its assigned speaker profile."""
    engine = resolve_synthesis_engine(target_lang, voice_mode)
    synth_dir = work_dir / "synth_segments"
    synth_dir.mkdir(parents=True, exist_ok=True)

    y_clean, sr_clean = sf.read(str(conditioned_vocals_wav), dtype="float32")
    if y_clean.ndim > 1:
        y_clean = y_clean.mean(axis=1)

    results: list[tuple[Utterance, Path]] = []
    used_engines: list[str] = []
    xtts_disabled = False
    spk_ov_only = _speaker_prefers_openvoice_only(utterances, target_lang) if engine == "xtts" else {}
    print(f"[VoiceSynthesizer] Synthesizing {len(utterances)} utterances via engine='{engine}' (lang={target_lang})")

    def _write_ref_slice(u_obj: Utterance) -> Path:
        s_i = max(0, int(u_obj.start_s * sr_clean))
        e_i = min(len(y_clean), int(u_obj.end_s * sr_clean))
        seg_slice = y_clean[s_i:e_i] if e_i - s_i >= int(0.3 * sr_clean) else y_clean[: min(len(y_clean), sr_clean * 4)]
        seg_p = synth_dir / f"ref_{u_obj.index:03d}.wav"
        sf.write(str(seg_p), seg_slice.astype(np.float32), sr_clean)
        return seg_p

    for utt in utterances:
        if getattr(utt, "preserve_original", False):
            print(
                f"[VoiceSynthesizer] Utterance {utt.index} ({utt.detected_lang or 'foreign'}) "
                "preserved untouched (no TTS)."
            )
            results.append((utt, Path("")))
            used_engines.append("preserved")
            continue

        profile = profiles.get(utt.speaker_id) or next(iter(profiles.values()))
        out_wav = synth_dir / f"utt_{utt.index:03d}_{utt.speaker_id}.wav"
        seg_ref_wav = _write_ref_slice(utt)

        norm_len = len(normalize_for_tts(utt.translated_text, target_lang))
        slot_budget = utt.active_speech_s if getattr(utt, "active_speech_s", None) else utt.duration_s
        # Keep short clauses (>=0.65s / >=8 chars) on XTTS when the speaker uses XTTS so voice never flips mid-scene
        is_ultra_short = spk_ov_only.get(utt.speaker_id, False) or (slot_budget < 0.65) or (norm_len < 8)
        use_ov_fallback = False

        if engine == "xtts" and not is_ultra_short and not xtts_disabled:
            xtts_err = ""
            try:
                _synthesize_xtts_utterance(
                    utt=utt,
                    target_lang=target_lang,
                    profile=profile,
                    out_wav=out_wav,
                    ref_segment_wav=seg_ref_wav,
                    n_candidates=xtts_candidates,
                    temperature=xtts_temperature,
                )
                y_chk, sr_chk = sf.read(str(out_wav), dtype="float32")
                gen_dur = (len(y_chk) / sr_chk) if sr_chk > 0 else 0.0
                if gen_dur > max(2.40, slot_budget * 1.78):
                    print(
                        f"[XTTS] Sanity guard triggered on utt {utt.index} "
                        f"({gen_dur:.2f}s vs slot {slot_budget:.2f}s); falling back to Edge-TTS+OpenVoice..."
                    )
                    use_ov_fallback = True
            except Exception as exc:
                xtts_err = str(exc)
                use_ov_fallback = True
            if xtts_err:
                if any(k in xtts_err.lower() for k in ("not enough memory", "out of memory", "alloc")):
                    xtts_disabled = True
                    _XTTS_CACHE.clear()
                gc.collect()
                print(f"[XTTS] Utterance {utt.index} failed ({xtts_err}), falling back to OpenVoice/Praat...")
        elif engine == "xtts":
            reason = "insufficient RAM for XTTS" if xtts_disabled else f"{slot_budget:.2f}s, {norm_len} chars"
            print(f"[XTTS->OpenVoice] Short/OOM turn utt {utt.index} ({reason}) routed to Edge-TTS+OpenVoice.")
            use_ov_fallback = True

        if engine != "xtts" or use_ov_fallback:
            _synthesize_openvoice_or_fast_utterance(
                utt=utt,
                target_lang=target_lang,
                profile=profile,
                ref_segment_wav=seg_ref_wav,
                work_dir=synth_dir,
                out_wav=out_wav,
                use_openvoice=(engine in ("xtts", "openvoice")),
            )
            used_engines.append("openvoice" if engine in ("xtts", "openvoice") else "fast")
        else:
            used_engines.append("xtts")

        seg_ref_wav.unlink(missing_ok=True)
        results.append((utt, out_wav))

    # Re-unify speaker timbre whenever XTTS fallbacks split a speaker across two engines
    if engine == "xtts":
        by_spk_idx: dict[str, list[int]] = {}
        for idx_r, (u_r, _) in enumerate(results):
            if used_engines[idx_r] in ("xtts", "openvoice"):
                by_spk_idx.setdefault(u_r.speaker_id, []).append(idx_r)
        for sid, idxs in by_spk_idx.items():
            ov_cnt = sum(1 for i in idxs if used_engines[i] == "openvoice")
            xt_cnt = sum(1 for i in idxs if used_engines[i] == "xtts")
            if ov_cnt > 0 and xt_cnt > 0 and (ov_cnt >= 2 or (ov_cnt / len(idxs)) >= 0.35):
                print(
                    f"[VoiceConsistency] Re-synthesizing {xt_cnt} XTTS turn(s) of {sid} on Edge-TTS+OpenVoice "
                    f"({ov_cnt}/{len(idxs)} already fell back) for uniform timbre."
                )
                profile = profiles.get(sid) or next(iter(profiles.values()))
                for i in idxs:
                    if used_engines[i] != "xtts":
                        continue
                    utt_u, wav_u = results[i]
                    ref_p = _write_ref_slice(utt_u)
                    _synthesize_openvoice_or_fast_utterance(
                        utt=utt_u,
                        target_lang=target_lang,
                        profile=profile,
                        ref_segment_wav=ref_p,
                        work_dir=synth_dir,
                        out_wav=wav_u,
                        use_openvoice=True,
                    )
                    ref_p.unlink(missing_ok=True)

    return results
