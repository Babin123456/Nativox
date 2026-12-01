"""
transcriber_translator.py — Timestamped Faster-Whisper ASR & Cadence-Aware Translation.

Built for 1-5 minute movie scenes:
  1. Extracts word-level & segment-level timestamps via Faster-Whisper + Silero VAD.
  2. Merges micro-pauses (<0.45s) into complete grammatical utterances so translations
     sound fluent, while strictly locking each utterance's [start_s, end_s] window so
     silences, breaths, and off-screen pauses stay synchronized.
  3. Translates utterance-by-utterance to Hindi ('hi') or Bengali ('bn') with zero-API
     multi-provider resilience and redundancy trimming when text exceeds time slots.
"""
from __future__ import annotations

import gc
import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional

import librosa
import numpy as np
import soundfile as sf

# Average comfortable speaking rate in characters/sec per target language
TARGET_CPS: dict[str, float] = {
    "hi": 13.5,
    "bn": 12.8,
    "en": 15.0,
}

_WHISPER_CACHE: dict[tuple[str, str], Any] = {}


def release_whisper_cache() -> None:
    """Free Faster-Whisper weights from CPU/GPU RAM before heavy downstream TTS synthesis."""
    _WHISPER_CACHE.clear()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


@dataclass
class Utterance:
    """Single speakable utterance aligned to the video timeline."""

    index: int
    start_s: float
    end_s: float
    source_text: str
    translated_text: str = ""
    speaker_id: str = "SPEAKER_00"
    target_db: Optional[float] = None
    target_f0_hz: Optional[float] = None
    effort_label: str = "conversational"
    emotion_arousal: float = 0.7
    active_speech_s: Optional[float] = None
    internal_pauses: list[tuple[float, float]] = field(default_factory=list)  # [(rel_pos, pause_dur_s)]
    word_spans: list[tuple[str, float, float]] = field(default_factory=list)  # [(word, start_s, end_s)]
    preserve_original: bool = False
    detected_lang: str = ""

    @property
    def duration_s(self) -> float:
        return max(0.25, self.end_s - self.start_s)


def _get_whisper_model(model_size: str = "small", cpu_threads: Optional[int] = None):
    import os
    import torch
    from faster_whisper import WhisperModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    eff_threads = (cpu_threads or min(4, os.cpu_count() or 4)) if device == "cpu" else 0
    key = (model_size, device, eff_threads)
    if key in _WHISPER_CACHE:
        return _WHISPER_CACHE[key]

    model_kwargs = {"cpu_threads": eff_threads} if device == "cpu" else {}
    try:
        model = WhisperModel(model_size, device=device, compute_type=compute_type, **model_kwargs)
    except Exception:
        model = WhisperModel("base", device=device, compute_type=compute_type, **model_kwargs)
        key = ("base", device, eff_threads)
    _WHISPER_CACHE[key] = model
    return model


def _looks_like_asr_gibberish(raw_segments: list[dict[str, Any]]) -> bool:
    """Detect mixed-script Whisper hallucinations or repeated dummy tokens from bad language auto-detect."""
    text = " ".join(str(s.get("text", "")) for s in raw_segments).strip()
    if not text:
        return False
    # Multiple disjoint non-ASCII scripts appearing together is a classic Whisper auto-detect hallucination
    scripts = set()
    for ch in text:
        cp = ord(ch)
        if 0x0400 <= cp <= 0x04FF:
            scripts.add("cyrillic")
        elif 0x0900 <= cp <= 0x097F:
            scripts.add("devanagari")
        elif 0x0980 <= cp <= 0x09FF:
            scripts.add("bengali")
        elif 0x0C00 <= cp <= 0x0C7F:
            scripts.add("telugu")
        elif 0x0C80 <= cp <= 0x0CFF:
            scripts.add("kannada")
        elif 0x0B80 <= cp <= 0x0BFF:
            scripts.add("tamil")
    if len(scripts) >= 2:
        return True
    if "\ufffd" in text:
        return True
    # Repeated single Indic syllable hallucinations (e.g. "ಈ ಈ ಈ ಈ")
    toks = text.split()
    if len(toks) >= 4 and len(set(toks)) <= max(1, len(toks) // 3):
        return True
    return False


def transcribe_vocals(
    vocals_wav: Path,
    source_lang: str = "en",
    model_size: str = "small",
) -> tuple[list[dict[str, Any]], str, float]:
    """Transcribe separated vocals with VAD filtering, word timestamps, and auto-detect sanity fallback."""
    model = _get_whisper_model(model_size)
    lang_arg = None if not source_lang or source_lang == "auto" else source_lang

    def _extract_segments(mdl, forced_lang: Optional[str], beam_size: int) -> tuple[list[dict[str, Any]], str, float]:
        segments_iter, info = mdl.transcribe(
            str(vocals_wav),
            language=forced_lang,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 220},
            word_timestamps=True,
            beam_size=beam_size,
        )
        segs: list[dict[str, Any]] = []
        for seg in segments_iter:
            txt = (seg.text or "").strip()
            if not txt:
                continue
            words = [
                {"word": w.word, "start": round(float(w.start), 3), "end": round(float(w.end), 3)}
                for w in (seg.words or [])
            ]
            segs.append({
                "start": round(float(seg.start), 3),
                "end": round(float(seg.end), 3),
                "text": txt,
                "words": words,
            })
        det = str(getattr(info, "language", None) or forced_lang or "en")
        c = float(getattr(info, "language_probability", 0.0) or 0.0)
        return segs, det, c

    def _run_asr(forced_lang: Optional[str]) -> tuple[list[dict[str, Any]], str, float]:
        nonlocal model
        try:
            return _extract_segments(model, forced_lang, beam_size=5)
        except RuntimeError as exc:
            msg = str(exc).lower()
            if "mkl_malloc" not in msg and "alloc" not in msg and "memory" not in msg:
                raise
            print(f"[ASR] Low-memory RuntimeError ({exc}); retrying with compact base model (cpu_threads=2)...")
            release_whisper_cache()
            model = _get_whisper_model("base", cpu_threads=2)
            return _extract_segments(model, forced_lang, beam_size=3)

    raw_segments, detected, conf = _run_asr(lang_arg)
    if lang_arg is None and detected != "en" and (conf < 0.88 or _looks_like_asr_gibberish(raw_segments)):
        print(
            f"[ASR] Auto-detect '{detected}' (conf={conf:.2f}) unreliable/hallucinated; "
            "falling back to English ('en')..."
        )
        raw_segments, detected, conf = _run_asr("en")

    print(f"[ASR] Transcribed {len(raw_segments)} raw segments (lang={detected}, conf={conf:.2f})")
    return raw_segments, detected, conf


def _expand_segments_at_sentences(raw_segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Split multi-sentence Whisper segments into sentence-aligned atomic chunks using word
    timestamps whenever available so adjacent incomplete clauses can merge across segment
    boundaries without dragging a trailing unrelated sentence into the same group.
    """
    abbr_re = re.compile(r"^(?:Mr|Mrs|Ms|Dr|Prof|Capt|Lt|Gen|Col|Sgt|St|Jr|Sr|U\.S)\.$", re.I)
    expanded: list[dict[str, Any]] = []
    for seg in raw_segments:
        words = seg.get("words") or []
        txt = str(seg.get("text") or "").strip()
        if not txt:
            continue
        if not words:
            # Fallback if word timestamps absent: keep single chunk unless clearly multiple sentences
            parts = [p.strip() for p in re.split(r"(?<=[.!?।])\s+(?=[A-Z\u0900-\u09ff])", txt) if p.strip()]
            if len(parts) <= 1:
                expanded.append({"start": float(seg["start"]), "end": float(seg["end"]), "text": txt})
            else:
                s0, e0 = float(seg["start"]), float(seg["end"])
                span = max(0.35, e0 - s0)
                total_ch = max(1, sum(len(p) for p in parts))
                cur = s0
                for p in parts:
                    dur = span * (len(p) / total_ch)
                    expanded.append({"start": round(cur, 3), "end": round(cur + dur, 3), "text": p})
                    cur += dur
            continue

        cur_words: list[str] = []
        cur_wspans: list[tuple[str, float, float]] = []
        cur_start: Optional[float] = None
        cur_end = float(seg["start"])
        def _emit_cur() -> None:
            nonlocal cur_words, cur_wspans, cur_start
            if cur_words and cur_start is not None:
                txt_piece = re.sub(r"\s+-", "-", re.sub(r"\s+", " ", " ".join(cur_words)).strip())
                expanded.append({
                    "start": round(cur_start, 3),
                    "end": round(max(cur_start + 0.15, cur_end), 3),
                    "text": txt_piece,
                    "words": [{"word": xw, "start": xs, "end": xe} for xw, xs, xe in cur_wspans],
                })
            cur_words = []
            cur_wspans = []
            cur_start = None

        for w in words:
            wt = str(w.get("word") or "").strip()
            if not wt:
                continue
            ws = float(w.get("start", cur_end))
            we = float(w.get("end", ws + 0.12))
            # Split cleanly before words that jump >=0.72s or absorb >=1.5s silent/SFX cutaways
            is_cutaway_word = bool(cur_words) and (((ws - cur_end) >= 0.72) or ((we - ws) >= 1.50 and len(wt) <= 12))
            if is_cutaway_word:
                if (we - ws) >= 1.50:
                    ws = max(ws, we - 0.35)
                _emit_cur()
            if cur_start is None:
                cur_start = ws
            cur_words.append(wt)
            cur_wspans.append((wt, round(ws, 3), round(we, 3)))
            cur_end = max(cur_end, we)
            if re.search(r"[.!?।]$", wt) and not abbr_re.match(wt):
                _emit_cur()
        _emit_cur()
    return expanded


def group_utterances(
    raw_segments: list[dict[str, Any]],
    max_pause_gap_s: float = 0.45,
    max_group_dur_s: float = 16.5,
    max_group_chars: int = 280,
) -> list[Utterance]:
    """
    Merge consecutive atomic segments into grammatically complete sentences/clauses while
    splitting cleanly across longer dramatic pauses and sentence-terminal punctuation.
    """
    atomic = _expand_segments_at_sentences(raw_segments)
    if not atomic:
        return []

    utterances: list[Utterance] = []
    buf_start = float(atomic[0]["start"])
    buf_end = float(atomic[0]["end"])
    buf_texts = [str(atomic[0]["text"]).strip()]
    buf_words: list[tuple[str, float, float]] = [
        (str(w.get("word") or "").strip(), round(float(w.get("start", buf_start)), 3), round(float(w.get("end", buf_end)), 3))
        for w in (atomic[0].get("words") or [])
        if str(w.get("word") or "").strip()
    ]

    def _flush() -> None:
        nonlocal buf_texts, buf_words
        joined = re.sub(r"\s+", " ", " ".join(buf_texts)).strip()
        if joined:
            utterances.append(
                Utterance(
                    index=len(utterances),
                    start_s=round(buf_start, 3),
                    end_s=round(max(buf_start + 0.35, buf_end), 3),
                    source_text=joined,
                    word_spans=list(buf_words),
                )
            )
        buf_texts = []
        buf_words = []

    for seg in atomic[1:]:
        s = float(seg["start"])
        e = float(seg["end"])
        txt = str(seg["text"]).strip()
        if not txt:
            continue
        seg_words = [
            (str(w.get("word") or "").strip(), round(float(w.get("start", s)), 3), round(float(w.get("end", e)), 3))
            for w in (seg.get("words") or [])
            if str(w.get("word") or "").strip()
        ]

        prev_text = buf_texts[-1] if buf_texts else ""
        gap = s - buf_end
        projected_dur = e - buf_start
        projected_len = sum(len(t) for t in buf_texts) + len(txt) + len(buf_texts)
        ended_sentence = bool(re.search(r"[.!?।]$", prev_text))
        ended_clause = bool(re.search(r"[,;:]$", prev_text))

        # Allow mid-sentence clauses across brief breaths (<0.70s) to finish their grammatical sentence,
        # only forcing an unpunctuated break at soft limits when a clause boundary or extreme length hits.
        soft_break = (
            (ended_sentence or ended_clause or gap > 0.25)
            and (projected_dur > max_group_dur_s or projected_len > max_group_chars)
        ) or projected_dur > 21.0 or projected_len > 340

        if (
            (ended_sentence and gap > 0.12)
            or (ended_sentence and (e - buf_start) > 4.0)
            or (gap > (0.72 if not ended_sentence else max_pause_gap_s))
            or soft_break
        ):
            _flush()
            buf_start = s
            buf_end = e
            buf_texts = [txt]
            buf_words = seg_words
        else:
            buf_end = max(buf_end, e)
            buf_texts.append(txt)
            buf_words.extend(seg_words)

    _flush()
    return _rebalance_dangling_utterance_boundaries(utterances)


_STRETCHED_HEADS = frozenset({
    "the", "a", "an", "my", "your", "our", "his", "her", "their", "its",
    "that's", "it's", "this's", "there's", "here's", "what's", "who's",
    "he's", "she's", "you're", "we're", "they're", "i'm",
})
_DANGLING_BOUNDARY_WORDS = _STRETCHED_HEADS | frozenset({
    "this", "that", "these", "those", "to", "of", "in", "on", "at", "by",
    "for", "with", "from", "and", "but", "or", "is", "are", "was", "were",
})


def _rebalance_dangling_utterance_boundaries(utterances: list[Utterance]) -> list[Utterance]:
    """Repair Whisper splits that strand a determiner/preposition/head at the end of a paused clause."""
    if len(utterances) < 2:
        return utterances

    i = 0
    out: list[Utterance] = list(utterances)
    while i < len(out) - 1:
        ua = out[i]
        ub = out[i + 1]
        wa = ua.word_spans
        wb = ub.word_spans
        last_tok = ua.source_text.rstrip().rsplit(None, 1)[-1] if ua.source_text.strip() else ""
        last_low = last_tok.lower().strip(".,!?;:\"'")
        if (
            not re.search(r"[.!?।,;:]$", ua.source_text.strip())
            and last_low in _DANGLING_BOUNDARY_WORDS
            and len(wa) >= 2
            and len(wb) >= 1
            and (ub.start_s - float(wa[-2][2])) <= 2.4
        ):
            gap_in_a = float(wa[-1][1]) - float(wa[-2][2])
            gap_a_to_b = float(wb[0][1]) - float(wa[-1][2])
            last_dur = float(wa[-1][2]) - float(wa[-1][1])
            stretched_head = (last_low in _STRETCHED_HEADS) and last_dur >= 0.55 and gap_a_to_b <= 1.25
            if (gap_in_a >= 0.32 and gap_a_to_b <= 0.45) or stretched_head:
                moved = wa.pop()
                if stretched_head:
                    new_ws = round(max(float(wa[-1][2]) + 0.15, float(wb[0][1]) - 0.65), 3)
                    moved = (moved[0], new_ws, round(min(float(wb[0][1]), new_ws + 0.35), 3))
                wb.insert(0, moved)
                ua.source_text = re.sub(r"\s+-", "-", " ".join(w[0] for w in wa)).strip()
                ub.source_text = re.sub(r"\s+-", "-", " ".join(w[0] for w in wb)).strip()
                ua.end_s = round(max(ua.start_s + 0.25, float(wa[-1][2])), 3)
                ub.start_s = round(min(ub.end_s - 0.25, float(wb[0][1])), 3)
            elif (ub.start_s - ua.end_s) <= 0.45:
                ua.source_text = re.sub(r"\s+", " ", f"{ua.source_text} {ub.source_text}").strip()
                ua.end_s = max(ua.end_s, ub.end_s)
                ua.word_spans = wa + wb
                out.pop(i + 1)
                continue
        i += 1

    for idx_u, u in enumerate(out):
        u.index = idx_u
    return out


def _split_long_utterances_at_pauses(
    utterances: list[Utterance],
    db: np.ndarray,
    sr: int,
    hop: int,
    split_pause_s: float = 0.50,
) -> list[Utterance]:
    """
    Split multi-clause utterances at genuine internal acoustic breath valleys (>= 0.50s)
    before translation/TTS while refusing to chop mid-clause after hanging copulas,
    relativizers, or auxiliaries (e.g., '...is | trying...', '...that | everybody...').
    """
    _PREP_OR_CONJ = {"from", "to", "in", "at", "on", "of", "for", "with", "then", "and", "but", "or", "so", "because", "while", "when"}
    _DANGLING_TAILS = _PREP_OR_CONJ | {
        "is", "am", "are", "was", "were", "be", "been", "being",
        "has", "have", "had", "do", "does", "did",
        "can", "could", "will", "would", "shall", "should", "may", "might", "must",
        "that", "which", "who", "whom", "whose", "where", "why", "how", "if",
        "although", "though", "since", "unless", "until",
        "the", "a", "an", "my", "your", "our", "his", "her", "their", "its",
        "this", "these", "those", "some", "any", "as", "into", "about", "like",
        "nor", "yet", "says", "said", "trying",
    }
    _CLAUSE_OPENERS = _PREP_OR_CONJ | {"after", "before", "now", "well", "also", "then"}
    out: list[Utterance] = []
    gap_close = 14

    for utt in utterances:
        wspans = getattr(utt, "word_spans", None) or []
        if utt.duration_s < 2.7 or len(wspans) < 4:
            out.append(utt)
            continue

        f0 = max(0, int(round(utt.start_s * sr / hop)))
        f1 = min(len(db), int(round(utt.end_s * sr / hop)))
        if f1 - f0 < int(2.6 * sr / hop):
            out.append(utt)
            continue

        seg_db = db[f0:f1]
        thresh = max(float(np.percentile(seg_db, 95)) - 22.0, -45.0)
        sm = (seg_db > thresh).copy()
        idx, nf = 0, len(sm)
        while idx < nf:
            if not sm[idx]:
                j = idx
                while j < nf and not sm[j]:
                    j += 1
                if idx > 0 and j < nf and (j - idx) < gap_close:
                    sm[idx:j] = True
                idx = j
            else:
                idx += 1

        split_points: list[int] = []
        last_wi = 0
        idx = 0
        is_medium_single = (utt.duration_s < 9.0) and (len(wspans) < 24)
        eff_min_pause = 0.68 if utt.duration_s < 4.2 else split_pause_s
        min_edge_s = 0.72 if utt.duration_s < 4.2 else 1.1
        min_word_span = 0.75 if utt.duration_s < 4.2 else 1.2
        while idx < nf:
            if not sm[idx]:
                j = idx
                while j < nf and not sm[j]:
                    j += 1
                dur_g = (j - idx) * hop / sr
                gs = utt.start_s + idx * hop / sr
                ge = utt.start_s + j * hop / sr
                gm = 0.5 * (gs + ge)
                if dur_g >= eff_min_pause and (gs - utt.start_s) >= min_edge_s and (utt.end_s - ge) >= min_edge_s:
                    best_wi = None
                    best_dist = 1e9
                    for wi in range(max(last_wi + 2, 2), len(wspans) - 1):
                        ws, we = float(wspans[wi][1]), float(wspans[wi][2])
                        d = min(abs(ws - ge), abs(0.5 * (ws + we) - gm))
                        if d < best_dist:
                            best_dist = d
                            best_wi = wi
                    if best_wi is not None:
                        prev_w = wspans[best_wi - 1][0].lower().strip(".,!?;:\"'")
                        if prev_w in (_PREP_OR_CONJ | {"the", "a", "an"}) and best_wi - 1 >= last_wi + 2:
                            best_wi -= 1
                        new_prev_raw = wspans[best_wi - 1][0].strip()
                        new_prev = new_prev_raw.lower().strip(".,!?;:\"'")
                        new_next = wspans[best_wi][0].lower().strip(".,!?;:\"'")
                        grammatical_ok = True
                        if is_medium_single:
                            if new_prev in _DANGLING_TAILS:
                                grammatical_ok = False
                            elif not (
                                new_next in _CLAUSE_OPENERS
                                or new_prev_raw.endswith((",", ";", ":", ".", "!", "?"))
                                or dur_g >= 0.85
                            ):
                                grammatical_ok = False
                        if grammatical_ok and float(wspans[best_wi][1]) - float(wspans[last_wi][1]) >= min_word_span and float(wspans[-1][2]) - float(wspans[best_wi][1]) >= min_word_span:
                            split_points.append(best_wi)
                            last_wi = best_wi
                idx = j
            else:
                idx += 1

        if not split_points:
            out.append(utt)
            continue

        bounds = [0] + split_points + [len(wspans)]
        for a, b in zip(bounds, bounds[1:]):
            chunk_w = wspans[a:b]
            if not chunk_w:
                continue
            txt = re.sub(r"\s+-", "-", " ".join(w[0] for w in chunk_w)).strip()
            cs = max(utt.start_s, float(chunk_w[0][1]))
            ce = min(utt.end_s, max(cs + 0.35, float(chunk_w[-1][2])))
            out.append(
                Utterance(
                    index=len(out),
                    start_s=round(cs, 3),
                    end_s=round(ce, 3),
                    source_text=txt,
                    word_spans=list(chunk_w),
                    speaker_id=utt.speaker_id,
                    preserve_original=utt.preserve_original,
                    detected_lang=utt.detected_lang,
                )
            )

    for idx_u, u in enumerate(out):
        u.index = idx_u
    return out


def refine_utterance_acoustics(
    utterances: list[Utterance],
    vocals_wav: Path,
    min_pause_s: float = 0.34,
) -> list[Utterance]:
    """
    Snap each utterance's start_s/end_s to the true acoustic vocal onset & offset inside
    vocals_wav (splitting long unpunctuated monologues at real >=0.50s breath valleys) and
    record remaining internal pauses [(rel_active_pos, pause_dur_s)] cleanly.
    """
    if not utterances or not vocals_wav.exists():
        return utterances

    try:
        y, sr = sf.read(str(vocals_wav), dtype="float32", always_2d=True)
        y_mono = y.mean(axis=1)
        if sr != 16000:
            y_mono = librosa.resample(y_mono, orig_sr=sr, target_sr=16000)
            sr = 16000
    except Exception:
        return utterances

    hop = 160       # 10 ms frames
    win = 400       # 25 ms window
    rms = librosa.feature.rms(y=y_mono, frame_length=win, hop_length=hop, center=True)[0]
    db = librosa.amplitude_to_db(rms + 1e-9, ref=1.0)
    total_dur = len(y_mono) / sr

    utterances = _split_long_utterances_at_pauses(utterances, db, sr, hop, split_pause_s=0.50)

    for utt in utterances:
        f_start = max(0, int(round(utt.start_s * sr / hop)))
        f_end = min(len(db), int(round(utt.end_s * sr / hop)))
        if f_end - f_start < 12:
            utt.active_speech_s = utt.duration_s
            continue

        seg_db = db[f_start:f_end]
        peak_db = float(np.percentile(seg_db, 95))
        thresh = max(peak_db - 22.0, -45.0)
        active = seg_db > thresh
        if not np.any(active):
            utt.active_speech_s = utt.duration_s
            continue

        # Smooth very brief (<140 ms) stop-consonant closures so they don't look like breaths
        gap_close = 14
        smoothed = active.copy()
        idx = 0
        n_f = len(smoothed)
        while idx < n_f:
            if not smoothed[idx]:
                j = idx
                while j < n_f and not smoothed[j]:
                    j += 1
                if idx > 0 and j < n_f and (j - idx) < gap_close:
                    smoothed[idx:j] = True
                idx = j
            else:
                idx += 1

        # Require >= 30ms active frames to anchor real speech onset/offset
        act_indices = np.where(smoothed)[0]
        first_f = int(act_indices[0])
        last_f = int(act_indices[-1])

        # Trim tiny boundary consonant/breath bleed separated from the main utterance by >= 0.28s silence
        while True:
            sub = smoothed[first_f : last_f + 1]
            sil_rel = np.where(~sub)[0]
            if len(sil_rel) == 0:
                break
            g0 = int(sil_rel[0])
            if g0 > 22:
                break
            after_sil = np.where(sub[g0:])[0]
            if len(after_sil) < 25:
                break
            gap_len = int(after_sil[0])
            if gap_len < 28:
                break
            first_f += g0 + gap_len

        while True:
            sub = smoothed[first_f : last_f + 1]
            sil_rel = np.where(~sub)[0]
            if len(sil_rel) == 0:
                break
            g1 = int(sil_rel[-1])
            if (len(sub) - 1 - g1) > 16:
                break
            before_sil = np.where(sub[:g1])[0]
            if len(before_sil) < 25:
                break
            gap_start = int(before_sil[-1]) + 1
            if (g1 - gap_start + 1) < 28:
                break
            last_f = first_f + gap_start - 1

        new_start = max(0.0, utt.start_s + (first_f * hop / sr) - 0.015)
        new_end = min(total_dur, utt.start_s + (last_f * hop / sr) + 0.06)
        if new_end - new_start >= 0.30:
            utt.start_s = round(new_start, 3)
            utt.end_s = round(new_end, 3)

        # Measure internal silent breath pauses inside [first_f, last_f]
        sub_mask = smoothed[first_f : last_f + 1]
        pause_spans: list[tuple[int, int]] = []
        k = 0
        m_n = len(sub_mask)
        while k < m_n:
            if not sub_mask[k]:
                j = k
                while j < m_n and not sub_mask[j]:
                    j += 1
                dur_gap = (j - k) * hop / sr
                if dur_gap >= min_pause_s and k > 5 and j < m_n - 5:
                    pause_spans.append((k, j))
                k = j
            else:
                k += 1

        total_span = m_n * hop / sr
        sum_gaps = sum((j - k) * hop / sr for k, j in pause_spans)
        active_s = max(0.35, total_span - sum_gaps)
        utt.active_speech_s = round(active_s, 3)

        pauses_rel: list[tuple[float, float]] = []
        elapsed_gaps = 0.0
        for gk, gj in pause_spans:
            act_before = (gk * hop / sr) - elapsed_gaps
            gap_dur = (gj - gk) * hop / sr
            rel = act_before / active_s
            elapsed_gaps += gap_dur
            if 0.08 <= rel <= 0.92:
                pauses_rel.append((round(float(rel), 3), round(float(min(gap_dur, 1.4)), 3)))
        # Sort pauses chronologically and keep at most top 2 major phrase pauses >= 0.40s
        major = sorted(pauses_rel, key=lambda x: x[1], reverse=True)[:2]
        utt.internal_pauses = sorted(major, key=lambda x: x[0])

    # Enforce strict monotonic non-overlapping boundaries between consecutive utterances
    for i in range(1, len(utterances)):
        min_start = round(utterances[i - 1].end_s + 0.04, 3)
        if utterances[i].start_s < min_start:
            mid = round((utterances[i - 1].end_s + utterances[i].start_s) * 0.5, 3)
            if mid - utterances[i - 1].start_s >= 0.35 and utterances[i].end_s - mid >= 0.35:
                utterances[i - 1].end_s = round(mid - 0.02, 3)
                utterances[i].start_s = round(mid + 0.02, 3)
            else:
                utterances[i].start_s = min_start
                if utterances[i].end_s < utterances[i].start_s + 0.35:
                    utterances[i].end_s = round(utterances[i].start_s + 0.35, 3)

    return utterances


def _gtx_translate(text: str, source_lang: str, target_lang: str) -> str:
    src = "auto" if source_lang == "auto" else source_lang
    for client in ("gtx", "dict-chrome-ex", "webapp"):
        try:
            url = (
                f"https://translate.googleapis.com/translate_a/single"
                f"?client={client}&sl={urllib.parse.quote(src)}&tl={urllib.parse.quote(target_lang)}"
                f"&dt=t&q={urllib.parse.quote(text)}"
            )
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"},
            )
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                out = "".join(part[0] for part in (data[0] or []) if part and part[0])
                if out.strip():
                    return out.strip()
        except Exception:
            continue
    return ""


def _deep_translate(text: str, source_lang: str, target_lang: str) -> str:
    try:
        from deep_translator import GoogleTranslator

        src = "auto" if source_lang == "auto" else source_lang
        res = GoogleTranslator(source=src, target=target_lang).translate(text)
        if res and res.strip():
            return res.strip()
    except Exception:
        pass

    try:
        from deep_translator import MyMemoryTranslator

        src_mm = "en-US" if source_lang in ("auto", "en") else source_lang
        tgt_mm = "hi-IN" if target_lang == "hi" else ("bn-IN" if target_lang == "bn" else target_lang)
        res = MyMemoryTranslator(source=src_mm, target=tgt_mm).translate(text[:480])
        if res and res.strip() and "MYMEMORY WARNING" not in res.upper():
            return res.strip()
    except Exception:
        pass

    return ""


_TRANSLIT_CACHE: dict[tuple[str, str], str] = {}

_PHONETIC_OVERRIDES: dict[str, dict[str, str]] = {
    "hi": {
        "ai": "एआई",
        "hello": "हेलो",
        "hi": "हाय",
        "hey": "हे",
        "guys": "गाइज़",
        "everyone": "एवरीवन",
        "friends": "फ्रेंड्स",
        "project": "प्रोजेक्ट",
        "dubbing": "डबिंग",
        "dabbing": "डबिंग",
        "system": "सिस्टम",
        "multilingual": "मल्टीलिंगुअल",
        "multi-lingual": "मल्टीलिंगुअल",
        "ok": "ओके",
        "okay": "ओके",
        "sorry": "सॉरी",
        "thanks": "थैंक्स",
        "please": "प्लीज़",
        "welcome": "वेलकम",
        "mission": "मिशन",
        "pilot": "पायलट",
        "captain": "कैप्टन",
        "program": "प्रोग्राम",
        "instructor": "इंस्ट्रक्टर",
        "graduate": "ग्रेजुएट",
        "experience": "एक्सपीरियंस",
        "video": "वीडियो",
        "audio": "ऑडियो",
        "team": "टीम",
    },
    "bn": {
        "ai": "এআই",
        "hello": "হ্যালো",
        "hi": "হাই",
        "hey": "হে",
        "guys": "গাইজ",
        "everyone": "এভরিওয়ান",
        "friends": "ফ্রেন্ডস",
        "project": "প্রজেক্ট",
        "dubbing": "ডাবিং",
        "dabbing": "ডাবিং",
        "system": "সিস্টেম",
        "multilingual": "মাল্টিলিঙ্গুয়াল",
        "multi-lingual": "মাল্টিলিঙ্গুয়াল",
        "ok": "ওকে",
        "okay": "ওকে",
        "sorry": "সরি",
        "thanks": "থ্যাঙ্কস",
        "please": "প্লিজ",
        "welcome": "ওয়েলকাম",
        "mission": "মিশন",
        "pilot": "পাইলট",
        "captain": "ক্যাপ্টেন",
        "program": "প্রোগ্রাম",
        "instructor": "ইন্সট্রাক্টর",
        "graduate": "গ্র্যাজুয়েট",
        "experience": "এক্সপেরিয়েন্স",
        "video": "ভিডিও",
        "audio": "অডিও",
        "team": "টিম",
    },
}

_OPENING_GREETINGS: list[tuple[str, dict[str, str]]] = [
    (r"hello\s+(?:guys|everyone|everybody|friends|folks|all)", {"hi": "हेलो गाइज़", "bn": "হ্যালো গাইজ"}),
    (r"(?:hi|hey)\s+(?:guys|everyone|everybody|friends|folks|all)", {"hi": "हे गाइज़", "bn": "হে গাইজ"}),
    (r"what(?:'s| is)\s+up\s+(?:guys|everyone|everybody)", {"hi": "वॉट्स अप गाइज़", "bn": "হোয়াটস আপ গাইজ"}),
    (r"welcome\s+back(?:\s+guys|\s+everyone)?", {"hi": "वेलकम बैक गाइज़", "bn": "ওয়েলকাম ব্যাক"}),
    (r"thank\s+you\s+so\s+much", {"hi": "थैंक यू सो मच", "bn": "থ্যাঙ্ক ইউ সো মাচ"}),
]


def _phonetic_transliterate_word(word: str, target_lang: str) -> str:
    """Convert an arbitrary kept English word into smooth target-script phonetics for XTTS/Edge-TTS."""
    if target_lang not in ("hi", "bn") or not word:
        return word
    low = word.lower()
    table = _PHONETIC_OVERRIDES.get(target_lang, {})
    if low in table:
        return table[low]
    if (low, target_lang) in _TRANSLIT_CACHE:
        return _TRANSLIT_CACHE[(low, target_lang)]

    itc = "hi-t-i0-und" if target_lang == "hi" else "bn-t-i0-und"
    # Spell short all-caps acronyms (<=4 chars) cleanly (e.g. AI -> A I, UI -> U I)
    query_txt = " ".join(list(low)) if (word.isupper() and 2 <= len(word) <= 4) else low
    try:
        url = f"https://inputtools.google.com/request?text={urllib.parse.quote(query_txt)}&itc={itc}&num=1"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=4) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if isinstance(data, list) and len(data) > 1 and data[0] == "SUCCESS":
            pieces = [item[1][0] for item in data[1] if item and len(item) > 1 and item[1]]
            out = " ".join(pieces).strip()
            if out and not re.search(r"[A-Za-z]", out):
                _TRANSLIT_CACHE[(low, target_lang)] = out
                return out
    except Exception:
        pass
    return word


def _transliterate_ascii_for_speech(text: str, target_lang: str) -> str:
    """Ensure any residual Latin tokens inside Hindi/Bengali scripts read smoothly without accent breaks."""
    if target_lang not in ("hi", "bn") or not re.search(r"[A-Za-z]{2,}", text):
        return text
    return re.sub(r"\b[A-Za-z][A-Za-z0-9'-]*\b", lambda m: _phonetic_transliterate_word(m.group(0), target_lang), text)


_PHRASAL_LOOK_MAP = {
    "look": "search",
    "looks": "searches",
    "looked": "searched",
    "looking": "searching",
}

_LOOK_TARGET_RE = re.compile(
    r"\b(?<!out\s)(look|looks|looked|looking)\s+for\s+"
    r"(?=(?:a|an|the|my|your|his|her|their|our|some|someone|somebody|anyone|anybody|something|him|her|them|it|me|us|this|that|you)\b)"
    r"(?!yourself\b|yourselves\b|free\b)",
    flags=re.I,
)


def _match_case(repl: str, sample: str) -> str:
    if sample.isupper():
        return repl.upper()
    if sample[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def _prepare_dubbing_source(text: str, source_lang: str, style: str = "natural") -> tuple[str, str]:
    """
    Clean English ASR homophones, disambiguate literal-trap phrasal verbs, and optionally peel off
    conversational openers so greetings sound like real code-mixed speech instead of formal textbook phrases.
    """
    prefix_local = ""
    if source_lang in ("en", "auto"):
        text = re.sub(r"\btop\s*[- ]\s*gun\b", "Top Gun", text, flags=re.I)
        text = re.sub(r"\b(?:AI|A\.I\.)\s+[Dd]abbing\b", "AI dubbing", text)
        text = re.sub(r"\bmulti[- ]?lingual\b", "multilingual", text, flags=re.I)
        text = re.sub(
            r"\bYou\s+((?:friendly\s+neighborhood|humble|loyal|personal|trusted)\s+[A-Za-z][A-Za-z0-9'-]*(?:\s+[A-Za-z][A-Za-z0-9'-]*)*)",
            r"Your \1",
            text,
            flags=re.I,
        )
        # Disambiguate phrasal verbs that MT otherwise translates word-for-word ('look for' -> 'के लिए देख')
        text = _LOOK_TARGET_RE.sub(
            lambda m: f"{_match_case(_PHRASAL_LOOK_MAP[m.group(1).lower()], m.group(1))} for ",
            text,
        )
        text = re.sub(
            r"\b(look|looks|looked|looking)\s+after\b",
            lambda m: _match_case(
                {"look": "take care of", "looks": "takes care of", "looked": "took care of", "looking": "taking care of"}[m.group(1).lower()],
                m.group(1),
            ),
            text,
            flags=re.I,
        )
        text = re.sub(r"^\s*(?:watch|look)\s+out([!.,?]*)\s*$", r"Be careful\1", text, flags=re.I)
        if style == "natural":
            for pat, repl_map in _OPENING_GREETINGS:
                m = re.match(rf"^\s*({pat})(?:\s*[,!.;:]+\s*|\s+and\s+|\s+)(.+)$", text, flags=re.I)
                if m:
                    prefix_local = pat
                    text = m.group(2).strip()
                    break
    return prefix_local, text


def _indic_word_pat(word_pat: str, script: str = "hi") -> str:
    """Wrap an Indic-script token pattern with Unicode combining-mark-safe word boundaries (never `\\b`)."""
    if script == "bn":
        return rf"(?<![\u0980-\u09FFA-Za-z0-9_])(?:{word_pat})(?=$|[\s.,!?।;:\"\'\)\]])"
    return rf"(?<![\u0900-\u097FA-Za-z0-9_])(?:{word_pat})(?=$|[\s.,!?।;:\"\'\)\]])"


def _polish_dubbing_translation(
    text: str,
    target_lang: str,
    source_text: str = "",
    style: str = "natural",
    opening_pat: str = "",
) -> str:
    if not text:
        return text

    src_low = source_text.lower()
    if target_lang == "hi":
        text = re.sub(r"(?:शीर्ष[\s-]*बंदूकधारी|शीर्ष[\s-]*बंदूक|टॉप[\s-]*बंदूक)", "टॉप गन", text)
        text = re.sub(r"कॉल\s+(?:चिह्न|चिन्ह|निशान)", "कॉल साइन", text)
        text = re.sub(r"मैं\s+(?:आपको|तुम्हें)\s+(.+?)\s+देता\s+(?:हूँ|हूं)", r"मिलिए \1 से", text)
        if re.search(r"\blook(?:ing|ed)?\s+for\b", src_low):
            text = re.sub(r"तुम्हें\s+ढूंढ(?:ूँ|ूं|ू)गा", "तुम्हारी तलाश करूँगा", text)
            text = re.sub(r"तुम्हे\s+ढूंढ(?:ूँ|ूं|ू)गा", "तुम्हारी तलाश करूँगा", text)
            text = re.sub(r"आपको\s+ढूंढ(?:ूँ|ूं|ू)गा", "आपकी तलाश करूँगा", text)
        if style == "natural":
            has_plural_addr = bool(_PLURAL_ADDR_RE.search(src_low))
            hi_hello = (
                "हेलो गाइज़"
                if "guys" in src_low
                else ("हेलो दोस्तों" if has_plural_addr else ("हाय" if re.search(r"\bhi\b", src_low) else ("हे" if re.search(r"\bhey\b", src_low) else "हेलो")))
            )
            # Replace stiff textbook words with natural spoken Hinglish/Hindustani using safe Indic boundaries
            natural_hi: list[tuple[str, str]] = [
                (_indic_word_pat(r"(?:नमस्कार|नमस्ते)\s+(?:दोस्तों|साथियों)"), "हेलो गाइज़" if "guys" in src_low else "हेलो दोस्तों"),
                (_indic_word_pat(r"नमस्कार"), hi_hello),
                (_indic_word_pat(r"नमस्ते"), hi_hello),
                (r"प्रोजेक्ट\s+बहुभाषी", "प्रोजेक्ट, मल्टीलिंगुअल"),
                (r"बहुभाषी", "मल्टीलिंगुअल"),
                (r"प्रशिक्षक", "इंस्ट्रक्टर"),
                (r"वास्तविक\s+दुनिया\s+का\s+अनुभव", "रियल-वर्ल्ड एक्सपीरियंस"),
                (r"महारत\s+हासिल\s+करने", "मास्टर करने"),
                (r"प्रयास\s+करना", "कोशिश करना"),
                (_indic_word_pat(r"प्रयास"), "कोशिश"),
                (_indic_word_pat(r"आवश्यकता"), "ज़रूरत"),
                (_indic_word_pat(r"का\s+कोशिश"), "की कोशिश"),
                (_indic_word_pat(r"यह"), "ये"),
                (_indic_word_pat(r"वह"), "वो"),
                (_indic_word_pat(r"अत्यंत"), "बहुत"),
                (_indic_word_pat(r"कठिन"), "मुश्किल"),
                (_indic_word_pat(r"परियोजना"), "प्रोजेक्ट"),
                (_indic_word_pat(r"प्रणाली"), "सिस्टम"),
                (r"कृत्रिम\s+बुद्धिमत्ता", "एआई"),
            ]
            if "program" in src_low:
                natural_hi.append((_indic_word_pat(r"कार्यक्रम"), "प्रोग्राम"))
            if "aspect" in src_low or "part" in src_low:
                natural_hi.append((_indic_word_pat(r"पहलू"), "हिस्से"))
            if "mission" in src_low:
                natural_hi.append((_indic_word_pat(r"अभियान"), "मिशन"))
            if "team" in src_low:
                natural_hi.append((_indic_word_pat(r"दल"), "टीम"))
            if "thank" in src_low:
                natural_hi.append((_indic_word_pat(r"धन्यवाद"), "थैंक यू"))
            if "please" in src_low:
                natural_hi.append((_indic_word_pat(r"कृपया"), "प्लीज़"))
            if "sorry" in src_low:
                natural_hi.append((_indic_word_pat(r"क्षमा\s+(?:करें|करना)"), "सॉरी"))
            if "friendly neighborhood" in src_low:
                natural_hi.append((r"मिलनसार\s+पड़ोस[ी]?", "फ़्रेंडली नेबरहुड"))
            for pat, rep in natural_hi:
                text = re.sub(pat, rep, text)
    elif target_lang == "bn":
        text = re.sub(r"(?:শীর্ষ[\s-]*বন্দুকধারী|শীর্ষ[\s-]*বন্দুক|টপ[\s-]*বন্দুক)", "টপ গান", text)
        text = re.sub(r"কল\s+(?:চিহ্ন|সংকেত)", "কল সাইন", text)
        text = re.sub(r"আমি\s+(?:আপনাকে|তোমাকে)\s+(.+?)\s+(?:দিচ্ছি|দিই)", r"পরিচিত হোন \1", text)
        if style == "natural":
            has_plural_addr = bool(_PLURAL_ADDR_RE.search(src_low))
            bn_hello = (
                "হ্যালো গাইজ"
                if "guys" in src_low
                else ("হ্যালো বন্ধুরা" if has_plural_addr else ("হাই" if re.search(r"\bhi\b", src_low) else ("হে" if re.search(r"\bhey\b", src_low) else "হ্যালো")))
            )
            natural_bn: list[tuple[str, str]] = [
                (_indic_word_pat(r"নমস্কার\s+বন্ধুরা", "bn"), "হ্যালো গাইজ" if "guys" in src_low else "হ্যালো বন্ধুরা"),
                (_indic_word_pat(r"নমস্কার", "bn"), bn_hello),
                (_indic_word_pat(r"ওহে\s+বন্ধুরা", "bn"), "হ্যালো গাইজ"),
                (r"বহুভাষিক", "মাল্টিলিঙ্গুয়াল"),
                (r"প্রশিক্ষক", "ইন্সট্রাক্টর"),
                (r"প্রকল্প", "প্রজেক্ট"),
                (r"প্রণালী", "সিস্টেম"),
                (r"কৃত্রিম\s+বুদ্ধিমত্তা", "এআই"),
                (_indic_word_pat(r"ইহা", "bn"), "এটা"),
                (_indic_word_pat(r"তাহা", "bn"), "ওটা"),
                (_indic_word_pat(r"অত্যন্ত", "bn"), "খুব"),
            ]
            if "program" in src_low:
                natural_bn.append((_indic_word_pat(r"কর্মসূচি", "bn"), "প্রোগ্রাম"))
            if "mission" in src_low:
                natural_bn.append((_indic_word_pat(r"অভিযান", "bn"), "মিশন"))
            if "team" in src_low:
                natural_bn.append((_indic_word_pat(r"দল", "bn"), "টিম"))
            if "thank" in src_low:
                natural_bn.append((_indic_word_pat(r"ধন্যবাদ", "bn"), "থ্যাঙ্ক ইউ"))
            if "please" in src_low:
                natural_bn.append((r"অনুগ্রহ\s+করে", "প্লিজ"))
            if "friendly neighborhood" in src_low:
                natural_bn.append((r"(?:মিলনসার|বন্ধুত্বপূর্ণ)\s+প্রতিবেশী", "ফ্রেন্ডলি নেবারহুড"))
            for pat, rep in natural_bn:
                text = re.sub(pat, rep, text)

    if opening_pat and style == "natural":
        greet_str = ""
        for pat, rmap in _OPENING_GREETINGS:
            if pat == opening_pat:
                greet_str = rmap.get(target_lang, "")
                break
        if greet_str:
            text = f"{greet_str}, {text}"

    text = _transliterate_ascii_for_speech(text, target_lang)
    text = re.sub(r"\.{3,}", "\u2026", text)
    if target_lang in ("hi", "bn"):
        text = re.sub(r"(?<!\d)\.(?!\d|\.)(?=\s|$)", "\u0964", text)
    text = re.sub(r"\s+([,;:.?!\u0964\u2026])", r"\1", text)
    text = re.sub(r"(?<!\d)([,;:\u0964?!])(?=[^\s,;:.?!\u0964\u2026\"\'\)\]])", r"\1 ", text)
    return re.sub(r"\s+", " ", text).strip()


def _sync_terminal_punctuation(translated: str, source_text: str, target_lang: str) -> str:
    """Preserve question/exclamation/ellipsis sentence intent if MT normalized terminal punctuation."""
    tr = (translated or "").strip()
    src = (source_text or "").strip()
    if not tr or not src:
        return tr
    end_mark = "\u0964" if target_lang in ("hi", "bn") else "."
    if src.endswith(("?!", "!?")):
        return re.sub(r"[\u0964.?!\u2026]+$", "", tr).rstrip() + "?!"
    if src.endswith("?") and not tr.endswith(("?", "?!", "!?")):
        return re.sub(r"[\u0964.\u2026]+$", "", tr).rstrip() + "?"
    if src.endswith("!") and not tr.endswith(("!", "?", "?!", "!?")):
        return re.sub(r"[\u0964.]+$", "", tr).rstrip() + "!"
    if (src.endswith("\u2026") or src.endswith("...")) and not tr.endswith(("\u2026", "?", "!")):
        return re.sub(r"[\u0964.]+$", "", tr).rstrip() + "\u2026"
    if src.endswith(",") and not re.search(r"[,;\u0964.?!\u2026]$", tr):
        return tr + ","
    if src.endswith(".") and not re.search(r"[\u0964.?!\u2026]$", tr):
        return tr + end_mark
    return tr


def _translate_single(text: str, source_lang: str, target_lang: str, style: str = "natural") -> str:
    if not text.strip():
        return ""
    opening_pat, prepped = _prepare_dubbing_source(text, source_lang, style=style)
    for attempt in range(2):
        out = _gtx_translate(prepped, source_lang, target_lang)
        if out:
            return _polish_dubbing_translation(out, target_lang, source_text=text, style=style, opening_pat=opening_pat)
        out = _deep_translate(prepped, source_lang, target_lang)
        if out:
            return _polish_dubbing_translation(out, target_lang, source_text=text, style=style, opening_pat=opening_pat)
        if attempt == 0:
            time.sleep(0.5)
    raise RuntimeError(
        f"Translation failed for utterance '{text[:60]}...'. Check internet connectivity."
    )


def _trim_filler_verbosity(translated: str, target_lang: str, max_chars: int) -> str:
    """Lightly tighten verbal bloat only when translated text significantly exceeds its time slot."""
    if len(translated) <= max_chars:
        return translated

    if target_lang == "hi":
        phrases = ["वास्तव में", "मूल रूप से", "मेरा मतलब है"]
    elif target_lang == "bn":
        phrases = ["আসলে", "মূলত", "মানে হলো"]
    else:
        phrases = []

    tight = translated
    for phrase in phrases:
        pat = rf"(?:(?<=^)|(?<=[\s,।])){re.escape(phrase)}(?=$|[\s.,!?।])"
        tight = re.sub(pat, "", tight)
    tight = re.sub(r"\s+", " ", tight).strip(" ,")
    return tight or translated


_ELLIPSIS_VERBS = (
    "know", "believe", "think", "remember", "want",
    "need", "love", "like", "hate", "mean",
    "understand", "care", "agree",
)


def _resolve_ellipsis_for_translation(text: str, prev_text: str) -> str:
    """Resolve short pro-verb replies ('I do?' -> 'I know?') from previous dialogue line."""
    if not prev_text:
        return text
    m = re.match(r"^\s*((?:yes|no),?\s+)?(i|you|we|they)\s+do(\??)\s*$", text, flags=re.I)
    if not m:
        return text
    lead = m.group(1) or ""
    subj = m.group(2)
    qmark = m.group(3) or ""
    prev_low = prev_text.lower()
    for verb in _ELLIPSIS_VERBS:
        if re.search(rf"\b{verb}\b", prev_low):
            return f"{lead}{subj} {verb}{qmark}".strip()
    return text


_PLURAL_ADDR_RE = re.compile(
    r"\b(?:guys|everyone|everybody|friends|people|folks|all\s+of\s+you|ladies|team|boys|students|viewers)\b",
    flags=re.I,
)


_DEV_L = r"(?<![\u0900-\u097FA-Za-z0-9_])"
_DEV_R = r"(?=$|[\s.,!?।;:\"\'\)\]])"


def _inflect_hindi_gender(
    text: str,
    source_text: str,
    speaker_gender: Optional[str] = None,
    addressee_gender: Optional[str] = None,
) -> str:
    """Align 1st-person and 2nd-person Hindi verb morphology with speaker/addressee gender."""
    if not text:
        return text

    out = text
    if speaker_gender == "female":
        out = re.sub(_DEV_L + r"(मैं(?:\s+[^\s।?!,]+){0,4}?\s+[\u0900-\u097F]+?)ता\s+(हूं|हूँ)" + _DEV_R, r"\1ती \2", out)
        out = re.sub(_DEV_L + r"(मैं(?:\s+[^\s।?!,]+){0,4}?\s+[\u0900-\u097F]+?)ता\s+था" + _DEV_R, r"\1ती थी", out)
        out = re.sub(_DEV_L + r"(मैं(?:\s+[^\s।?!,]+){0,4}?)\s+रहा\s+(हूं|हूँ)" + _DEV_R, r"\1 रही \2", out)
        out = re.sub(_DEV_L + r"(मैं(?:\s+[^\s।?!,]+){0,4}?)\s+रहा\s+था" + _DEV_R, r"\1 रही थी", out)

    if addressee_gender == "female" and not _PLURAL_ADDR_RE.search(source_text or ""):
        out = re.sub(_DEV_L + r"(आप(?:\s+[^\s।?!,]+){0,4}?\s+[\u0900-\u097F]+?)ते\s+हैं" + _DEV_R, r"\1ती हैं", out)
        out = re.sub(_DEV_L + r"(आप(?:\s+[^\s।?!,]+){0,4}?\s+[\u0900-\u097F]+?)ते\s+थे" + _DEV_R, r"\1ती थीं", out)
        out = re.sub(_DEV_L + r"(आप(?:\s+[^\s।?!,]+){0,4}?)\s+रहे\s+हैं" + _DEV_R, r"\1 रही हैं", out)
        out = re.sub(_DEV_L + r"(तुम(?:\s+[^\s।?!,]+){0,4}?\s+[\u0900-\u097F]+?)ते\s+हो" + _DEV_R, r"\1ती हो", out)
        out = re.sub(_DEV_L + r"(तुम(?:\s+[^\s।?!,]+){0,4}?)\s+रहे\s+हो" + _DEV_R, r"\1 रही हो", out)

    return out


def _infer_addressee_gender(
    utterances: list[Utterance],
    idx: int,
    speaker_genders: dict[str, str],
) -> Optional[str]:
    """Infer dialogue partner gender from adjacent opposing speaker turn (only in multi-speaker scenes)."""
    if len(speaker_genders) < 2:
        return None
    cur_spk = utterances[idx].speaker_id
    # Prefer immediate preceding turn within 4.5s, otherwise next turn within 4.5s
    if idx > 0 and utterances[idx - 1].speaker_id != cur_spk:
        if (utterances[idx].start_s - utterances[idx - 1].end_s) <= 4.5:
            return speaker_genders.get(utterances[idx - 1].speaker_id)
    if idx + 1 < len(utterances) and utterances[idx + 1].speaker_id != cur_spk:
        if (utterances[idx + 1].start_s - utterances[idx].end_s) <= 4.5:
            return speaker_genders.get(utterances[idx + 1].speaker_id)
    return None


_NON_LATIN_FOREIGN_LANGS = {"ja", "zh", "ko", "ru", "uk", "ar", "th", "el", "he"}


def _should_preserve_foreign_segment(
    duration_s: float,
    active_s: float,
    top_lang: str,
    top_prob: float,
    main_lang_prob: float,
    native_logprob: float,
    main_logprob: float,
    native_text: str,
    main_lang: str = "en",
    target_lang: str = "hi",
) -> bool:
    """Strict 5-gate verifier to preserve genuine non-main foreign dialogue without false positives."""
    if duration_s < 1.15 or active_s < 1.0:
        return False
    lang_l = (top_lang or "").strip().lower()
    if not lang_l or lang_l in (main_lang.lower(), target_lang.lower(), "nn", "la"):
        return False
    txt = (native_text or "").strip()
    if not txt or _looks_like_asr_gibberish([{"text": txt}]):
        return False

    if lang_l in _NON_LATIN_FOREIGN_LANGS:
        if top_prob < 0.84 or main_lang_prob >= 0.08:
            return False
        if not any(ord(ch) > 0x024F for ch in txt):
            return False
        return native_logprob > (main_logprob + 0.12)

    # Stricter bar for Latin-script languages so accented English or brief loanwords never skip dubbing
    if top_prob < 0.90 or main_lang_prob >= 0.05:
        return False
    return native_logprob > (main_logprob + 0.22)


def mark_foreign_passthrough_utterances(
    utterances: list[Utterance],
    vocals_16k_wav: Path,
    main_lang: str = "en",
    target_lang: str = "hi",
    model_size: str = "small",
) -> list[Utterance]:
    """
    Detect non-main foreign-language dialogue segments (e.g. Japanese/Chinese inside an
    English movie) using per-utterance language probabilities + dual acoustic logprob check.
    Must run before `release_whisper_cache()` so the loaded Whisper model is reused cleanly.
    """
    if not utterances or not Path(vocals_16k_wav).is_file():
        return utterances

    try:
        y_16k, _ = librosa.load(str(vocals_16k_wav), sr=16000, mono=True)
    except Exception:
        return utterances
    if y_16k.size < 1600:
        return utterances

    model = _get_whisper_model(model_size)
    sr = 16000
    pad = int(0.06 * sr)

    def _decode_logprob(slice_y: np.ndarray, lang_code: str) -> tuple[float, str]:
        segs_it, _ = model.transcribe(
            slice_y,
            language=lang_code,
            vad_filter=False,
            word_timestamps=False,
            beam_size=2,
        )
        segs = list(segs_it)
        if not segs:
            return -9.9, ""
        tot_w = sum(max(len((s.text or "").strip()), 1) for s in segs)
        w_lp = sum(float(getattr(s, "avg_logprob", -2.0)) * max(len((s.text or "").strip()), 1) for s in segs) / max(1, tot_w)
        joined = re.sub(r"\s+", " ", " ".join((s.text or "").strip() for s in segs)).strip()
        return w_lp, joined

    for utt in utterances:
        act_s = utt.active_speech_s if utt.active_speech_s is not None else utt.duration_s
        if utt.duration_s < 1.15 or act_s < 1.0:
            continue

        s_i = max(0, int(round(utt.start_s * sr)) - pad)
        e_i = min(len(y_16k), int(round(utt.end_s * sr)) + pad)
        seg = y_16k[s_i:e_i]
        if seg.size < int(1.0 * sr):
            continue
        peak = float(np.max(np.abs(seg)))
        if peak < 1e-4:
            continue
        seg_norm = (seg / peak * 0.90).astype(np.float32)

        try:
            top_lang, top_prob, probs = model.detect_language(seg_norm)
        except Exception:
            continue

        prob_map = {str(k).lower(): float(v) for k, v in (probs or [])}
        main_prob = prob_map.get(main_lang.lower(), 0.0)
        tl_low = str(top_lang or "").lower()
        min_p = 0.84 if tl_low in _NON_LATIN_FOREIGN_LANGS else 0.90
        max_mp = 0.08 if tl_low in _NON_LATIN_FOREIGN_LANGS else 0.05
        if tl_low in (main_lang.lower(), target_lang.lower(), "nn", "la") or float(top_prob) < min_p or main_prob >= max_mp:
            continue

        try:
            nat_lp, nat_txt = _decode_logprob(seg_norm, tl_low)
            main_lp, _ = _decode_logprob(seg_norm, main_lang.lower())
        except Exception:
            continue

        if _should_preserve_foreign_segment(
            duration_s=utt.duration_s,
            active_s=act_s,
            top_lang=tl_low,
            top_prob=float(top_prob),
            main_lang_prob=main_prob,
            native_logprob=nat_lp,
            main_logprob=main_lp,
            native_text=nat_txt,
            main_lang=main_lang,
            target_lang=target_lang,
        ):
            utt.preserve_original = True
            utt.detected_lang = tl_low
            utt.source_text = nat_txt
            print(
                f"[ForeignPassthrough] Utterance {utt.index} ({utt.start_s:.2f}s..{utt.end_s:.2f}s) "
                f"preserved original ({tl_low} p={float(top_prob):.2f}, lp {nat_lp:.2f}>{main_lp:.2f}): {nat_txt}"
            )

    return utterances


_TUM_RE = re.compile(_indic_word_pat(r"तुम|तुम्हें|तुम्हे|तुम्हारा|तुम्हारी|तुम्हारे|तुमसे|तुमको|तुमने|तेरा|तेरी|तुझे"))
_AAP_RE = re.compile(_indic_word_pat(r"आप|आपको|आपका|आपकी|आपके|आपसे|आपने"))
_HOSTILE_CASUAL_RE = re.compile(
    r"\b(?:kill|murder|hunt|shoot|die|dead|shut up|idiot|stupid|moron|fool|brat|bastard|dammit)\b",
    flags=re.I,
)


def _harmonize_hindi_register(utterances: list[Utterance]) -> None:
    """Keep 2nd-person Hindi pronouns ('तुम' vs 'आप') consistent within a speaker's scene dialogue."""
    by_spk: dict[str, list[Utterance]] = {}
    for u in utterances:
        if not getattr(u, "preserve_original", False) and (u.translated_text or "").strip():
            by_spk.setdefault(u.speaker_id, []).append(u)

    for spk_utts in by_spk.values():
        tum_cnt = sum(len(_TUM_RE.findall(u.translated_text)) for u in spk_utts)
        aap_cnt = sum(len(_AAP_RE.findall(u.translated_text)) for u in spk_utts)
        has_hostile = any(_HOSTILE_CASUAL_RE.search(u.source_text or "") for u in spk_utts)
        if tum_cnt == 0 or aap_cnt == 0:
            continue
        use_tum = (tum_cnt >= aap_cnt) or (has_hostile and tum_cnt >= 1)
        for u in spk_utts:
            txt = u.translated_text
            if use_tum and _AAP_RE.search(txt):
                for pat, rep in (
                    (_indic_word_pat(r"आपको"), "तुम्हें"),
                    (_indic_word_pat(r"आपका"), "तुम्हारा"),
                    (_indic_word_pat(r"आपकी"), "तुम्हारी"),
                    (_indic_word_pat(r"आपके"), "तुम्हारे"),
                    (_indic_word_pat(r"आपसे"), "तुमसे"),
                    (_indic_word_pat(r"आपने"), "तुमने"),
                    (_indic_word_pat(r"आप"), "तुम"),
                ):
                    txt = re.sub(pat, rep, txt)
                txt = re.sub(_indic_word_pat(r"(तुम(?:\s+[^\s।?!,]+){0,4}?\s+[\u0900-\u097F]+?(?:ते|ती|ता)?)\s+हैं"), r"\1 हो", txt)
                txt = re.sub(r"([\u0900-\u097F]+?)एंगे(?=$|[\s.,!?।])", r"\1ोगे", txt)
            elif (not use_tum) and _TUM_RE.search(txt):
                for pat, rep in (
                    (_indic_word_pat(r"तुम्हें|तुम्हे|तुमको|तुझे"), "आपको"),
                    (_indic_word_pat(r"तुम्हारा|तेरा"), "आपका"),
                    (_indic_word_pat(r"तुम्हारी|तेरी"), "आपकी"),
                    (_indic_word_pat(r"तुम्हारे"), "आपके"),
                    (_indic_word_pat(r"तुमसे"), "आपसे"),
                    (_indic_word_pat(r"तुमने"), "आपने"),
                    (_indic_word_pat(r"तुम"), "आप"),
                ):
                    txt = re.sub(pat, rep, txt)
                txt = re.sub(_indic_word_pat(r"(आप(?:\s+[^\s।?!,]+){0,4}?\s+[\u0900-\u097F]+?(?:ते|ती|ता)?)\s+हो"), r"\1 हैं", txt)
                txt = re.sub(r"([\u0900-\u097F]+?)ओगे(?=$|[\s.,!?।])", r"\1एंगे", txt)
            u.translated_text = txt


def translate_utterances(
    utterances: list[Utterance],
    source_lang: str,
    target_lang: str,
    work_dir: Optional[Path] = None,
    dubbing_style: str = "natural",
    speaker_genders: Optional[dict[str, str]] = None,
) -> list[Utterance]:
    """Translate grouped utterances sequentially with duration-awareness, movie style, and gender context."""
    cps = TARGET_CPS.get(target_lang, 13.0)
    genders = speaker_genders or {}
    for i, utt in enumerate(utterances):
        if getattr(utt, "preserve_original", False):
            utt.translated_text = utt.source_text
            continue
        if target_lang == source_lang:
            utt.translated_text = utt.source_text
            continue
        src_for_mt = utt.source_text
        if i > 0 and not getattr(utterances[i - 1], "preserve_original", False) and (utt.start_s - utterances[i - 1].end_s) <= 2.5:
            src_for_mt = _resolve_ellipsis_for_translation(src_for_mt, utterances[i - 1].source_text)
        raw_tr = _translate_single(src_for_mt, source_lang, target_lang, style=dubbing_style)
        if target_lang == "hi" and genders:
            spk_g = genders.get(utt.speaker_id)
            addr_g = _infer_addressee_gender(utterances, i, genders)
            raw_tr = _inflect_hindi_gender(raw_tr, utt.source_text, speaker_gender=spk_g, addressee_gender=addr_g)
        speak_budget_s = utt.active_speech_s if utt.active_speech_s is not None else utt.duration_s
        budget_chars = int(speak_budget_s * cps * 1.25)
        trimmed = _trim_filler_verbosity(raw_tr, target_lang, budget_chars)
        utt.translated_text = _sync_terminal_punctuation(trimmed, utt.source_text, target_lang)

    if target_lang == "hi" and len(utterances) >= 2:
        _harmonize_hindi_register(utterances)

    if work_dir is not None:
        work_dir.mkdir(parents=True, exist_ok=True)
        out_file = work_dir / "utterances.json"
        out_file.write_text(
            json.dumps([asdict(u) for u in utterances], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return utterances


def detect_preserved_word_intervals(
    utterances: list[Utterance],
    target_lang: str,
    dialogue_16k_wav: Optional[Path] = None,
    min_span_s: float = 0.45,
    max_rel_shift: float = 0.24,
) -> list[tuple[float, float]]:
    """
    Universally detect time intervals [start_s, end_s] where the original speaker says
    exact same words/phrases that stayed preserved in the dubbed target script (e.g.,
    greetings, proper names, loanwords, brand/technical phrases) AND remain aligned in
    relative sentence position & active dubbed audio energy.

    Skipping Wav2Lip on these intervals keeps genuine, crisp original camera lips instead
    of synthetic re-generation while preserving full lip-sync fidelity.
    """
    if target_lang not in ("hi", "bn") or not utterances:
        return []

    stop_words = {"a", "an", "the", "i", "is", "to", "in", "of", "on", "at", "and", "or", "am", "be", "it"}
    overrides = _PHONETIC_OVERRIDES.get(target_lang, {})
    raw_spans: list[tuple[float, float]] = []

    for utt in utterances:
        if getattr(utt, "preserve_original", False):
            continue
        wspans = getattr(utt, "word_spans", None) or []
        tr = (utt.translated_text or "").strip()
        if not wspans or not tr:
            continue

        tr_len = max(1, len(tr))
        matched_words: list[tuple[float, float]] = []
        n_w = len(wspans)

        for wi, (raw_w, ws, we) in enumerate(wspans):
            w_clean = re.sub(r"[^A-Za-z0-9'-]", "", raw_w).lower()
            if not w_clean or (w_clean in stop_words and w_clean != "ai"):
                continue
            if w_clean == "dabbing" and "dubbing" in overrides:
                w_norm = "dubbing"
            else:
                w_norm = w_clean

            cands: list[str] = []
            if w_norm in overrides:
                cands.append(overrides[w_norm])
            tr_w = _phonetic_transliterate_word(w_norm, target_lang)
            if tr_w and tr_w not in cands:
                cands.append(tr_w)
            if w_clean not in cands:
                cands.append(w_clean)

            hit_pos = -1
            hit_len = 0
            for c in cands:
                if len(c) < 2:
                    continue
                pos = tr.lower().find(c.lower())
                if pos >= 0:
                    hit_pos = pos
                    hit_len = len(c)
                    break
            if hit_pos < 0:
                continue

            # Positional alignment guard: skip false matches if SOV grammar reordered the word far away
            src_rel = (wi + 0.5) / max(1, n_w)
            tgt_rel = (hit_pos + 0.5 * hit_len) / tr_len
            if abs(src_rel - tgt_rel) <= max_rel_shift:
                matched_words.append((max(utt.start_s, float(ws)), min(utt.end_s, float(we))))

        if not matched_words:
            continue

        # Merge adjacent kept words separated by <= 0.40s into contiguous phrases
        grouped: list[list[Any]] = [[matched_words[0][0], matched_words[0][1], 1]]
        for ws, we in matched_words[1:]:
            if ws <= grouped[-1][1] + 0.40:
                grouped[-1][1] = max(grouped[-1][1], we)
                grouped[-1][2] += 1
            else:
                grouped.append([ws, we, 1])

        for gs, ge, w_cnt in grouped:
            dur = ge - gs
            if dur >= min_span_s or (w_cnt >= 2 and dur >= 0.35):
                # Snap edge spans seamlessly through speaking-interval lead-in/tail-out margins to prevent 2-3 frame boundary flicker
                s_pad = max(0.0, utt.start_s - 0.15) if (gs - utt.start_s) <= 0.40 else round(gs + 0.02, 3)
                e_pad = round(utt.end_s + 0.20, 3) if (utt.end_s - ge) <= 0.40 else round(ge - 0.02, 3)
                if e_pad > s_pad + 0.25:
                    raw_spans.append((round(s_pad, 3), e_pad))

    if not raw_spans:
        return []

    # Acoustic overlap guard against dubbed dialogue so bypassed original lips never move over silence
    if dialogue_16k_wav is not None and Path(dialogue_16k_wav).is_file():
        try:
            y_d, sr_d = sf.read(str(dialogue_16k_wav), dtype="float32")
            if y_d.ndim > 1:
                y_d = y_d.mean(axis=1)
            peak_d = float(np.percentile(np.abs(y_d), 98)) if y_d.size else 1.0
            floor = max(1e-4, peak_d * 0.08)
            verified: list[tuple[float, float]] = []
            for s, e in raw_spans:
                i0 = max(0, int((s - 0.12) * sr_d))
                i1 = min(len(y_d), int((e + 0.12) * sr_d))
                sl = y_d[i0:i1]
                if sl.size >= int(0.15 * sr_d):
                    act_frac = float(np.mean(np.abs(sl) > floor))
                    if act_frac >= 0.22:
                        verified.append((s, e))
            raw_spans = verified
        except Exception:
            pass

    return raw_spans
