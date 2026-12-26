"""Dictated-number, postcode, and email handling for MLX Voice Desk phone calls.

Why this exists (observed in live 8 kHz UK telephony calls):
when a caller dictates a phone number with pauses, every digit / digit group becomes
its own short VAD segment. Parakeet transcribes isolated single digits on 8 kHz phone
audio badly ("seis" -> "sí", "nine" -> "nej"/"nein", "uno" -> "Juan", "cero" -> "Claro"/"Ciro"),
and Smart Turn ends the turn after each short piece, so the bot answered mid-number.
The same digits joined in one piece of audio are transcribed correctly.

DictationTurnTracker sits between the user aggregator and the LLM. The STT records the
audio + transcript of recent speech segments. When a user turn ends and the exchange
looks like a dictated phone number / postcode in progress, it holds the turn open,
waits for more digits (about 1.6 s of extra patience), and when the caller has really
finished it re-transcribes the joined audio of all the pieces and hands the aggregator
one clean transcript, annotated with a digit count for UK numbers / postcodes.
Normal conversation is untouched.
"""
from __future__ import annotations

import asyncio
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from loguru import logger

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

# ---------------------------------------------------------------- number words

_EN_UNITS = {
    "zero": 0, "oh": 0, "o": 0, "nought": 0, "naught": 0,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9,
}
_EN_TEENS = {
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13", "fourteen": "14",
    "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18", "nineteen": "19",
}
_EN_TENS = {
    "twenty": 2, "thirty": 3, "forty": 4, "fifty": 5, "sixty": 6, "seventy": 7, "eighty": 8, "ninety": 9,
}
_ES_UNITS = {
    "cero": 0, "uno": 1, "un": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
    "seis": 6, "siete": 7, "ocho": 8, "nueve": 9,
}
_ES_TEENS = {
    "diez": "10", "once": "11", "doce": "12", "trece": "13", "catorce": "14", "quince": "15",
    "dieciseis": "16", "dieciséis": "16", "diecisiete": "17", "dieciocho": "18", "diecinueve": "19",
}
_ES_TENS = {"veinte": 2, "treinta": 3, "cuarenta": 4, "cincuenta": 5, "sesenta": 6, "setenta": 7, "ochenta": 8, "noventa": 9}
_ES_VEINTI = {
    "veintiuno": "21", "veintidos": "22", "veintidós": "22", "veintitres": "23", "veintitrés": "23",
    "veinticuatro": "24", "veinticinco": "25", "veintiseis": "26", "veintiséis": "26",
    "veintisiete": "27", "veintiocho": "28", "veintinueve": "29",
}
_REPEAT = {"double": 2, "doble": 2, "triple": 3}
# Filler / connector words that may appear inside a dictated sequence without ending it.
_NEUTRAL = {
    "and", "then", "y", "e", "the", "el", "la", "my", "mi", "number", "numero", "número", "phone",
    "telefono", "teléfono", "is", "es", "it's", "its", "plus", "más", "mas", "uh", "um", "eh", "er", "em",
    "okay", "ok", "vale", "so", "well", "a", "de", "postcode", "code", "codigo", "código", "postal",
    "móvil", "movil", "mobile", "yes", "yeah", "si", "sí", "no", "please", "favor", "por",
}
_LETTER_RE = re.compile(r"^[a-zA-Z]$")

_WORD_RE = re.compile(r"[\wáéíóúüñ'+]+", re.IGNORECASE)


def _tokens(text: str) -> list[str]:
    out: list[str] = []
    text = re.sub(r"(?<=\d)\s*-\s*(?=\d)", " ", text or "")
    for t in _WORD_RE.findall(text or ""):
        t = t.lower()
        if not t.isdigit() and any(c.isdigit() for c in t) and any(c.isalpha() for c in t):
            # 'o7912' -> 'o','7912' ; 'm1' -> 'm','1' ; '4bt' -> '4','bt'
            out.extend(re.findall(r"\d+|[a-záéíóúüñ]+", t))
        else:
            out.append(t)
    return out


def _digit_value(tok: str) -> int | None:
    if tok.isdigit() and len(tok) == 1:
        return int(tok)
    if tok in _EN_UNITS:
        return _EN_UNITS[tok]
    if tok in _ES_UNITS:
        return _ES_UNITS[tok]
    return None


def extract_digits(text: str) -> str:
    """Turn spoken digits (English/Spanish words or numerals) into a digit string.

    Handles 'double six', 'sixty six', 'sesenta y seis', 'veintiocho', 'oh', '07'.
    Non-number words are ignored.
    """
    toks = _tokens(fix_digit_soundalikes(text))
    out: list[str] = []
    i = 0
    n = len(toks)
    while i < n:
        t = toks[i]
        if t.isdigit():
            out.append(t)
            i += 1
            continue
        if t in _REPEAT and i + 1 < n:
            nxt = toks[i + 1]
            v = _digit_value(nxt)
            if v is not None:
                out.append(str(v) * _REPEAT[t])
                i += 2
                continue
            if nxt.isdigit():
                out.append(nxt * _REPEAT[t])
                i += 2
                continue
        if t in _EN_TEENS:
            out.append(_EN_TEENS[t]); i += 1; continue
        if t in _ES_TEENS:
            out.append(_ES_TEENS[t]); i += 1; continue
        if t in _ES_VEINTI:
            out.append(_ES_VEINTI[t]); i += 1; continue
        tens = _EN_TENS.get(t, _ES_TENS.get(t))
        if tens is not None:
            j = i + 1
            if j < n and toks[j] in ("y",) and j + 1 < n:
                j += 1
            if j < n:
                v = _digit_value(toks[j])
                if v is not None and v != 0:
                    out.append(f"{tens}{v}")
                    i = j + 1
                    continue
            out.append(f"{tens}0")
            i += 1
            continue
        v = _digit_value(t)
        if v is not None:
            out.append(str(v))
        i += 1
    return "".join(out)


def sequence_score(text: str) -> tuple[int, int, int]:
    """Return (digit_count, letter_count, other_word_count) for dictation detection."""
    toks = _tokens(fix_digit_soundalikes(text))
    digits = 0
    letters = 0
    other = 0
    for t in toks:
        if t.isdigit():
            digits += len(t)
        elif (t in _EN_UNITS or t in _ES_UNITS or t in _EN_TEENS or t in _ES_TEENS or t in _ES_VEINTI
              or t in _EN_TENS or t in _ES_TENS):
            digits += 1
        elif t in _REPEAT:
            digits += 1
        elif _LETTER_RE.match(t) and t not in ("y", "e", "o", "a"):
            letters += 1
        elif t in _NEUTRAL or t in ("capital",):
            pass
        else:
            other += 1
    # 'o' is both a letter and Spanish/English zero; count as digit via _EN_UNITS above.
    return digits, letters, other


def is_sequence_like(text: str) -> bool:
    """True if the transcript is (mostly) dictated digits / postcode characters."""
    d, l, o = sequence_score(text)
    if d + l == 0:
        return False
    return o <= max(1, (d + l) // 3)


_INTENT_RE = re.compile(
    r"\b(phone|numbers?|mobiles?|telephone|cell|contact|post\s?codes?|postal|zip|code)\b"
    r"|\b(n[uú]mero|tel[eé]fono|m[oó]vil|c[oó]digo postal|contacto)\b"
    r"|my phone number|mi n[uú]mero",
    re.IGNORECASE,
)


def mentions_number_intent(text: str) -> bool:
    return bool(_INTENT_RE.search(text or ""))


_EMAIL_INTENT_RE = re.compile(r"\b(e-?mail|email address)\b", re.IGNORECASE)
_EMAIL_PROVIDER_RE = re.compile(
    r"\b(gmail|googlemail|hotmail|outlook|live|yahoo|icloud|proton|protonmail|"
    r"btinternet|sky|virginmedia)\b",
    re.IGNORECASE,
)
_EMAIL_FULL_RE = re.compile(r"^[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}$")
_EMAIL_FILLER_RE = re.compile(
    r"\b(my\s+e-?mail\s+(?:address\s+)?is|e-?mail\s+(?:address\s+)?is|e-?mail\s+address|e-?mail|"
    r"it'?s|its|that'?s|uh|um|er|eh|em|yeah|yes|ok|okay|please|so|well)\b",
    re.IGNORECASE,
)
_EMAIL_CONVERSATIONAL_Q_RE = re.compile(
    r"\?|\b(how|what|when|where|which|who|why|can|could|would|do|does|did|are|is there|how much|quote|price|cost)\b",
    re.IGNORECASE,
)


def mentions_email_intent(text: str) -> bool:
    return bool(_EMAIL_INTENT_RE.search(text or ""))


def extract_email_candidate(text: str, context: bool = False) -> tuple[str, str]:
    """Normalize a spoken email dictation into (email_or_partial, 'complete'|'incomplete'|'none').

    Triggers only when the text contains '@', a common email provider, or 'at'/'dot' while in email
    context — ordinary sentences like "I'm at home" or "call me at five" return ('', 'none').
    """
    raw = (text or "").strip()
    if not raw:
        return "", "none"

    has_at_sym = "@" in raw
    has_provider = bool(_EMAIL_PROVIDER_RE.search(raw))
    has_spoken_at = bool(re.search(r"\bat\b", raw, re.IGNORECASE))
    has_spoken_dot = bool(re.search(r"\bdot\b", raw, re.IGNORECASE))
    has_email_word = bool(_EMAIL_INTENT_RE.search(raw))

    if not (has_at_sym or has_provider or (context and (has_spoken_at or has_spoken_dot))):
        return "", "none"

    # Guard against normal English sentences containing "at" when not actually giving an email
    if not has_at_sym and not has_provider and not has_spoken_dot:
        if not context:
            return "", "none"
        if re.search(r"\bat\s+(home|work|school|five|six|seven|eight|nine|ten|noon|night|the|my|your|our|one|two|three|four)\b", raw, re.IGNORECASE):
            return "", "none"
        if _EMAIL_CONVERSATIONAL_Q_RE.search(raw) and not has_email_word:
            return "", "none"

    s = raw.lower()
    s = _EMAIL_FILLER_RE.sub(" ", s)
    s = re.sub(r"\bunderscore\b", "_", s)
    s = re.sub(r"\b(dash|hyphen)\b", "-", s)
    s = re.sub(r"\bat\b", "@", s)
    s = re.sub(r"\bdot\b", ".", s)
    # Remove punctuation except email characters
    s = re.sub(r"[^a-z0-9@._%+\-\s]", " ", s)
    # Collapse spaces around '@' and '.' and '-', '_'
    s = re.sub(r"\s*([@._+\-])\s*", r"\1", s)
    # Collapse runs of single letters separated by spaces (e.g. "j o h n" -> "john")
    toks = s.split()
    merged: list[str] = []
    for tok in toks:
        if merged and (
            (len(tok) == 1 and tok.isalpha() and len(merged[-1]) <= 2 and merged[-1].isalpha())
            or "@" in tok
            or "." in tok
            or "@" in merged[-1]
            or merged[-1].endswith(".")
            or merged[-1].endswith("-")
            or merged[-1].endswith("_")
        ):
            merged[-1] = merged[-1] + tok
        else:
            merged.append(tok)

    # Pick the best token containing '@' or '.', or fallback to joined tokens in email context
    cand = ""
    for tok in merged:
        if "@" in tok:
            cand = tok.strip(".")
            break
    if not cand:
        joined = "".join(merged).strip(".")
        if "@" in joined:
            cand = joined
        elif has_provider:
            cand = joined
        elif context and (has_spoken_at or has_spoken_dot):
            cand = joined

    if not cand:
        return "", "none"

    # Common trailing punctuation cleanup
    cand_clean = cand.rstrip(".,")
    if _EMAIL_FULL_RE.match(cand_clean) and not cand.endswith("."):
        return cand_clean, "complete"
    if "@" in cand or has_provider or (context and (has_spoken_at or has_spoken_dot)):
        return cand_clean if cand_clean else cand, "incomplete"
    return "", "none"


# ---------------------------------------------------------------- UK validation

def uk_phone_status(digits: str) -> tuple[str, str]:
    """Classify a digit string as a UK phone number.

    Returns (status, detail): status in {'complete', 'incomplete', 'invalid', 'none'}.
    """
    d = digits
    if not d:
        return "none", ""
    if d.startswith("0044"):
        d = "0" + d[4:]
    elif d.startswith("44") and len(d) >= 11:
        d = "0" + d[2:]
    if not d.startswith("0"):
        return "none", ""
    n = len(d)
    if d.startswith("07"):
        if n == 11:
            return "complete", d
        if n < 11:
            return "incomplete", d
        return "invalid", d
    if d[:2] in ("01", "02", "03"):
        if n == 11:
            return "complete", d
        if n == 10:
            return "maybe10", d
        if n < 10:
            return "incomplete", d
        return "invalid", d
    if n < 10:
        return "incomplete", d
    return "none", d


def group_uk_phone(d: str) -> str:
    if len(d) == 11 and d.startswith("07"):
        return f"{d[:5]} {d[5:8]} {d[8:]}"
    if len(d) == 11:
        return f"{d[:4]} {d[4:7]} {d[7:]}"
    if len(d) == 10:
        return f"{d[:4]} {d[4:7]} {d[7:]}"
    # partial: groups of 3-4
    parts = [d[:5]] + [d[i:i + 3] for i in range(5, len(d), 3)] if len(d) > 5 else [d]
    return " ".join(p for p in parts if p)


def digit_words(d: str, lang: str = "en") -> str:
    en = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    es = ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve"]
    table = es if lang == "es" else en
    groups = group_uk_phone(d).split(" ")
    return ", ".join(" ".join(table[int(c)] for c in g) for g in groups)


_NOT_PC_LETTERS = {
    "my", "is", "the", "and", "oh", "to", "too", "for", "it", "its", "in", "on", "at", "of", "es", "el",
    "la", "mi", "un", "yes", "no", "ok", "you", "are", "be", "so", "me", "we",
}

_PC_RE = re.compile(r"^([A-Z]{1,2})(\d[A-Z\d]?)(\d)([A-Z]{2})$")

# Frequent Parakeet mis-hearings of isolated English digits on 8 kHz phone audio.
_DIGIT_SOUNDALIKE = {
    "zig": "six", "zigs": "six", "zigs.": "six", "ziggs": "six", "sicks": "six", "seeks": "six",
    "ate": "eight", "tree": "three", "fife": "five", "niner": "nine", "won": "one",
    "tu": "two", "too": "two", "ho": "oh", "owe": "oh", "зикс": "six", "сикс": "six",
}


def fix_digit_soundalikes(text: str) -> str:
    def rep(m):
        w = m.group(0)
        r = _DIGIT_SOUNDALIKE.get(w.lower())
        return r if r else w
    return re.sub(r"[^\W\d_]+", rep, text or "")


def postcode_from_text(text: str) -> str | None:
    """Best-effort UK postcode from a transcript like 'M one four B T' / 'M1 4BT' / 'Capital M One four Capital B Capital C'."""
    toks = _tokens(text)
    chars: list[str] = []
    for t in toks:
        if t in ("capital", "letter") or t in _NOT_PC_LETTERS or t in _NEUTRAL:
            continue
        if t.isalnum() and not t.isalpha() and not t.isdigit():
            chars.append(t.upper())
            continue
        if t.isdigit():
            chars.append(t)
            continue
        v = _digit_value(t)
        if v is not None and t not in ("o",):
            chars.append(str(v))
            continue
        if t == "o":
            chars.append("O")
            continue
        if 1 <= len(t) <= 3 and t.isalpha() and t not in _NOT_PC_LETTERS:
            chars.extend(list(t.upper()))
            continue
        if t.isalpha() and t.upper() == t and len(t) <= 4 and t.isupper():
            chars.extend(list(t))
            continue
        # a token like 'm1' or '4bt'
        if re.fullmatch(r"[a-z\d]{2,4}", t) and any(c.isdigit() for c in t):
            chars.append(t.upper())
            continue
        return None if not chars else None
    s = "".join(chars)
    return s or None


# ---------------------------------------------------------------- segment store

@dataclass
class Segment:
    audio: bytes
    text: str
    t: float


class SegmentStore:
    """Recent STT speech segments (16 kHz PCM) with their individual transcripts."""

    def __init__(self, keep: int = 40):
        self.segments: list[Segment] = []
        self.keep = keep

    def add(self, audio: bytes, text: str) -> None:
        self.segments.append(Segment(audio=audio, text=text, t=time.monotonic()))
        if len(self.segments) > self.keep:
            del self.segments[: len(self.segments) - self.keep]

    def since(self, t0: float) -> list[Segment]:
        return [s for s in self.segments if s.t >= t0]


def join_segments(segs: list[Segment], sr: int = 16000, max_secs: float = 28.0) -> bytes:
    """Concatenate the stored speech segments as they were (each already carries its natural
    pre-roll and trailing silence). Trimming or shortening the gaps made Parakeet drop or
    hallucinate digits in tests, so the audio is left untouched apart from a length cap and a
    gentle boost for very quiet phone audio."""
    pieces = [s.audio for s in segs if s.audio]
    if not pieces:
        return b""
    joined = b"".join(pieces)
    maxb = int(sr * max_secs) * 2
    if len(joined) > maxb:
        joined = joined[-maxb:]
    a = np.frombuffer(joined, dtype=np.int16).astype(np.float32) / 32768.0
    speech = a[np.abs(a) > 0.01]
    if speech.size > 100:
        rms = float(np.sqrt(np.mean(speech * speech)))
        peak = float(np.abs(a).max())
        if 0 < rms < 0.08 and peak > 0:
            g = min(0.08 / rms, 0.9 / peak, 4.0)
            a = a * g
            joined = (np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes()
    return joined


# ---------------------------------------------------------------- tracker

from pipecat.frames.frames import (
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    SystemFrame,
    TTSSpeakFrame,
)

_ANNOT_RE = re.compile(r"\s*\[(?:phone digits|postcode|spelled letters|email)[^\]]*\]\s*", re.IGNORECASE)


def strip_annotation(text: str) -> str:
    return _ANNOT_RE.sub(" ", text or "").strip()


_CONFIRM_WORDS = {
    "yes", "yeah", "yep", "yup", "yeh", "yea", "correct", "right", "sure", "ok", "okay", "no", "nope",
    "sí", "si", "vale", "exacto", "correcto", "perfecto", "claro", "that's", "thats", "it", "is",
}


class DictationTurnTracker(FrameProcessor):
    """Sits between the user aggregator and the LLM.

    When a finished user turn looks like a phone number / postcode dictation that is
    still in progress, the LLMContextFrame that would make the bot answer is held back.
    If the caller resumes speaking, the hold simply continues. Once the caller has been
    quiet for the grace period, the joined audio of all dictation pieces is
    re-transcribed, the separate fragment messages in the context are replaced by one
    clean transcript with a digit-count note, and the held frame is released to the LLM.
    """

    def __init__(
        self,
        store: SegmentStore,
        transcribe: Callable[[bytes], str],
        *,
        grace_secs: float = 1.5,
        complete_grace_secs: float = 0.3,
        announce_grace_secs: float = 1.5,
        max_hold_secs: float = 25.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._store = store
        self._transcribe = transcribe
        self._grace = grace_secs
        self._complete_grace = complete_grace_secs
        self._announce_grace = announce_grace_secs
        self._last_joined = ""
        self._user_turns_since_ask = 0
        self._max_hold = max_hold_secs

        self._holding = False
        self._held_frame: tuple[Frame, FrameDirection] | None = None
        self._queued: list[tuple[Frame, FrameDirection]] = []
        self._hold_started = 0.0
        self._dict_start_t = 0.0
        self._pieces = 0
        self._timer: asyncio.Task | None = None
        self._user_speaking = False
        self._asked_for_number = False
        self._dictation_started_by_prompt = False
        self._bot_parts: list[str] = []
        self._lock = asyncio.Lock()
        self._spell_ctx = False
        self._spell_hold = False
        self._pc_ctx = False
        self._email_ctx = False
        self._last_forward_t = 0.0
        self._whisper = None

    # -------------------------------------------------------------- helpers
    def _cancel_timer(self):
        # BES-34: when the hold timer itself releases the turn, _release() calls this. Cancelling the
        # running timer task there made the next await inside _release (Whisper second pass /
        # Postcodes.io check) raise CancelledError, so the turn was never forwarded to the LLM.
        if self._timer and not self._timer.done() and self._timer is not asyncio.current_task():
            self._timer.cancel()
        self._timer = None

    @staticmethod
    def _msgs(frame: LLMContextFrame) -> list:
        ctx = frame.context
        return ctx.get_messages() if hasattr(ctx, "get_messages") else ctx.messages

    @staticmethod
    def _role(m) -> str:
        return m.get("role", "") if isinstance(m, dict) else getattr(m, "role", "")

    @staticmethod
    def _content(m) -> str:
        c = m.get("content", "") if isinstance(m, dict) else getattr(m, "content", "")
        if isinstance(c, list):
            c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
        return str(c or "")

    def _trailing_user(self, msgs: list) -> tuple[int, list[str]]:
        """Index of first trailing user message and their texts."""
        i = len(msgs)
        texts: list[str] = []
        while i > 0 and self._role(msgs[i - 1]) == "user":
            i -= 1
            texts.insert(0, strip_annotation(self._content(msgs[i])))
        return i, texts

    def _dict_suffix_start(self, pieces: list[str]) -> int:
        """Start index (within trailing user pieces) of the dictation suffix.

        Walks back from the latest piece while pieces are digit/postcode-like, short
        fragments, or a 'my phone number is' announcement. Earlier conversation that was
        never answered (e.g. because the bot was interrupted) stays untouched.
        """
        k = len(pieces)
        while k > 0:
            p = pieces[k - 1]
            words = _tokens(p)
            if k < len(pieces) and mentions_number_intent(p) and not is_sequence_like(p) and len(words) <= 8:
                k -= 1
                break
            if k < len(pieces) and mentions_number_intent(p):
                k -= 1
                break

            if is_sequence_like(p) or mentions_number_intent(p) or (len(words) <= 3 and not re.search(
                    r"\b(hello|hi|hola|thanks|thank|gracias|bye|wait|espera)\b", p, re.I)) or self._is_done_phrase(p):
                k -= 1
                continue
            break
        return k

    def _recent_assistant_asked(self, msgs: list, before: int) -> bool:
        """True if one of the last two assistant messages asked for a phone number / postcode."""
        seen = 0
        for j in range(before - 1, -1, -1):
            if self._role(msgs[j]) == "assistant":
                if mentions_number_intent(self._content(msgs[j])):
                    return True
                seen += 1
                if seen >= 2:
                    return False
        return False

    def _last_assistant(self, msgs: list, before: int) -> str:
        for j in range(before - 1, -1, -1):
            if self._role(msgs[j]) == "assistant":
                return self._content(msgs[j])
        return ""

    @staticmethod
    def _ends_with_announcement(t: str) -> bool:
        """Caller announced something and is about to dictate: '... is', '... es', 'my number is', 'postcode ...'."""
        t = (t or "").strip()
        if not t:
            return False
        if re.search(r"\b(is|es|are|son|was)\s*[:.]?\s*$", t, re.IGNORECASE):
            return True
        if re.search(r"\b(post\s?code|postcode|c[oó]digo postal|number|n[uú]mero|phone|mobile|tel[eé]fono)\b\s*[:.]?\s*$",
                     t, re.IGNORECASE):
            return True
        return False

    @staticmethod
    def _is_done_phrase(t: str) -> bool:
        return bool(re.search(
            r"\b(that's it|thats it|that is it|that's all|thats all|done|finished|ya está|ya esta|"
            r"eso es todo|termin[eé]|listo)\b", t, re.IGNORECASE))

    @staticmethod
    def _is_confirmation(t: str) -> bool:
        """Short yes/no style replies ("Yes, yeah.", "that's right", "vale") are never dictation."""
        words = re.findall(r"[a-záéíóúñ']+", (t or "").lower())
        if not words or len(words) > 5:
            return False
        joined = " ".join(words)
        phrases = {"that's right", "that is right", "thats right", "that's correct", "thats correct"}
        rest = joined
        for ph in phrases:
            rest = rest.replace(ph, " ")
        left = rest.split()
        return all(w in _CONFIRM_WORDS for w in left)

    def _should_hold(self, pieces: list[str], asked: bool) -> tuple[bool, str]:
        text = " ".join(p for p in pieces if p).strip()
        if not text or self._is_done_phrase(text):
            return False, ""
        if self._is_confirmation(text):
            return False, "confirmation"
        d, l, o = sequence_score(text)
        digits = extract_digits(text)
        email_ctx = bool(getattr(self, "_email_ctx", False))
        email_val, email_st = extract_email_candidate(text, context=email_ctx)
        if email_st == "complete":
            return False, "email-complete"
        if email_st == "incomplete":
            return True, "email-incomplete"
        ctx = asked or mentions_number_intent(text) or self._holding

        pc = postcode_from_text(text) if l > 0 else None
        if pc and _PC_RE.match(pc):
            return False, "postcode-complete"

        sp = self._spelling_view(text, asked)
        if sp is not None:
            if sp["pc_status"] == "complete":
                return False, "postcode-complete"
            if sp["pc_status"] == "incomplete":
                return True, "postcode-incomplete"
            if sp["spelling"]:
                return True, "spelling"

        if is_sequence_like(text) and (d + l) >= 1:
            if digits and uk_phone_status(digits)[0] == "complete":
                return False, "complete"
            if ctx or (d + l) >= 2 or self._holding:
                return True, "sequence"
            return False, "short-number-no-context"

        words = _tokens(text)
        if email_ctx and len(words) <= 4 and not _EMAIL_CONVERSATIONAL_Q_RE.search(text):
            if not re.search(r"\b(hello|hi|thanks|thank|bye|repeat|wait|no|skip|later|don't|dont)\b", text, re.I):
                return True, "email-incomplete"
        if ctx and len(words) <= 3 * max(1, len(pieces)) and o <= 3 * max(1, len(pieces)):
            # short, possibly mis-transcribed digit pieces right after a phone/postcode prompt
            if not re.search(r"\b(hello|hi|hola|thanks|thank|gracias|bye|repeat|repite|wait|espera)\b", text, re.I):
                return True, "short-in-dictation"
        if mentions_number_intent(text) and (not digits or uk_phone_status(digits)[0] != "complete"):
            return True, "announced-number"
        if ctx and len(pieces) >= 1 and digits and uk_phone_status(digits)[0] in ("incomplete", "none") and len(words) <= 16:
            return True, "partial-in-context"
        return False, ""

    def _spelling_view(self, text: str, asked: bool) -> dict | None:
        """Postcode / phonetic-spelling view of a caller turn (None if it is a phone number)."""
        digits = extract_digits(text)
        if len(digits) >= 9 or (digits.startswith("0") and len(digits) >= 6):
            return None
        ctx = bool(asked or self._asked_for_number or self._spell_ctx or mentions_spelling_intent(text)
                   or self._holding and self._spell_hold)
        pc, pst, info = postcode_candidate(text, context=ctx)
        sp, runs, sinfo = spelling_evidence(text, context=ctx)
        if pst == "none" and not sp:
            return None
        if pst == "incomplete" and not (ctx or sp or info.get("strong", 0) >= 1 or info.get("nato", 0) >= 1):
            # e.g. a bare "M one" in normal speech: only meaningful in postcode context
            if not ctx:
                pst = "none"
                if not sp:
                    return None
        # A postcode reading is only trusted when the turn really looks like dictation, not a sentence
        # that happens to contain a letter-like word ("... to the hotel in Manchester" -> "H").
        spelled = info.get("letters", 0) + info.get("digits", 0)
        content = spelled + info.get("words", 0)
        dictation_like = bool(sp) or (content > 0 and spelled / content >= 0.6 and info.get("words", 0) <= 2)
        if pst == "complete" and valid_pc_complete(pc):
            dictation_like = True  # a complete valid UK postcode (incl. everyday-word spelling) is trusted
        if pst != "none" and not dictation_like:
            return None
        if pst == "incomplete" and not any(c.isdigit() for c in pc) and not (mentions_postcode(text) or getattr(self, "_pc_ctx", False)):
            # letters only ("L de Lima, de Madrid" -> LM): a spelling, not a partial postcode
            if sp:
                pst = "none"
            elif not ctx:
                return None
        letters = "".join(r for r in runs if any(c.isalpha() for c in r))
        return {"pc": pc, "pc_status": pst, "spelling": sp, "runs": runs, "letters": letters, "ctx": ctx}

    # -------------------------------------------------------------- release
    async def _arm(self, delay: float):
        self._cancel_timer()

        async def _fire():
            try:
                await asyncio.sleep(delay)
            except asyncio.CancelledError:
                return
            logger.info(f"[DICTATION timer fired] speaking={self._user_speaking} holding={self._holding}")
            if self._user_speaking:
                return
            try:
                await self._release("timer")
            except Exception as exc:
                logger.exception(f"Dictation release failed: {exc}")

        self._timer = asyncio.create_task(_fire())
        logger.info(f"[DICTATION arm] delay={delay:.2f}")

    async def _joined_digits_now(self) -> tuple[str, str]:
        """Re-transcribe the dictation audio collected so far off the event loop. Returns (joined_text, digits)."""
        segs = self._store.since(self._dict_start_t - 0.05)
        if not segs:
            return "", ""
        try:
            audio = join_segments(segs)
            txt = (await asyncio.to_thread(self._transcribe, audio) or "").strip() if audio else ""
        except Exception as exc:
            logger.warning(f"Dictation interim join failed: {exc}")
            return "", ""
        self._last_joined = txt
        return txt, extract_digits(txt)

    async def _arm_delay_for(self, pieces: list[str]) -> float:
        joined, dj = ("", "") if os.getenv("DICTATION_NO_PROGRESS") else await self._joined_digits_now()
        ds = extract_digits(" ".join(pieces))
        digits = dj if len(dj) >= len(ds) else ds
        st, _ = uk_phone_status(digits)
        pc = postcode_from_text(joined) if joined else None
        spv = self._spelling_view(" ".join(pieces) + " " + (joined or ""), True if self._spell_ctx else self._dictation_started_by_prompt)
        email_ctx = bool(getattr(self, "_email_ctx", False))
        _em_val, em_st = extract_email_candidate(joined or " ".join(pieces), context=email_ctx)
        if st == "complete" or (pc and _PC_RE.match(pc)) or (spv and spv["pc_status"] == "complete") or em_st == "complete":
            delay = self._complete_grace  # complete postcode / phone / email: release almost immediately
        elif self._is_confirmation(" ".join(pieces)):
            delay = 0.0
        elif em_st == "incomplete":
            delay = self._grace
        elif spv and (spv["pc_status"] == "incomplete" or spv["spelling"]):
            delay = self._grace  # wait for the rest of the postcode / spelling
        elif not digits:
            delay = self._announce_grace  # caller said e.g. "my number is" and is about to dictate
        else:
            delay = self._grace
        logger.info(f"[DICTATION progress] joined={joined!r} digits={digits!r} status={st} email={em_st} delay={delay:.2f}")
        elapsed = time.monotonic() - self._hold_started
        if elapsed + delay > self._max_hold:
            delay = max(0.2, self._max_hold - elapsed)
        return delay

    def _choose(self, pieces: list[str], joined: str, n_segs: int = 0) -> str:
        sep = " ".join(p for p in pieces if p).strip()
        if not joined:
            return sep
        # BES-32: several audio segments were re-transcribed together but the dictation suffix only kept
        # a short trailing fragment ("ya te") -> keep the longer joined re-transcription.
        if n_segs >= 2 and len(pieces) < n_segs and len(_tokens(joined)) >= len(_tokens(sep)) + 3:
            return joined
        dj, ds = extract_digits(joined), extract_digits(sep)
        if len(pieces) <= 1:
            return joined if (len(dj) > len(ds) and is_sequence_like(joined)) else sep
        # Several pieces: the joined audio gives Parakeet the digit context it needs, so trust it
        # unless it clearly lost digits relative to the separate transcripts.
        if len(dj) >= len(ds):
            return joined
        if len(dj) >= 3 and len(dj) >= len(ds) - 1 and is_sequence_like(joined):
            return joined
        return sep

    def _annotate(self, text: str) -> str:
        email_ctx = bool(getattr(self, "_email_ctx", False))
        email_val, email_st = extract_email_candidate(text, context=email_ctx)
        if email_st == "complete":
            return f"{text} [email heard: {email_val} — read it back clearly to confirm]"
        if email_st == "incomplete" and email_ctx and email_val:
            return (f"{text} [email heard so far: {email_val} — incomplete email address; "
                    f"say what you have and ask for the rest]")
        spv = self._spelling_view(text, self._dictation_started_by_prompt)
        if spv is not None:
            if spv["pc_status"] == "complete":
                return (f"{text} [postcode heard: {pc_format(spv['pc'])} — complete UK postcode; read it back clearly, "
                        f"using phonetic words for easily confused letters like B/P/D/T/V/M/N if helpful, and ask to confirm]")
            if spv["pc_status"] == "incomplete":
                return (f"{text} [postcode heard so far: {pc_partial_format(spv['pc'])} — incomplete UK postcode "
                        f"(needs outward code + 1 digit + 2 letters); say what you have and ask for the remaining "
                        f"characters, do NOT confirm as complete]")
            if spv["spelling"] and spv["letters"]:
                return (f"{text} [spelled letters heard: {spv['letters']} — the caller spelled this letter by letter / "
                        f"with phonetic words; use these letters, read them back to confirm]")
        digits = extract_digits(text)
        pc = postcode_from_text(text)
        if (pc and _PC_RE.match(pc) and valid_pc_complete(pc) and is_sequence_like(text)
                and not mentions_phone_cue(text) and not (digits.startswith("0") and len(digits) >= 9)):
            return f"{text} [postcode heard: {pc[:-3]} {pc[-3:]} — complete UK postcode]"
        if len(digits) == 10 and digits.startswith("7"):
            digits = "0" + digits  # leading 0 of an 07 mobile dropped by the transcriber
        st, norm = uk_phone_status(digits)
        if st == "complete":
            return (f"{text} [phone digits heard: {group_uk_phone(norm)} = {len(norm)} digits, "
                    f"a complete UK number — read it back grouped to confirm]")
        if st == "maybe10":
            return (f"{text} [phone digits heard: {group_uk_phone(norm)} = 10 digits; UK numbers normally have 11, "
                    f"only some 01 area codes have 10 — read it back and ask if that is the full number]")
        if st == "incomplete" and (self._dictation_started_by_prompt or len(norm) >= 4):
            missing = 11 - len(norm)
            return (f"{text} [phone digits heard so far: {group_uk_phone(norm)} = {len(norm)} digits, "
                    f"{missing} short of the 11 digits of a UK phone number — NOT complete: briefly say what you "
                    f"have so far and ask for the remaining digit(s); do not confirm it as the full number]")
        if st == "invalid":
            return (f"{text} [phone digits heard: {norm} = {len(norm)} digits, more than a UK number has — "
                    f"read back what you have and ask them to repeat the number]")
        if (pc and len(pc) >= 2 and l_has_letter(pc) and valid_pc_partial(pc) and is_sequence_like(text)
                and not mentions_phone_cue(text)):
            return f"{text} [postcode characters heard so far: {pc} — if it is not a full postcode, ask for the rest]"
        return text

    # ------------------------------------------------------ BES-34 verification
    def _pc_context(self) -> bool:
        return bool(self._pc_ctx or self._spell_ctx or self._spell_hold or self._dictation_started_by_prompt)

    async def _whisper_second_pass(self, audio: bytes, chosen: str, pieces: list[str], joined: str) -> str:
        """Run Whisper large-v3-turbo on the joined postcode audio; prefer it if it gives a better postcode."""
        if not audio or os.getenv("WHISPER_PC_ENABLED", "1") == "0":
            return chosen
        try:
            from whisper_pc import transcribe_postcode_sync
            wtxt, wms = await asyncio.wait_for(
                asyncio.to_thread(transcribe_postcode_sync, audio, 16000),
                float(os.getenv("WHISPER_PC_TIMEOUT", "2.0")))
        except asyncio.TimeoutError:
            logger.warning("[WHISPER-PC] timed out; keeping Parakeet transcript")
            return chosen
        except Exception as exc:
            logger.warning(f"[WHISPER-PC] failed: {exc}")
            return chosen
        if not wtxt:
            return chosen
        if self._is_confirmation(wtxt) and not self._is_confirmation(chosen or ""):
            # Parakeet wrote a short "yes" in another script ("Я ж, я ж."); Whisper heard the confirmation.
            logger.info(f"[WHISPER-PC {wms:.0f}ms] {wtxt!r}: confirmation recovered")
            return wtxt
        cw = postcode_candidate(wtxt, context=True)
        cc = postcode_candidate(chosen, context=True) if chosen else ("", "none")
        logger.info(f"[WHISPER-PC {wms:.0f}ms] {wtxt!r} -> {cw[:2]} | parakeet chosen={chosen!r} -> {cc[:2]}")
        if cw[1] == "complete" and cc[1] != "complete":
            return wtxt
        if cw[1] == "complete" and cc[1] == "complete" and cw[0] != cc[0]:
            # both complete: keep Parakeet unless it is not a real postcode (checked later by Postcodes.io)
            self._whisper_alt = wtxt
            return chosen
        if cc[1] != "complete" and cw[1] == "incomplete" and len(cw[0]) > len(cc[0] or ""):
            return wtxt
        if cc[1] == "none" and cw[1] == "complete":
            return wtxt
        return chosen

    def _city_context(self, msgs: list, idx: int, pieces: list[str], joined: str) -> str:
        """City named for THIS postcode: the current turn, else the assistant's latest question.

        Earlier turns mention both pickup and delivery towns ("from Manchester to London"), so using the
        whole history produced false mismatch warnings.
        """
        import postcodes
        cur = " ".join(pieces) + " " + (joined or "")
        if postcodes.cities_mentioned(cur):
            return cur
        return self._last_assistant(msgs, idx)

    async def _verify_annotation(self, annotated: str, history: str = "") -> str:
        """Check a decoded complete postcode against Postcodes.io and rewrite the annotation."""
        m = re.search(r"\[postcode heard: ([A-Z0-9]+ ?[A-Z0-9]*) — complete UK postcode[^\]]*\]", annotated)
        if not m:
            return annotated
        pc = m.group(1).replace(" ", "")
        try:
            import postcodes
            rec = await postcodes.lookup(pc)
        except Exception as exc:
            logger.warning(f"[POSTCODES] verification error: {exc}")
            return annotated
        fmt = pc_format(pc)
        logger.info(f"[POSTCODES] {fmt} -> {rec.get('status')} {rec.get('place', '')} ({rec.get('ms', '-')} ms)")
        if rec.get("status") == "valid":
            note = (f"[postcode heard: {fmt} — verified UK postcode in {rec.get('place')}; read it back clearly, "
                    f"using phonetic words for easily confused letters like B/P/D/T/V/M/N if helpful, and ask to confirm")
            cities = postcodes.cities_mentioned(history)
            mismatch = [c for c in cities if not postcodes.city_matches(c, rec)]
            if mismatch and not any(postcodes.city_matches(c, rec) for c in cities):
                note = note[:-1] + (f". WARNING: the caller mentioned {mismatch[-1].title()} but {fmt} is in "
                                    f"{rec.get('place')} — possible mishearing; do NOT confirm yet, read it back and "
                                    f"ask the caller to re-spell the postcode]")
            else:
                note += "]"
            return annotated[:m.start()] + note + annotated[m.end():]
        if rec.get("status") == "invalid":
            try:
                sugg = await postcodes.suggest(pc)
            except Exception:
                sugg = []
            note = (f"[postcode candidate {fmt} does NOT exist in Royal Mail; do NOT confirm it — ask the caller "
                    f"to repeat/spell the postcode"
                    + (f" (similar real postcodes: {', '.join(sugg)}; never suggest these as heard)" if sugg else "")
                    + "]")
            return annotated[:m.start()] + note + annotated[m.end():]
        return annotated

    async def _release(self, why: str):
        logger.info(f"[DICTATION release-enter:{why}] locked={self._lock.locked()}")
        async with self._lock:
            logger.info(f"[DICTATION release-locked:{why}] holding={self._holding}")
            if not self._holding:
                return
            self._holding = False
            self._cancel_timer()
            held = self._held_frame
            self._held_frame = None
            queued = self._queued
            self._queued = []
            if held is None:
                for fr, dr in queued:
                    await self.push_frame(fr, dr)
                return
            frame, direction = held
            msgs = self._msgs(frame)
            idx, all_pieces = self._trailing_user(msgs)
            s0 = self._dict_suffix_start(all_pieces)
            pieces = all_pieces[s0:]
            idx = idx + s0
            segs = self._store.since(self._dict_start_t - 0.05)
            joined = ""
            if segs:
                try:
                    logger.info(f"[DICTATION join] segs={len(segs)}")
                    audio = join_segments(segs)
                    logger.info(f"[DICTATION joined-bytes] {len(audio)}")
                    if audio:
                        joined = (await asyncio.to_thread(self._transcribe, audio) or "").strip()
                        logger.info(f"[DICTATION retranscribed] {joined!r}")
                except Exception as exc:
                    logger.warning(f"Dictation join transcription failed: {exc}")
            chosen = self._choose(pieces, joined, len(segs))
            audio_for_whisper = b""
            self._whisper_alt = ""
            # Postcode / spelling: prefer whichever transcript decodes to a complete UK postcode.
            try:
                sep_txt = " ".join(x for x in pieces if x).strip()
                cj = postcode_candidate(joined, context=True) if joined else ("", "none")
                cs = postcode_candidate(sep_txt, context=True) if sep_txt else ("", "none")
                cc = postcode_candidate(chosen, context=True) if chosen else ("", "none")
                if cc[1] != "complete":
                    if cj[1] == "complete":
                        chosen = joined
                    elif cs[1] == "complete":
                        chosen = sep_txt
                    elif self._spell_hold and joined and len(cj[0]) > len(cc[0]) and cj[1] == "incomplete":
                        chosen = joined
            except Exception as exc:
                logger.warning(f"Dictation postcode choice failed: {exc}")
            if not chosen and joined:
                chosen = joined
            annotated = self._annotate(chosen)
            hist = self._city_context(msgs, idx, pieces, joined)
            annotated = await self._verify_annotation(annotated, hist)
            # Smart Whisper-PC gating: skip Whisper when Parakeet already produced a verified
            # UK postcode with no city-mismatch warning (saves ~330 ms & avoids MLX_LOCK contention).
            parakeet_verified_ok = ("verified UK postcode" in annotated) and ("WARNING:" not in annotated)
            try:
                sep_all = " ".join(x for x in pieces if x).strip()
                basis = (chosen or "") + " " + sep_all + " " + (joined or "")
                pc_like = (self._spelling_view(chosen or "", True) is not None
                           or self._spelling_view(sep_all, True) is not None
                           or self._spelling_view(joined or "", True) is not None
                           or bool(re.search(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|eleven|zero|oh)\b",
                                             basis, re.I)) and self._pc_context()
                           or self._spell_hold)
                if (not parakeet_verified_ok and segs and self._pc_context() and pc_like
                        and not self._is_confirmation(chosen or sep_all)
                        and not mentions_phone_cue(basis)
                        and not extract_email_candidate(basis, context=getattr(self, "_email_ctx", False))[0]):
                    audio_for_whisper = join_segments(segs)
                    w_chosen = await self._whisper_second_pass(audio_for_whisper, chosen, pieces, joined)
                    if w_chosen != chosen:
                        w_ann = await self._verify_annotation(self._annotate(w_chosen), hist)
                        if ("verified UK postcode" in w_ann and "WARNING:" not in w_ann) or (
                            "verified UK postcode" not in annotated and "[postcode heard" in w_ann
                        ):
                            annotated = w_ann
                            chosen = w_chosen
            except Exception as exc:
                logger.warning(f"[WHISPER-PC] skipped: {exc}")
            alt = getattr(self, "_whisper_alt", "")
            if alt and "does NOT exist" in annotated:
                alt_ann = await self._verify_annotation(self._annotate(alt), hist)
                if "verified UK postcode" in alt_ann:
                    logger.info(f"[WHISPER-PC] using Whisper alternative {alt!r}")
                    annotated = alt_ann
            if "[email heard:" in annotated:
                self._email_ctx = False
            logger.info(
                f"[DICTATION release:{why} pieces={len(pieces)} segs={len(segs)} separate={pieces!r} "
                f"joined={joined!r}] -> {annotated!r}"
            )
            if idx < len(msgs):
                new_msgs = list(msgs[:idx]) + [{"role": "user", "content": annotated}]
                frame.context.set_messages(new_msgs)
            elif joined and len(extract_digits(joined)) >= 5:
                frame.context.set_messages(list(msgs) + [{"role": "user", "content": annotated}])
                logger.info("[DICTATION] appended joined dictation after a non-dictation trailing message")
            self._last_forward_t = time.monotonic()
            await self.push_frame(frame, direction)
            for fr, dr in queued:
                await self.push_frame(fr, dr)

    # -------------------------------------------------------------- frames
    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, (EndFrame, CancelFrame)):
            self._cancel_timer()
            self._holding = False
            self._held_frame = None
            self._queued = []
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, VADUserStartedSpeakingFrame):
            self._user_speaking = True
            self._cancel_timer()
            await self.push_frame(frame, direction)
            return
        if isinstance(frame, VADUserStoppedSpeakingFrame):
            self._user_speaking = False
            await self.push_frame(frame, direction)
            if self._holding and self._held_frame is not None:
                # turn end will deliver a new context frame shortly; keep a safety timer
                pass
            return

        # Track what the bot says so we know when it asked for a number / postcode / email.
        if isinstance(frame, TTSSpeakFrame):
            if mentions_number_intent(frame.text):
                self._asked_for_number = True
            if mentions_spelling_intent(frame.text):
                self._spell_ctx = True
            if mentions_postcode(frame.text):
                self._pc_ctx = True
            if mentions_email_intent(frame.text):
                self._email_ctx = True
        elif isinstance(frame, LLMTextFrame):
            self._bot_parts.append(frame.text)
        elif isinstance(frame, LLMFullResponseEndFrame):
            bot_text = "".join(self._bot_parts)
            self._bot_parts = []
            if bot_text.strip():
                if mentions_email_intent(bot_text):
                    self._email_ctx = True
                elif self._email_ctx and not self._holding and not re.search(
                        r"e-?mail|at\b|dot\b|domain|rest|remaining|missing|spell|confirm", bot_text, re.I):
                    self._email_ctx = False
                if mentions_spelling_intent(bot_text):
                    self._spell_ctx = True
                if mentions_postcode(bot_text):
                    self._pc_ctx = True
                elif self._spell_ctx and not self._holding and not re.search(
                        r"letter|letra|rest|remaining|missing|falta|spell|deletre|postcode|c[oó]digo|go on|character", bot_text, re.I):
                    self._spell_ctx = False
                if mentions_number_intent(bot_text):
                    self._asked_for_number = True
                elif self._asked_for_number and re.search(
                        r"digit|d[ií]git|number|n[uú]mero|rest|remaining|missing|falta|go on|ready|listening|postcode|c[oó]digo",
                        bot_text, re.I):
                    pass
                elif not self._holding and self._asked_for_number and self._user_turns_since_ask >= 1:
                    self._asked_for_number = False

        if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            logger.info(f"[DICTATION ctx] holding={self._holding} speaking={self._user_speaking} held={self._held_frame is not None}")
            msgs = self._msgs(frame)
            idx, all_pieces = self._trailing_user(msgs)
            last_asst = self._last_assistant(msgs, idx)
            s0 = self._dict_suffix_start(all_pieces)
            pieces = all_pieces[s0:] if s0 < len(all_pieces) else all_pieces[-1:]
            if not self._holding and all_pieces and not (
                    is_sequence_like(all_pieces[-1]) or mentions_number_intent(all_pieces[-1])
                    or len(_tokens(all_pieces[-1])) <= 3):
                pieces = all_pieces[-1:]
            asked = self._asked_for_number or mentions_number_intent(last_asst) or self._recent_assistant_asked(msgs, idx)
            if mentions_spelling_intent(last_asst):
                self._spell_ctx = True
            if mentions_postcode(last_asst):
                self._pc_ctx = True
            if mentions_email_intent(last_asst):
                self._email_ctx = True
            if all_pieces and mentions_spelling_intent(" ".join(all_pieces)):
                self._spell_ctx = True
            if all_pieces and mentions_email_intent(" ".join(all_pieces)):
                self._email_ctx = True
            if not pieces:
                # empty-turn recovery or similar
                if self._holding:
                    self._held_frame = (frame, direction)
                    if not self._user_speaking:
                        await self._arm(self._grace)
                    return
                self._last_forward_t = time.monotonic()
                await self.push_frame(frame, direction)
                return

            if self._holding:
                self._held_frame = (frame, direction)
                text = " ".join(pieces)
                d, l, o = sequence_score(pieces[-1])
                if (pieces and len(_tokens(pieces[-1])) >= 5 and not is_sequence_like(pieces[-1])
                        and not self._is_done_phrase(pieces[-1])):
                    # Could be the caller moving on to a normal sentence, or a hallucination on a noisy
                    # digit. Trust the joined audio: only release early if it is not a digit sequence.
                    jt, _dj = await self._joined_digits_now()
                    sv = self._spelling_view(pieces[-1], True)
                    em_v, em_s = extract_email_candidate(pieces[-1], context=self._email_ctx)
                    announcing = self._ends_with_announcement(pieces[-1]) or bool(jt and self._ends_with_announcement(jt))
                    if announcing:
                        logger.info(f"[DICTATION] keeping hold: announcement {pieces[-1]!r} (joined={jt!r})")
                    elif not (jt and is_sequence_like(jt)) and not (self._spell_hold and sv) and em_s == "none":
                        await self._release("caller-moved-on")
                        return
                    logger.info(f"[DICTATION] ignoring sentence-like piece {pieces[-1]!r}; joined audio is digits: {jt!r}")
                elif not pieces and all_pieces and len(_tokens(all_pieces[-1])) >= 5:
                    jt, _dj = await self._joined_digits_now()
                    pc_in_progress = bool(jt and self._spelling_view(jt, True)) or bool(
                        self._spelling_view(all_pieces[-1], True)) or bool(
                        self._spell_hold and jt and postcode_candidate(jt, context=True)[1] != "none")
                    if pc_in_progress:
                        logger.info(f"[DICTATION] keeping hold: postcode/spelling in progress {all_pieces[-1]!r} joined={jt!r}")
                    elif not (jt and is_sequence_like(jt)) and not (
                            self._ends_with_announcement(all_pieces[-1]) or (jt and self._ends_with_announcement(jt))):
                        await self._release("caller-moved-on")
                        return
                logger.info(f"[DICTATION held-ctx] pieces={pieces!r} all={all_pieces!r}")
                if not self._user_speaking:
                    await self._arm(await self._arm_delay_for(pieces))
                return

            hold, why = self._should_hold(pieces, asked)
            logger.info(f"[DICTATION check] pieces={pieces!r} asked={asked} hold={hold} why={why} roles={[self._role(m) for m in msgs][-4:]}")
            if hold:
                self._holding = True
                self._hold_started = time.monotonic()
                self._dictation_started_by_prompt = asked
                segs = self._store.segments
                # dictation audio starts at the first trailing user piece; map by count
                n = max(1, len(pieces))
                if len(segs) >= n:
                    self._dict_start_t = segs[-n].t
                elif segs:
                    self._dict_start_t = segs[0].t
                else:
                    self._dict_start_t = time.monotonic()
                # BES-34: several VAD segments can be merged into ONE context message
                # ("S eight nine one." + "Why?" -> 'S eight nine one. Why?'), so counting pieces
                # dropped the earlier audio. Every segment recorded since the previous user turn
                # was forwarded belongs to this turn.
                earlier = [sg for sg in segs if sg.t >= self._last_forward_t - 0.05]
                # don't cross a long silence (that belongs to an earlier, already answered turn)
                if earlier:
                    k = len(earlier) - 1
                    while k > 0 and earlier[k].t - earlier[k - 1].t <= 6.0:
                        k -= 1
                    earlier = earlier[k:]
                if earlier and earlier[0].t < self._dict_start_t:
                    logger.info(f"[DICTATION] extending joined audio back to turn start: "
                                f"{len(earlier)} segs since last forwarded turn")
                    self._dict_start_t = earlier[0].t
                self._held_frame = (frame, direction)
                self._spell_hold = why in ("postcode-incomplete", "spelling") or bool(
                    self._spell_ctx and self._spelling_view(" ".join(pieces), asked))
                logger.info(f"[DICTATION hold:{why}] {pieces!r} (asked={asked})")
                if not self._user_speaking:
                    await self._arm(await self._arm_delay_for(pieces))
                return

            # Not a dictation in progress: still annotate complete/long numbers, postcodes, or emails for the LLM.
            text = pieces[-1]
            _em_val, _em_st = extract_email_candidate(text, context=self._email_ctx)
            if (is_sequence_like(text) and len(extract_digits(text)) >= 5) or \
                    self._spelling_view(text, asked or self._spell_ctx) is not None or _em_st == "complete":
                self._dictation_started_by_prompt = asked
                ann = self._annotate(text)
                if _em_st == "complete":
                    self._email_ctx = False
                _i, _tp = self._trailing_user(msgs)
                hist = self._city_context(msgs, _i, [text], "")
                ann = await self._verify_annotation(ann, hist + " " + text)
                sv = self._spelling_view(text, True)
                parakeet_verified_ok = ("verified UK postcode" in ann) and ("WARNING:" not in ann)
                if (not parakeet_verified_ok and sv is not None and sv["pc_status"] == "complete"
                        and (asked or self._pc_ctx or self._spell_ctx)
                        and not mentions_phone_cue(text) and not self._is_confirmation(text)):
                    # Smart Whisper second pass: only runs if Postcodes.io didn't cleanly verify Parakeet.
                    segs = [sg for sg in self._store.segments if sg.t >= self._last_forward_t - 0.05]
                    if segs:
                        self._whisper_alt = ""
                        w = await self._whisper_second_pass(join_segments(segs), text, pieces, "")
                        if w != text:
                            ann_w = self._annotate(w)
                            if "[postcode heard:" in ann_w:
                                ann_w = await self._verify_annotation(ann_w, hist + " " + w)
                                if ("verified UK postcode" in ann_w and "WARNING:" not in ann_w) or (
                                    "verified UK postcode" not in ann
                                ):
                                    ann = ann_w
                alt = getattr(self, "_whisper_alt", "")
                if alt and "does NOT exist" in ann:
                    alt_ann = await self._verify_annotation(self._annotate(alt), hist)
                    if "verified UK postcode" in alt_ann:
                        ann = alt_ann
                self._whisper_alt = ""
                if ann != text and isinstance(msgs[-1], dict):
                    msgs[-1]["content"] = ann
                    logger.info(f"[DICTATION annotate] {ann!r}")
            if mentions_number_intent(text):
                self._asked_for_number = True
            self._last_forward_t = time.monotonic()
            await self.push_frame(frame, direction)
            return

        if self._holding and direction == FrameDirection.DOWNSTREAM and not isinstance(frame, SystemFrame):
            self._queued.append((frame, direction))
            return

        await self.push_frame(frame, direction)


def l_has_letter(s: str) -> bool:
    return any(c.isalpha() for c in s)


# ================================================================ spelling / UK postcodes (BES-31)
# Callers spell postcodes, names, emails and references in many ways: NATO words ("Mike", "Bravo",
# Spanish "Alfa", "Noviembre"), Spanish letter names ("eme", "ele", "equis", "uve doble"), everyday
# cues ("M as in Manchester", "L de Lima", "B for Bravo"), "double"/"doble", or plain letters.
# decode_spelling() turns all of these into character runs so the LLM sees "M1 4BT", not
# "Mike one four Bravo Tango".

import unicodedata as _ud


def _fold(s: str) -> str:
    return "".join(c for c in _ud.normalize("NFD", s) if _ud.category(c) != "Mn").lower()


_NATO = {
    "alpha": "A", "alfa": "A", "bravo": "B", "charlie": "C", "charly": "C", "charley": "C", "delta": "D",
    "echo": "E", "eco": "E", "foxtrot": "F", "golf": "G", "hotel": "H", "india": "I",
    "juliet": "J", "juliett": "J", "julieta": "J", "juliette": "J", "kilo": "K", "lima": "L", "mike": "M",
    "maik": "M", "november": "N", "noviembre": "N", "oscar": "O", "papa": "P", "quebec": "Q", "romeo": "R",
    "sierra": "S", "tango": "T", "uniform": "U", "uniforme": "U", "victor": "V", "whiskey": "W",
    "whisky": "W", "yankee": "Y", "yanki": "Y", "yanqui": "Y", "zulu": "Z",
}
# NATO words that are also ordinary words: a lone one ("the hotel in Manchester") is NOT spelling.
_NATO_COMMON = {"hotel", "golf", "india", "mike", "delta", "lima", "papa", "oscar", "echo", "eco", "sierra",
                "tango", "victor", "uniform", "uniforme", "romeo", "november", "noviembre", "alpha", "alfa",
                "charlie", "quebec", "bravo", "kilo", "juliet", "juliett", "whiskey", "whisky", "yankee",
                "zulu", "foxtrot"}

# Spanish letter names (unambiguous ones)
_ES_LETTER = {
    "efe": "F", "hache": "H", "ache": "H", "jota": "J", "ele": "L", "eme": "M", "ene": "N",
    "erre": "R", "uve": "V", "equis": "X", "zeta": "Z", "ka": "K",
}
# Spanish letter names that are also common words (be = be/ve, te = you/tea, de, pe, ce, cu, ge)
_ES_LETTER_COMMON = {"be": "B", "ce": "C", "de": "D", "ge": "G", "pe": "P", "cu": "Q", "te": "T"}

# BES-34: English letter-name words ("why" = Y, "see" = C ...). Never split into letters, and read as
# the letter ONLY inside a postcode/spelling sequence (handled in decode_spelling).
_LETTER_NAME_WORDS = {
    "why": "Y", "wye": "Y", "see": "C", "sea": "C", "bee": "B", "be": "B", "dee": "D", "gee": "G",
    "jay": "J", "kay": "K", "ell": "L", "em": "M", "en": "N", "oh": "O", "owe": "O", "pea": "P",
    "pee": "P", "queue": "Q", "cue": "Q", "are": "R", "ess": "S", "tea": "T", "tee": "T",
    "you": "U", "ewe": "U", "vee": "V", "ex": "X", "zed": "Z", "zee": "Z",
}
# Parakeet sometimes glues a digit and letters together: "Tribl" = "three B L", "tree bl".
_MERGED_NUM = {"tri": "3", "tree": "3", "three": "3", "tu": "2", "two": "2", "too": "2", "for": "4", "fore": "4",
               "four": "4", "fi": "5", "five": "5", "six": "6", "sev": "7", "seven": "7", "ate": "8", "eight": "8",
               "nin": "9", "nine": "9", "one": "1", "won": "1", "oh": "0", "zero": "0"}
_MERGED_OK: set[str] = set()

# English letter sounds Parakeet may write as words
_EN_LETTER_SOUND = {
    "em": "M", "en": "N", "el": "L", "kay": "K", "jay": "J", "cee": "C", "bee": "B", "dee": "D",
    "ef": "F", "eff": "F", "aitch": "H", "haitch": "H", "gee": "G", "ell": "L", "pee": "P", "cue": "Q",
    "tee": "T", "vee": "V", "zed": "Z", "zee": "Z", "wye": "Y", "ex": "X",
}

_FILLER = {
    "and", "then", "the", "my", "is", "it's", "its", "it", "postcode", "post", "code", "zip", "letter",
    "letters", "capital", "please", "uh", "um", "er", "okay", "ok", "so", "well", "yes", "yeah", "that's",
    "thats", "next", "space", "from", "sorry", "again",
    "y", "el", "la", "mi", "es", "codigo", "postal", "letra", "letras", "vale", "eh", "em", "si",
    "despues", "luego", "perdon", "otra", "vez", "mayuscula",
}
_SPELL_INTENT_RE = re.compile(
    r"\b(spell|spelled|spelling|spelt|deletre\w*|letra por letra|letter by letter|"
    r"post\s?codes?|postal|zip\s?code|surname|apellido|last name|your name|nombre|"
    r"e-?mail|correo|reference|referencia)\b",
    re.IGNORECASE,
)
_PC_WORD_RE = re.compile(r"\b(post\s?codes?|postal|zip\s?code)\b", re.IGNORECASE)


def mentions_spelling_intent(text: str) -> bool:
    return bool(_SPELL_INTENT_RE.search(text or ""))


def mentions_postcode(text: str) -> bool:
    return bool(_PC_WORD_RE.search(text or ""))


_SPELL_TOK_RE = re.compile(r"[^\W_]+(?:-[^\W_]+)?", re.IGNORECASE)


_ORDINALS = {
    "first": "1", "second": "2", "third": "3", "fourth": "4", "fifth": "5", "sixth": "6", "seventh": "7",
    "eighth": "8", "ninth": "9", "tenth": "10", "eleventh": "11", "twelfth": "12", "thirteenth": "13",
    "primero": "1", "segundo": "2", "tercero": "3",
}


def _spell_tokens(text: str) -> list[str]:
    text = fix_digit_soundalikes(text or "")
    text = re.sub(r"[’'](s|ll|re|ve|d|m|t)(?![a-z])", "", text, flags=re.IGNORECASE)  # it's -> it
    text = re.sub(r"(?<=\d)\s*-\s*(?=\d)", " ", text)  # Parakeet writes "nine one" as "9-1"
    out: list[str] = []
    raw = [_ORDINALS.get(_fold(t), _fold(t)) for t in _SPELL_TOK_RE.findall(text)]
    # plural NATO words from the transcriber: "hotels" -> "hotel", "leridas" -> "lerida"
    raw = [(t[:-1] if (t.endswith("s") and len(t) > 3 and t not in _NATO and t[:-1] in _NATO) else t) for t in raw]
    # "four" is often heard as "for"/"ford": treat it as 4 when it sits inside a spelled sequence
    for ix, t in enumerate(raw):
        if t in ("for", "ford"):
            pv = raw[ix - 1] if ix else ""
            nx = raw[ix + 1] if ix + 1 < len(raw) else ""
            if _num_word(pv) is not None and (nx in _NATO or len(nx) == 1 or _num_word(nx) is not None):
                if pv or nx:
                    raw[ix] = "four"
    for ix, t in enumerate(raw):
        tl = t
        if t.isalpha() and 2 <= len(t) <= 3 and t not in _FILLER and t not in _NATO and t not in _ES_LETTER:
            prev = raw[ix - 1] if ix else ""
            nxt = raw[ix + 1] if ix + 1 < len(raw) else ""
            if any(c.isdigit() for c in prev + nxt) and t not in _LETTER_NAME_WORDS and t not in _MERGED_OK:
                out.extend(list(t))
                continue
        if not tl.isdigit() and any(c.isdigit() for c in tl) and any(c.isalpha() for c in tl):
            for part in re.findall(r"\d+|[a-z]+", tl):  # m1 -> m 1 ; 4bt -> 4 b t
                if part.isalpha() and len(part) > 1 and part not in _NATO:
                    out.extend(list(part))
                else:
                    out.append(part)
        else:
            out.append(tl)
    return out


def _num_word(t: str) -> str | None:
    if t.isdigit():
        return t
    if t in _EN_TEENS:
        return _EN_TEENS[t]
    if t in _ES_TEENS:
        return _ES_TEENS[t]
    if t in _ES_VEINTI:
        return _ES_VEINTI[t]
    if t in _EN_TENS:
        return f"{_EN_TENS[t]}0"
    if t in _ES_TENS:
        return f"{_ES_TENS[t]}0"
    if t in _EN_UNITS and t not in ("o",):
        return str(_EN_UNITS[t])
    if t in _ES_UNITS:
        return str(_ES_UNITS[t])
    return None


# item kinds: L strong letter, LA ambiguous letter, D digits, S1 single letter char, R repeat,
# CUE, F filler, W word
def _classify_spelling(toks: list[str]) -> list[tuple[str, str, str]]:
    items: list[tuple[str, str, str]] = []
    i, n = 0, len(toks)
    while i < n:
        t = toks[i]
        nx = toks[i + 1] if i + 1 < n else ""
        if t in ("x", "ex") and nx == "ray":
            items.append(("L", "X", t)); i += 2; continue
        if t in ("xray", "x-ray", "exray"):
            items.append(("L", "X", t)); i += 1; continue
        if t == "fox" and nx == "trot":
            items.append(("L", "F", t)); i += 2; continue
        if (t == "uve" and nx == "doble") or (t in ("doble", "double") and nx in ("uve", "u", "v", "ve")) \
                or (t == "double" and nx == "you"):
            items.append(("L", "W", t)); i += 2; continue
        if t in ("i", "y") and nx == "griega":
            items.append(("L", "Y", t)); i += 2; continue
        if t in ("double", "doble", "triple"):
            items.append(("R", "3" if t == "triple" else "2", t)); i += 1; continue
        nw = _num_word(t)
        if nw is not None:
            items.append(("D", nw, t)); i += 1; continue
        if t in _NATO:
            items.append(("LA" if t in _NATO_COMMON else "L", _NATO[t], t)); i += 1; continue
        if t in _ES_LETTER:
            items.append(("L", _ES_LETTER[t], t)); i += 1; continue
        if t == "de":
            pv = items[-1] if items else None
            nx = toks[i + 1] if i + 1 < n else ""
            if nx in _ES_UNITS or nx.isdigit() or nx in _ES_TEENS:
                items.append(("F", t, t))  # "sofa de tres plazas"
            else:
                items.append(("DE", "D", t))
            i += 1; continue
        if t in _ES_LETTER_COMMON:
            items.append(("LA", _ES_LETTER_COMMON[t], t)); i += 1; continue
        if t in _EN_LETTER_SOUND:
            items.append(("LA", _EN_LETTER_SOUND[t], t)); i += 1; continue
        if t in _LETTER_NAME_WORDS and t not in _NATO:
            items.append(("LN", _LETTER_NAME_WORDS[t], t)); i += 1; continue
        if t in ("as", "for", "like"):
            pv = items[-1] if items else None
            if t == "as" or (pv is not None and pv[0] in ("S1", "L", "LA")):
                items.append(("CUE", t, t))
            else:
                items.append(("F" if t == "like" else "W", t, t))
            i += 1; continue
        if t == "in":
            items.append(("IN", t, t)); i += 1; continue
        if t == "como":
            items.append(("CUE", t, t)); i += 1; continue
        if t == "por":
            items.append(("POR", t, t)); i += 1; continue
        if len(t) == 1 and t.isalpha():
            items.append(("S1", t.upper(), t)); i += 1; continue
        if t in _FILLER:
            items.append(("F", t, t)); i += 1; continue
        items.append(("W", t, t)); i += 1
    return items


def _is_spellish(kind: str) -> bool:
    return kind in ("L", "LA", "D", "S1", "R")


_CONVERSATIONAL = {
    "need", "want", "wanted", "have", "has", "move", "moving", "moved", "van", "vans", "sofa", "quote", "price",
    "cost", "much", "how", "pickup", "pick", "delivery", "deliver", "tomorrow", "today", "hello", "hi", "can",
    "could", "would", "going", "book", "booking", "help", "know", "tell", "call", "calling", "house", "flat",
    "boxes", "items", "there", "are", "was", "were", "what", "when", "where", "which", "who", "you", "your",
    "we", "they", "this", "that", "about", "for", "with", "not", "but", "just", "like", "get", "got", "send",
    "necesito", "quiero", "mudanza", "furgoneta", "precio", "cuanto", "cuánto", "hola", "para", "recogida",
    "entrega", "manana", "casa", "tengo", "puede", "puedes", "sofa",
}
_NOT_EXAMPLE = {"postcode", "code", "number", "sorry", "thanks", "thank", "please", "repeat", "again", "correct",
                "right", "yeah", "address", "street", "road", "gracias", "perdon", "repite", "numero",
                "reference", "referencia", "name", "nombre", "surname", "apellido", "email", "correo", "spelling",
                "letter", "letters", "letra", "letras", "first", "last"}


def decode_spelling(text: str, context: bool = False) -> tuple[list[str], dict]:
    """Decode spelling into character runs (split where ordinary words appear).

    context=True when the assistant asked for a postcode / spelling / name, or the caller said
    they would spell. Returns (runs, info).
    """
    items = _classify_spelling(_spell_tokens(text))
    n = len(items)
    info = {"strong": 0, "letters": 0, "digits": 0, "words": 0, "cue": 0, "spell_tokens": 0, "items": n}

    # count strong spelling evidence
    strong_idx = [j for j, (k, v, t) in enumerate(items) if k == "L"]
    amb_idx = [j for j, (k, v, t) in enumerate(items) if k in ("LA", "S1", "D")]
    info["strong"] = len(strong_idx)

    def near_spell(j: int) -> bool:
        for k in (j - 1, j + 1, j - 2, j + 2):
            if 0 <= k < n and k != j:
                kk = items[k][0]
                if kk in ("L", "D", "R", "CUE"):
                    return True
                if kk == "LA" and abs(k - j) == 1:
                    return True
                if kk == "S1" and abs(k - j) == 1 and items[k][2] not in ("a", "i"):
                    return True
                if kk in ("F", "IN") and abs(k - j) == 1:
                    # look one further over a filler
                    k2 = k + (1 if k > j else -1)
                    if 0 <= k2 < n and items[k2][0] in ("L", "D"):
                        return True
        return False

    def _seq_neighbour(j: int) -> bool:
        """A digit / spelled letter / repeat directly beside j (over a filler), i.e. inside a dictated sequence."""
        for step in (-1, 1):
            q = j + step
            if 0 <= q < n and items[q][0] in ("F", "IN") and items[q][2] not in ("yes", "yeah", "okay", "ok"):
                q += step
            if 0 <= q < n:
                kk = items[q][0]
                if kk in ("D", "L", "R", "CUE"):
                    return True
                if kk == "S1" and items[q][2] not in ("a", "i"):
                    return True
                if kk == "LA" and items[q][2] in _EN_LETTER_SOUND and items[q][2] not in ("oh",):
                    return True
        return False

    ln_idx = [j for j, (k, v, t) in enumerate(items) if k == "LN"]
    if ln_idx:
        content_n = sum(1 for (k, v, t) in items if k != "F")
        resolved = []
        for j, (k, v, t) in enumerate(items):
            if k == "LN":
                pure = content_n == len(ln_idx) + sum(1 for x in items if x[0] in ("D", "L", "S1", "LA", "R"))
                has_seq = any(x[0] in ("D", "L", "R") or (x[0] == "S1" and x[2] not in ("a", "i")) for x in items)
                if _seq_neighbour(j) or (context and pure and has_seq and content_n <= 8):
                    k = "L"
                else:
                    k = "W"
            resolved.append((k, v, t))
        items = resolved

    res: list[tuple[str, str, str]] = []
    for j, (k, v, t) in enumerate(items):
        if k == "POR":
            pv = items[j - 1] if j > 0 else None
            k = "CUE" if (context or near_spell(j) or (pv is not None and pv[0] in ("S1", "L", "LA"))) else "F"
        elif k == "DE":
            nx = items[j + 1] if j + 1 < n else None
            pv_i = j - 1
            while pv_i >= 0 and items[pv_i][0] == "F":
                pv_i -= 1
            pv = items[pv_i] if pv_i >= 0 else None
            phrase = pv is not None and pv[2] in ("codigo", "postal", "numero", "postcode", "parte", "lado")
            if nx is not None and (nx[0] == "W" or (nx[0] in ("L", "LA") and nx[2] in _NATO)) and not phrase                     and nx[2] not in ("recogida", "entrega", "origen", "destino", "casa", "mudanza"):
                k = "DE"  # "L de Lima" / "de Madrid": cue + example word
            elif phrase or (nx is not None and nx[2] in ("recogida", "entrega", "origen", "destino", "casa", "mudanza")):
                k = "F"
            elif context or near_spell(j) or info["strong"] >= 1 or (nx is None and j > 0):
                k = "L"   # Spanish letter name D
            else:
                k = "W"
        elif k == "LA" and t == "el" and (
                (j + 1 < n and items[j + 1][2] in ("codigo", "numero", "postcode", "telefono", "movil"))
                or not (near_spell(j) or (context and n <= 4))):
            k = "F"   # Spanish article "el", not the letter L
        elif k == "LA":
            if context or near_spell(j) or info["strong"] >= 1:
                k = "L"
            elif t == "de":
                k = "DE"
            else:
                k = "W"
        elif k == "S1" and t == "i" and context and not near_spell(j):
            k = "W"
        elif k == "S1":
            if t in ("a", "i") and not near_spell(j):
                k = "F"
            elif t in ("y", "e") and not (context or near_spell(j) or info["strong"] >= 1):
                k = "F"
            elif t == "o":
                k = "L" if (context or near_spell(j) or info["strong"] >= 1) else "F"
                v = "O"
            else:
                k = "L"
        res.append((k, v, t))

    # Everyday example words: callers often don't know NATO and clarify letters with ANY
    # clear word, city or month: "March 11 3, Bravo Lima" / "Madrid 11 3, Bolton, Lerida" = M11 3BL.
    # In postcode/spelling context, or when the whole turn is a compact postcode-shaped dictation, an ordinary
    # content word standing in a letter slot is read as its first letter.
    content = [(k, v, t) for (k, v, t) in res if k != "F"]
    has_digit = any(k == "D" for k, v, t in content)
    conversational = any(t in _CONVERSATIONAL for k, v, t in content)
    compact = (has_digit and not conversational and 2 <= len(content) <= 8
               and content[0][0] in ("W", "L", "S1", "LA")
               and all(k in ("W", "L", "S1", "LA", "D", "R") for k, v, t in content))
    # Note: converting ordinary words to initials here turned normal speech into
    # fake letters ("The item is a" -> I, "London is" -> L, "bring the full" -> BF, "Star by ya" -> SBY,
    # "London is Sierra Echo..." -> LSE91YE). Everyday-word initials are now only accepted by
    # example_word_postcode(), and only when they build a COMPLETE, valid UK postcode.
    if False and (context or compact) and not conversational:
        new_res = []
        for j, (k, v, t) in enumerate(res):
            if k == "W" and t.isalpha() and len(t) >= 3 and t not in _CONVERSATIONAL and t not in _NOT_EXAMPLE:
                # only when adjacent (skipping fillers) to digits / letters / other example words
                nb = []
                for step in (-1, 1):
                    q = j + step
                    while 0 <= q < len(res) and res[q][0] == "F":
                        q += step
                    if 0 <= q < len(res):
                        nb.append(res[q])
                if has_digit or context:
                    if any(x[0] in ("D", "L", "S1", "LA", "W") for x in nb) or not nb:
                        k, v = "L", t[0].upper()
                        info["example_words"] = info.get("example_words", 0) + 1
            new_res.append((k, v, t))
        res = new_res

    info["strong"] = sum(1 for (k, v, t) in res if k == "L" and (t in _NATO or t in _ES_LETTER))
    info["nato"] = sum(1 for (k, v, t) in res if k in ("L", "LA", "W") and t in _NATO)

    runs: list[str] = []
    cur: list[str] = []
    last_was_letter = False
    example_idx: set[int] = set()

    def close():
        nonlocal cur, last_was_letter
        if cur:
            runs.append("".join(cur))
        cur = []
        last_was_letter = False

    j = 0
    m = len(res)
    while j < m:
        k, v, t = res[j]
        if k == "CUE" or k == "DE":
            q = j + 1
            if k == "CUE" and v in ("as", "for", "like") and q < m and res[q][0] == "IN":
                q += 1
            if q < m and res[q][0] in ("W", "L", "LA", "DE"):
                example_idx.add(q)
                pj = j - 1
                while pj >= 0 and res[pj][0] in ("F",):
                    pj -= 1
                prev_letter = pj >= 0 and pj not in example_idx and res[pj][0] in ("L", "S1") and not (res[pj][2] in ("a",) )
                if cur and last_was_letter and prev_letter:
                    pass  # "M as in Manchester" / "L de Lima": letter already there
                elif (context or info["strong"] >= 1 or info["cue"] >= 1 or (cur and cur[-1][-1:].isdigit()) or k == "CUE"
                  or (j > 0 and res[j - 1][0] == "L")):
                    w = res[q]
                    init = w[1] if w[0] in ("L", "LA") else w[2][0].upper()
                    cur.append(init)
                    info["letters"] += 1
                    last_was_letter = True
                    info["cue"] += 1
                    j = q + 1
                    continue
                else:
                    close(); info["words"] += 1
                    j = q + 1
                    continue
                info["cue"] += 1
                j = q + 1
                continue
            if t == "de" and (context or cur):
                cur.append("D"); info["letters"] += 1; last_was_letter = True
            elif k == "DE":
                close()
            j += 1
            continue
        if k == "IN":
            j += 1
            continue
        if k == "R":
            if j + 1 < m and res[j + 1][0] in ("L", "D"):
                cur.append(res[j + 1][1] * int(v))
                last_was_letter = res[j + 1][0] == "L"
                j += 2
                continue
            j += 1
            continue
        if k == "L":
            cur.append(v); info["letters"] += 1; info["spell_tokens"] += 1
            last_was_letter = True
            j += 1
            continue
        if k == "D":
            cur.append(v); info["digits"] += len(v); info["spell_tokens"] += 1
            last_was_letter = False
            j += 1
            continue
        if k == "F":
            j += 1
            continue
        # W: ordinary word. Short letter clusters like 'bt' inside spelling become letters.
        if (2 <= len(t) <= 3 and t.isalpha() and cur and (context or info["strong"] >= 1)
                and not any(ch in "aeiou" for ch in t)):
            cur.extend(list(t.upper())); info["letters"] += len(t)
            last_was_letter = True
            j += 1
            continue
        close()
        info["words"] += 1
        j += 1
    close()
    return runs, info


# ---- UK postcode format ----
_OUT_RE = re.compile(r"^[A-Z]{1,2}[0-9][A-Z0-9]?$")
UK_PC_FULL_RE = re.compile(r"^[A-Z]{1,2}[0-9][A-Z0-9]?[0-9][A-Z]{2}$")

# The 124 Royal Mail postcode areas. Single-letter areas are only B, E, G, L, M, N, S, W.
UK_PC_AREAS = frozenset("""AB AL B BA BB BD BH BL BN BR BS BT CA CB CF CH CM CO CR CT CV CW DA DD DE DG DH DL DN DT DY
E EC EH EN EX FK FY G GL GU GY HA HD HG HP HR HS HU HX IG IM IP IV JE KA KT KW KY L LA LD LE LL LN LS LU M ME MK ML
N NE NG NN NP NR NW OL OX PA PE PH PL PO PR RG RH RM S SA SE SG SK SL SM SN SO SP SR SS ST SW SY TA TD TF TN TQ TR
TS TW UB W WA WC WD WF WN WR WS WV YO ZE""".split())
_INWARD_BAD = set("CIKMOV")


def pc_area(s: str) -> str:
    m = re.match(r"^[A-Z]{1,2}", (s or "").upper())
    return m.group(0) if m else ""


def valid_pc_area(s: str) -> bool:
    return pc_area(s) in UK_PC_AREAS


def valid_pc_complete(s: str) -> bool:
    s = (s or "").upper()
    if not UK_PC_FULL_RE.match(s) or not valid_pc_area(s):
        return False
    return not (set(s[-2:]) & _INWARD_BAD)


def valid_pc_partial(s: str) -> bool:
    """A believable *incomplete* UK postcode: valid area letters followed by at least one digit."""
    s = (s or "").upper()
    if not s or not valid_pc_area(s) or not any(c.isdigit() for c in s) or len(s) > 6:
        return False
    a = pc_area(s)
    rest = s[len(a):]
    return bool(re.fullmatch(r"[0-9][A-Z0-9]?[0-9]?[A-Z]?", rest))


def pc_format(s: str) -> str:
    s = s.upper()
    return f"{s[:-3]} {s[-3:]}" if len(s) > 3 else s


def uk_postcode_status(s: str) -> str:
    """'complete' | 'incomplete' | 'none' for a decoded character run."""
    s = (s or "").upper()
    if not s or not s[0].isalpha() or len(s) > 7:
        return "none"
    if UK_PC_FULL_RE.match(s):
        return "complete" if valid_pc_complete(s) else "none"
    if not valid_pc_area(s):
        return "none"
    if re.fullmatch(r"[A-Z]{1,2}[0-9]?", s):
        return "incomplete"
    for outlen in (2, 3, 4):
        outw, rest = s[:outlen], s[outlen:]
        if _OUT_RE.match(outw) and re.fullmatch(r"[0-9]?[A-Z]{0,2}", rest) and len(rest) < 3:
            if not rest and len(s) <= 4:
                return "incomplete"
            if rest:
                return "incomplete"
    return "none"


def pc_partial_format(s: str) -> str:
    s = s.upper()
    for outlen in (2, 3, 4):
        outw, rest = s[:outlen], s[outlen:]
        if rest and _OUT_RE.match(outw) and re.fullmatch(r"[0-9][A-Z]{0,2}", rest):
            return f"{outw} {rest}"
    return s


_PHONE_CUE_RE = re.compile(
    r"\b(phone|mobile|telephone|cell|landline|call me (on|at)|contact number|"
    r"tel[e\u00e9]fono|m[o\u00f3]vil|celular|ll[a\u00e1]mame)\b|\b(my|mi) n[u\u00fa]mero\b|\bmy number\b",
    re.IGNORECASE)


def mentions_phone_cue(text: str) -> bool:
    return bool(_PHONE_CUE_RE.search(text or ""))


# Framing before the payload: "the postcode in London is ...", "London is ...", "pickup is ...", "from ..."
_FRAME_RE = re.compile(
    r"^.*\b(is|es|from|de|to|a|:|postcode|c[o\u00f3]digo)\b[\s,:.]*(?=\S)", re.IGNORECASE | re.DOTALL)


def _payload_after_frame(text: str) -> str:
    t = (text or "").strip()
    m = None
    for m2 in re.finditer(r"\b(is|es|from|pickup is|delivery is)\b|:", t, re.IGNORECASE):
        m = m2
    if not m:
        return ""
    rest = t[m.end():].strip(" ,.:")
    return rest if rest and rest != t else ""


def _pc_scan(text: str, context: bool) -> tuple[str, str, dict]:
    runs, info = decode_spelling(text, context=context)
    best = ("", "none")
    for run in runs:
        st = uk_postcode_status(run)
        if st == "complete":
            return run, st, info
        if st == "incomplete" and len(run) > len(best[0]):
            best = (run, st)
    return best[0], best[1], info


_EX_SKIP = set(_FILLER) | {"in", "at", "of", "for", "por", "pickup", "delivery", "address",
                           "item", "items", "sofa", "please", "let", "me", "bring", "full", "mm", "ah", "oh,",
                           "number", "phone", "okay", "yes", "no", "gracias", "thanks"}


def example_word_postcode(text: str) -> str:
    """Everyday-word spelling ("March 11 3, Bravo Lima", "Madrid 11 3 Bolton Lerida", "Manchester 11 3 B L").

    Returns a COMPLETE valid UK postcode built by reading ordinary words as their first letter, or "".
    Only complete, valid postcodes are accepted, so normal sentences can never produce a hint here.
    """
    toks = _spell_tokens(text)
    if not toks or len(toks) > 16:
        return ""
    items = _classify_spelling(toks)
    seq: list[tuple[str, bool]] = []  # (chars, from_example_word)
    for k, v, t in items:
        if t.isdigit() or k == "D":
            seq.append((v if k == "D" else t, False)); continue
        if k in ("L",) or t in _NATO or t in _ES_LETTER:
            seq.append((v, False)); continue
        if len(t) == 1 and t.isalpha():
            seq.append(("O" if t == "o" else t.upper(), False)); continue
        if k == "LA" and (t in _EN_LETTER_SOUND or t in _ES_LETTER_COMMON) and t not in ("de", "el", "en", "te", "be"):
            seq.append((v, False)); continue
        if t in _EX_SKIP or k in ("F", "IN", "CUE", "DE", "POR", "R"):
            if t in ("double", "doble") :
                seq.append(("", False))
            continue
        if t.isalpha() and len(t) >= 2 and t not in _NOT_EXAMPLE:
            if 2 <= len(t) <= 3 and not any(ch in "aeiou" for ch in t):
                seq.append((t.upper(), False))  # 'bl', 'bt'
            else:
                seq.append((_fold(t)[0].upper(), True))
            continue
    # join and scan windows
    n = len(seq)
    for i in range(n):
        acc = ""
        used_example = False
        for j in range(i, n):
            acc += seq[j][0]
            used_example = used_example or seq[j][1]
            if len(acc) > 7:
                break
            if used_example and valid_pc_complete(acc):
                return acc
    return ""


def _merged_splits(tok: str) -> list[str]:
    """'tribl' -> '3BL', 'treebl' -> '3BL', 'triplebl' -> '3BL'. Empty if not a merged digit+letters word."""
    t = _fold(tok)
    if not t.isalpha() or len(t) < 4:
        return []
    outs = []
    if t.startswith("triple") and len(t) > 6:
        rest = t[6:]
        if rest.isalpha() and len(rest) <= 3:
            outs.append("3" + rest.upper())
    for pre, dg in _MERGED_NUM.items():
        if t.startswith(pre) and len(t) > len(pre):
            rest = t[len(pre):]
            if rest.isalpha() and 1 <= len(rest) <= 3 and not any(ch in "aeiou" for ch in rest):
                outs.append(dg + rest.upper())
    return outs


def merged_word_postcode(text: str) -> str:
    """Try splitting merged mishearings ('M eleven Tribl') into digit+letters; accept ONLY a complete valid UK postcode."""
    if mentions_phone_cue(text) and not mentions_postcode(text):
        return ""
    toks = _spell_tokens(text)
    if not toks or len(toks) > 16:
        return ""
    triple_bl = any(toks[i] == "triple" and i + 1 < len(toks) and toks[i + 1].isalpha()
                    and 1 <= len(toks[i + 1]) <= 3 and toks[i + 1] not in _NATO
                    and not any(ch in "aeiou" for ch in toks[i + 1]) for i in range(len(toks)))
    if not triple_bl and not any(_merged_splits(t) for t in toks):
        return ""
    items = _classify_spelling(toks)
    seq: list[list[str]] = [[]]
    prev_triple = False
    for k, v, t in items:
        opts: list[str] = []
        ms = _merged_splits(t)
        if prev_triple and t.isalpha() and 1 <= len(t) <= 3 and t not in _NATO and not any(ch in "aeiou" for ch in t):
            ms = ms + ["3" + t.upper()]
        prev_triple = (t == "triple")
        if t.isdigit() or k == "D":
            opts = [v if k == "D" else t]
        elif k in ("L", "LN") or t in _NATO or t in _ES_LETTER:
            opts = [v]
        elif len(t) == 1 and t.isalpha():
            opts = ["O" if t == "o" else t.upper()]
        elif k == "LA" and (t in _EN_LETTER_SOUND or t in _ES_LETTER_COMMON):
            opts = [v]
        elif t in _EX_SKIP or k in ("F", "IN", "CUE", "DE", "POR", "R"):
            opts = [""]
        elif t.isalpha() and len(t) >= 2 and t not in _NOT_EXAMPLE:
            if 2 <= len(t) <= 3 and not any(ch in "aeiou" for ch in t):
                opts = [t.upper()]
            else:
                opts = [_fold(t)[0].upper()]
        else:
            opts = [""]
        if ms:
            opts = ms + opts
        seq = [a + [o] for a in seq for o in opts][:64]
    merged_opts = {m for t in toks for m in _merged_splits(t)}
    if triple_bl:
        merged_opts |= {"3" + toks[i + 1].upper() for i in range(len(toks) - 1) if toks[i] == "triple"}
    for parts in seq:
        n = len(parts)
        for i in range(n):
            acc = ""
            used = False
            for j in range(i, n):
                acc += parts[j]
                used = used or parts[j] in merged_opts
                if len(acc) > 7:
                    break
                if used and valid_pc_complete(acc):
                    return acc
    return ""


def postcode_candidate(text: str, context: bool = False) -> tuple[str, str, dict]:
    if mentions_phone_cue(text) and not mentions_postcode(text):
        _, info = decode_spelling(text, context=context)
        return "", "none", info
    pc, st, info = _pc_scan(text, context)
    if st == "complete":
        # BES-34: "triple bl" is read by the scan as a repeat/letters (M11BL); the merged reading M11 3BL wins.
        mg = merged_word_postcode(text)
        if mg and mg != pc:
            return mg, "complete", info
        return pc, st, info
    # framing: "London is Sierra Echo nine one Yankee Echo" / "The postcode in London is ..."
    payload = _payload_after_frame(text)
    if payload:
        pc2, st2, info2 = _pc_scan(payload, context)
        if st2 == "complete":
            return pc2, st2, info2
        if st2 == "incomplete" and (st != "incomplete" or len(pc2) > len(pc)):
            pc, st, info = pc2, st2, info2
    mg = merged_word_postcode(payload or text) or (merged_word_postcode(text) if payload else "")
    if mg:
        return mg, "complete", info
    ex = example_word_postcode(payload or text) or (example_word_postcode(text) if payload else "")
    if ex:
        return ex, "complete", info
    if st == "incomplete" and not valid_pc_partial(pc):
        return "", "none", info
    return pc, st, info


def spelling_evidence(text: str, context: bool = False) -> tuple[bool, list[str], dict]:
    """True if the text is a phonetic / letter-by-letter spelling (not ordinary speech)."""
    runs, info = decode_spelling(text, context=context)
    seq = info["letters"]
    if info["strong"] >= 2 and info["words"] <= 2:
        return True, runs, info
    spelled = info["letters"] + info["digits"]
    content = spelled + info["words"]
    if content and spelled / content < 0.6:
        return False, runs, info
    if info["cue"] >= 1 and info["letters"] >= 1 and info["words"] <= 1 and spelled >= info["words"]:
        return True, runs, info
    if context and spelled >= 2 and info["words"] <= 2 and spelled > info["words"]:
        return True, runs, info
    if context and info["strong"] >= 1 and info["words"] <= 2 and spelled >= info["words"]:
        return True, runs, info
    # letter-by-letter: "D L N H" / "M 1 4 B T"
    if info["letters"] >= 3 and info["words"] == 0 and info["strong"] == 0 and len("".join(runs)) >= 3:
        toks = _spell_tokens(text)
        singles = sum(1 for t in toks if len(t) == 1 and t.isalpha())
        if singles >= 3:
            return True, runs, info
    return False, runs, info
