"""Whisper large-v3-turbo (MLX) second pass for UK postcode turns only.

Parakeet stays the primary STT for every turn. When a postcode-context turn is released,
dictation.py runs this model on the joined audio of the turn with a UK postcode prompt and
prefers its reading when it decodes to a better postcode.

MLX is used (not transformers/torch MPS): in live telephony tests, torch MPS generate()
could stall on GPU contention with MLX Parakeet/ZONOS, while MLX Whisper runs in ~300 ms
on the same MLX runtime and lock as Parakeet.
"""
from __future__ import annotations

import os
import threading
import time

import numpy as np
from loguru import logger

MODEL_ID = os.getenv("WHISPER_PC_MODEL", "mlx-community/whisper-large-v3-turbo")
POSTCODE_PROMPT = (
    "UK postcode spelling: M11 3BL, SE9 1YE, SW1A 1AA, E1 6AN, N1 9GU, B1 1AA, L1 8JQ, W1A 1AA. "
    "Letters A B C D E F G H I J K L M N O P Q R S T U V W X Y Z, digits 0 1 2 3 4 5 6 7 8 9."
)

_loaded = False
_lock = threading.Lock()
_load_error: str | None = None
ENABLED = os.getenv("WHISPER_PC_ENABLED", "1") != "0"


def _mlx_lock():
    try:
        from services import MLX_LOCK
        return MLX_LOCK
    except Exception:
        return _lock


def _is_hallucination_loop(text: str) -> bool:
    """Detect degenerate Whisper repetition loops (e.g. 'T E F G H A N G ' * 20)."""
    toks = [t.upper() for t in (text or "").split() if t.strip()]
    n = len(toks)
    if n < 12:
        return False
    if n >= 16 and (len(set(toks)) / n) < 0.25:
        return True
    for pat_len in range(1, 7):
        if n < pat_len * 4:
            continue
        for start in range(0, n - pat_len * 4 + 1):
            pat = toks[start : start + pat_len]
            reps = 1
            pos = start + pat_len
            while pos + pat_len <= n and toks[pos : pos + pat_len] == pat:
                reps += 1
                pos += pat_len
            if reps >= 4:
                return True
    return False


def _run(samples: np.ndarray) -> str:
    import mlx_whisper
    r = mlx_whisper.transcribe(
        samples,
        path_or_hf_repo=MODEL_ID,
        language="en",
        initial_prompt=POSTCODE_PROMPT,
        temperature=0.0,
        compression_ratio_threshold=2.0,
        no_speech_threshold=0.6,
        condition_on_previous_text=False,
        verbose=None,
    )
    text = (r.get("text") or "").strip()
    if text and _is_hallucination_loop(text):
        logger.debug(f"[WHISPER-PC] discarded repetition hallucination loop ({len(text)} chars)")
        return ""
    return text


def load_whisper_pc() -> bool:
    global _loaded, _load_error
    if not ENABLED:
        return False
    if _loaded:
        return True
    with _lock:
        if _loaded:
            return True
        try:
            t0 = time.perf_counter()
            with _mlx_lock():
                _run(np.zeros(16000 * 2, dtype=np.float32))
                _run(np.random.default_rng(0).normal(0, 0.01, 16000 * 3).astype(np.float32))
            _loaded = True
            logger.info(f"Whisper postcode second-pass {MODEL_ID} (MLX) loaded and warmed in "
                        f"{(time.perf_counter() - t0) * 1000:.0f} ms")
            return True
        except Exception as exc:
            _load_error = str(exc)
            logger.error(f"Whisper postcode model failed to load: {exc}")
            return False


def status() -> dict:
    return {"enabled": ENABLED, "loaded": _loaded, "backend": "mlx", "error": _load_error, "model": MODEL_ID}


def transcribe_postcode_sync(pcm16_bytes: bytes, sample_rate: int = 16000, prompt: bool = True) -> tuple[str, float]:
    if not pcm16_bytes or not load_whisper_pc():
        return "", 0.0
    samples = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if sample_rate != 16000:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(16000, sample_rate)
        samples = resample_poly(samples, 16000 // g, sample_rate // g).astype(np.float32)
    max_samples = 16000 * 6
    if samples.size > max_samples:
        samples = samples[-max_samples:]
    t0 = time.perf_counter()
    with _mlx_lock():
        text = _run(samples)
    return text, (time.perf_counter() - t0) * 1000.0
