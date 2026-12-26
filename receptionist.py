"""Female British receptionist switchboard (Kokoro 'bf_alice' or ZONOS3-Mini) for MLX Voice Desk."""
from __future__ import annotations

import os
import re
import time
import wave
from math import gcd
from pathlib import Path

import numpy as np
from loguru import logger
from scipy.signal import resample_poly

import brand_config

BASE_DIR = Path(__file__).resolve().parent
AUDIO_DIR = BASE_DIR / "audio_prompts"
RECEPTIONIST_ENGINE = os.getenv("RECEPTIONIST_ENGINE", "kokoro").strip().lower()
RECEPTIONIST_VOICE = os.getenv("RECEPTIONIST_VOICE", "bf_alice").strip()

ALLOWED_CLIPS = frozenset({"welcome.wav", "transfer_alex.wav", "transfer_sam.wav"})


def get_default_clips() -> dict[str, str]:
    company = brand_config.get_company_name()
    sales_name = brand_config.get_sales_agent_name()
    support_name = brand_config.get_support_agent_name()
    support_role = brand_config.get_support_agent_role()
    return {
        "welcome.wav": (
            f"Welcome to {company}. How can I direct your call today? "
            "For sales or customer enquiries, say sales or press 1. "
            f"For {support_role.lower()}, say driver or press 2."
        ),
        "transfer_alex.wav": f"Thank you. Putting you through to {sales_name} now.",
        "transfer_sam.wav": f"Thank you. Putting you through to {support_name} in {support_role} now.",
    }


def get_clips(settings: dict[str, str] | None = None) -> dict[str, str]:
    defaults = get_default_clips()
    if not settings:
        return defaults
    overrides = {
        "welcome.wav": (settings.get("receptionist_welcome_text") or "").strip(),
        "transfer_alex.wav": (settings.get("receptionist_transfer_alex_text") or "").strip(),
        "transfer_sam.wav": (settings.get("receptionist_transfer_sam_text") or "").strip(),
    }
    return {k: (overrides[k] or v) for k, v in defaults.items()}


CLIPS: dict[str, str] = get_default_clips()

_DRIVER_ROUTE_RE = re.compile(
    r"\b(driver|drivers|drive|courier|couriers|driver support|driving|onboarding|"
    r"payout|payouts|documents|insurance|van driver|support|sam|partner|two|2)\b",
    re.IGNORECASE,
)


def classify_switchboard_route(speech: str = "", digits: str = "") -> str:
    """Route switchboard caller to 'sam' (Driver Support) or 'alex' (Sales/Customers)."""
    d = (digits or "").strip()
    if "2" in d:
        return "sam"
    if "1" in d:
        return "alex"
    support_name = brand_config.get_support_agent_name().lower()
    low = (speech or "").lower()
    if _DRIVER_ROUTE_RE.search(low) or (support_name and re.search(rf"\b{re.escape(support_name)}\b", low)):
        return "sam"
    return "alex"


def _render_clip_wav(
    text: str,
    out_path: Path,
    *,
    engine: str | None = None,
    voice: str | None = None,
    speed: float | None = None,
    model_id: str | None = None,
) -> float:
    from services import (
        DEFAULT_ZONOS_MODEL,
        MLX_LOCK,
        load_zonos_model,
        synthesize_kokoro_sync,
    )

    eng = (engine or RECEPTIONIST_ENGINE or "kokoro").strip().lower()
    vox = (voice or RECEPTIONIST_VOICE or "bf_alice").strip()
    spd = float(speed if speed is not None else 0.98)

    if eng == "kokoro":
        pcm_raw, sr, ms = synthesize_kokoro_sync(
            text=text,
            voice=vox,
            lang_code="b",
            speed=spd,
            fallback_voice="bf_alice",
        )
        if not pcm_raw:
            raise RuntimeError(f"Kokoro produced empty audio for {out_path.name}")
        full = np.frombuffer(pcm_raw, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        model = load_zonos_model(model_id or os.getenv("ZONOS_MODEL", DEFAULT_ZONOS_MODEL))
        t0 = time.perf_counter()
        chunks: list[np.ndarray] = []
        sr = 44100
        with MLX_LOCK:
            for res in model.generate(
                text=text,
                voice=vox,
                lang_code="en",
                stream=False,
                temperature=0.72,
                top_p=0.72,
                top_k=80,
                repetition_penalty=1.85,
                speaker_cfg_scale=1.15,
                speed=spd,
            ):
                arr = np.asarray(res.audio, dtype=np.float32).reshape(-1)
                if arr.size:
                    chunks.append(arr)
                    sr = int(getattr(res, "sample_rate", sr) or sr)
        if not chunks:
            raise RuntimeError(f"ZONOS3 produced empty audio for {out_path.name}")
        full = np.concatenate(chunks)
        nz = np.flatnonzero(np.abs(full) > 0.004)
        if nz.size:
            s0 = max(0, int(nz[0]) - int(sr * 0.04))
            s1 = min(full.size, int(nz[-1]) + int(sr * 0.12))
            full = full[s0:s1]
        ms = (time.perf_counter() - t0) * 1000.0

    target_sr = 16000
    if sr != target_sr:
        g = gcd(target_sr, sr)
        full = resample_poly(full, target_sr // g, sr // g).astype(np.float32)

    pcm16 = (np.clip(full, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    tmp_path = out_path.with_suffix(".wav.tmp")
    with wave.open(str(tmp_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(target_sr)
        wf.writeframes(pcm16)
    tmp_path.replace(out_path)
    return ms


def ensure_receptionist_audio(force: bool = False, settings: dict[str, str] | None = None) -> list[str]:
    """Ensure all female receptionist prompt WAV files exist in audio_prompts/."""
    import voice_config

    cfg = settings if settings is not None else voice_config.get_voice_settings()
    engine = (cfg.get("receptionist_engine") or RECEPTIONIST_ENGINE).strip().lower()
    voice = (cfg.get("receptionist_voice") or RECEPTIONIST_VOICE).strip()
    try:
        speed = float(cfg.get("receptionist_speed") or 0.98)
    except (TypeError, ValueError):
        speed = 0.98

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    for filename, text in get_clips(cfg).items():
        path = AUDIO_DIR / filename
        if not force and path.exists() and path.stat().st_size > 1000:
            continue
        ms = _render_clip_wav(text, path, engine=engine, voice=voice, speed=speed)
        logger.info(
            f"[RECEPTIONIST] rendered {filename} ({path.stat().st_size} bytes, {engine}/{voice}) in {ms:.0f} ms"
        )
        generated.append(filename)
    if not generated:
        logger.info("[RECEPTIONIST] all prompt WAV clips already present")
    return generated
