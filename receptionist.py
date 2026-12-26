"""Female British receptionist switchboard (ZONOS3-Mini 'imogen') for MLX Voice Desk."""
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
RECEPTIONIST_VOICE = os.getenv("RECEPTIONIST_VOICE", "imogen")

ALLOWED_CLIPS = frozenset({"welcome.wav", "transfer_alex.wav", "transfer_sam.wav"})


def get_clips() -> dict[str, str]:
    company = brand_config.get_company_name()
    sales_name = brand_config.get_sales_agent_name()
    support_name = brand_config.get_support_agent_name()
    support_role = brand_config.get_support_agent_role()
    return {
        "welcome.wav": (
            f"Welcome to {company}. How can I direct your call today? "
            "For sales, quotes, or customer enquiries, say sales or press 1. "
            f"For {support_role.lower()}, say driver or press 2."
        ),
        "transfer_alex.wav": f"Thank you. Putting you through to {sales_name} now.",
        "transfer_sam.wav": f"Thank you. Putting you through to {support_name} in {support_role} now.",
    }


CLIPS: dict[str, str] = get_clips()

_DRIVER_ROUTE_RE = re.compile(
    r"\b(driver|drivers|courier|couriers|driver support|driving|onboarding|"
    r"payout|payouts|documents|insurance|van driver|support|sam|partner)\b",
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


def _render_clip_wav(text: str, out_path: Path, model_id: str | None = None) -> float:
    from services import DEFAULT_ZONOS_MODEL, MLX_LOCK, load_zonos_model

    model = load_zonos_model(model_id or os.getenv("ZONOS_MODEL", DEFAULT_ZONOS_MODEL))
    t0 = time.perf_counter()
    chunks: list[np.ndarray] = []
    sr = 44100
    with MLX_LOCK:
        for res in model.generate(
            text=text,
            voice=RECEPTIONIST_VOICE,
            lang_code="en",
            stream=False,
            temperature=0.72,
            top_p=0.72,
            top_k=80,
            repetition_penalty=2.4,
            speaker_cfg_scale=1.15,
            speed=1.0,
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
    return (time.perf_counter() - t0) * 1000.0


def ensure_receptionist_audio(force: bool = False) -> list[str]:
    """Ensure all female receptionist prompt WAV files exist in audio_prompts/."""
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    for filename, text in get_clips().items():
        path = AUDIO_DIR / filename
        if not force and path.exists() and path.stat().st_size > 1000:
            continue
        ms = _render_clip_wav(text, path)
        logger.info(f"[RECEPTIONIST] rendered {filename} ({path.stat().st_size} bytes) in {ms:.0f} ms")
        generated.append(filename)
    if not generated:
        logger.info("[RECEPTIONIST] all prompt WAV clips already present")
    return generated
