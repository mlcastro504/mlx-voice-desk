"""Strict-allowlist live voice & audio configuration stored in SQLite settings."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

TTS_ENGINES: tuple[str, ...] = ("zonos3", "kokoro")

ZONOS_VOICES: tuple[str, ...] = (
    "rupert",
    "jett",
    "wyatt",
    "thaddeus",
    "cillian",
    "imogen",
    "savannah",
)

KOKORO_VOICES: tuple[str, ...] = (
    "bf_alice",
    "bf_emma",
    "bf_isabella",
    "bf_lily",
    "bm_daniel",
    "bm_george",
    "bm_fable",
    "bm_lewis",
)

CATALOG: dict[str, list[dict[str, str]]] = {
    "engines": [
        {"id": "zonos3", "label": "ZONOS3-Mini (44.1 kHz, voz humana expresiva)"},
        {"id": "kokoro", "label": "Kokoro-82M (24 kHz, ultraligero)"},
    ],
    "zonos_voices": [
        {"id": "rupert", "label": "Rupert — Británico masculino natural (recomendado)"},
        {"id": "jett", "label": "Jett — Enérgico / neutro-US masculino"},
        {"id": "wyatt", "label": "Wyatt — Cálido y pausado masculino"},
        {"id": "thaddeus", "label": "Thaddeus — Grave y resonante estilo locutor"},
        {"id": "cillian", "label": "Cillian — Irlandés masculino"},
        {"id": "imogen", "label": "Imogen — Británica femenina"},
        {"id": "savannah", "label": "Savannah — Femenina expresiva"},
    ],
    "kokoro_voices": [
        {"id": "bf_alice", "label": "Alice — Británica femenina (centralita recomendada)"},
        {"id": "bf_emma", "label": "Emma — Británica femenina"},
        {"id": "bf_isabella", "label": "Isabella — Británica femenina"},
        {"id": "bf_lily", "label": "Lily — Británica femenina"},
        {"id": "bm_daniel", "label": "Daniel — Británico masculino"},
        {"id": "bm_george", "label": "George — Británico masculino"},
        {"id": "bm_fable", "label": "Fable — Británico masculino"},
        {"id": "bm_lewis", "label": "Lewis — Británico masculino"},
    ],
}

VOICE_DEFAULTS: dict[str, str] = {
    "voice_alex_engine": "zonos3",
    "voice_alex_voice": "rupert",
    "voice_alex_speed": "1.00",
    "voice_alex_temperature": "0.78",
    "voice_alex_top_p": "0.72",
    "voice_sam_engine": "zonos3",
    "voice_sam_voice": "rupert",
    "voice_sam_speed": "0.95",
    "voice_sam_temperature": "0.82",
    "voice_sam_top_p": "0.76",
    "receptionist_engine": "kokoro",
    "receptionist_voice": "bf_alice",
    "receptionist_speed": "0.98",
    "receptionist_welcome_text": "",
    "receptionist_transfer_alex_text": "",
    "receptionist_transfer_sam_text": "",
    "zonos_repetition_penalty": "1.85",
    "incoming_prewarm_enabled": "1",
    "smart_turn_stop_secs": "0.85",
    "noise_gate_rms_threshold": "0.015",
    "noise_gate_wet": "0.80",
}

_FLOAT_RANGES: dict[str, tuple[float, float, int]] = {
    "voice_alex_speed": (0.80, 1.20, 2),
    "voice_alex_temperature": (0.50, 1.05, 2),
    "voice_alex_top_p": (0.50, 0.95, 2),
    "voice_sam_speed": (0.80, 1.20, 2),
    "voice_sam_temperature": (0.50, 1.05, 2),
    "voice_sam_top_p": (0.50, 0.95, 2),
    "receptionist_speed": (0.80, 1.20, 2),
    "zonos_repetition_penalty": (1.20, 2.60, 2),
    "smart_turn_stop_secs": (0.40, 2.00, 2),
    "noise_gate_rms_threshold": (0.004, 0.040, 3),
    "noise_gate_wet": (0.00, 1.00, 2),
}

_ENGINE_VOICE_PAIRS: tuple[tuple[str, str], ...] = (
    ("voice_alex_engine", "voice_alex_voice"),
    ("voice_sam_engine", "voice_sam_voice"),
    ("receptionist_engine", "receptionist_voice"),
)

_TEXT_KEYS: tuple[str, ...] = (
    "receptionist_welcome_text",
    "receptionist_transfer_alex_text",
    "receptionist_transfer_sam_text",
)

_BOOL_KEYS: tuple[str, ...] = ("incoming_prewarm_enabled",)

_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")


def valid_voices_for_engine(engine: str) -> tuple[str, ...]:
    eng = str(engine or "").strip().lower()
    if eng == "zonos3":
        return ZONOS_VOICES
    if eng == "kokoro":
        return KOKORO_VOICES
    raise ValueError(f"Unsupported TTS engine: {engine!r}")


def _clamp_float(key: str, raw: Any, lo: float, hi: float, decimals: int) -> str:
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid numeric value for {key}: {raw!r}") from exc
    if val != val:  # NaN check
        raise ValueError(f"Invalid numeric value for {key}: {raw!r}")
    clamped = max(lo, min(hi, val))
    return f"{clamped:.{decimals}f}"


def sanitize_text(raw: Any, max_len: int = 400) -> str:
    cleaned = _CTRL_CHARS_RE.sub(" ", str(raw or "")).strip()
    return cleaned[:max_len]


def _normalize_bool(raw: Any) -> str:
    if isinstance(raw, bool):
        return "1" if raw else "0"
    s = str(raw or "").strip().lower()
    if s in ("1", "true", "yes", "on"):
        return "1"
    if s in ("0", "false", "no", "off", ""):
        return "0"
    raise ValueError(f"Invalid boolean value: {raw!r}")


def sanitize_voice_updates(
    updates: dict[str, Any],
    current: dict[str, str] | None = None,
) -> dict[str, str]:
    """Validate and normalize voice/audio settings updates against strict allowlists."""
    base = dict(VOICE_DEFAULTS)
    if current:
        for k, v in current.items():
            if k in VOICE_DEFAULTS and v is not None:
                base[k] = str(v)

    clean: dict[str, str] = {}
    if not isinstance(updates, dict):
        return clean

    # 1. Validate engines first so paired voice checks use the effective engine.
    effective_engines: dict[str, str] = {}
    for eng_key, _voice_key in _ENGINE_VOICE_PAIRS:
        if eng_key in updates:
            eng = str(updates[eng_key] or "").strip().lower()
            if eng not in TTS_ENGINES:
                raise ValueError(f"Invalid TTS engine for {eng_key}: {updates[eng_key]!r}")
            clean[eng_key] = eng
            effective_engines[eng_key] = eng
        else:
            effective_engines[eng_key] = base[eng_key] if base[eng_key] in TTS_ENGINES else "zonos3"

    # 2. Validate voices against their effective engine allowlist.
    for eng_key, voice_key in _ENGINE_VOICE_PAIRS:
        if voice_key in updates:
            eng = effective_engines[eng_key]
            allowed = valid_voices_for_engine(eng)
            voice = str(updates[voice_key] or "").strip()
            if voice not in allowed:
                raise ValueError(f"Invalid voice {voice!r} for engine {eng!r}")
            clean[voice_key] = voice
        elif eng_key in updates:
            # If the caller switched engines without passing a new voice, ensure current voice is compatible.
            eng = effective_engines[eng_key]
            allowed = valid_voices_for_engine(eng)
            if base[voice_key] not in allowed:
                clean[voice_key] = allowed[0]

    # 3. Clamp floats.
    for key, (lo, hi, dec) in _FLOAT_RANGES.items():
        if key in updates:
            clean[key] = _clamp_float(key, updates[key], lo, hi, dec)

    # 4. Sanitize receptionist custom texts.
    for key in _TEXT_KEYS:
        if key in updates:
            clean[key] = sanitize_text(updates[key], max_len=400)

    # 5. Normalize booleans.
    for key in _BOOL_KEYS:
        if key in updates:
            clean[key] = _normalize_bool(updates[key])

    return clean


def get_voice_settings(leads_dir: Path | None = None) -> dict[str, str]:
    import leads_store

    stored = leads_store.get_settings(leads_dir)
    out = dict(VOICE_DEFAULTS)
    for k in VOICE_DEFAULTS:
        val = stored.get(k)
        if val is not None:
            out[k] = str(val)
    return out


def get_agent_voice_config(persona: str, leads_dir: Path | None = None) -> dict[str, Any]:
    """Return effective live TTS config for an agent persona."""
    import prompts

    norm = prompts.normalize_persona(persona)
    settings = get_voice_settings(leads_dir)
    rep_pen = float(_clamp_float("zonos_repetition_penalty", settings.get("zonos_repetition_penalty"), 1.20, 2.60, 2))

    if norm in ("alex", "sam"):
        prefix = f"voice_{norm}_"
        eng = settings.get(f"{prefix}engine", VOICE_DEFAULTS[f"{prefix}engine"]).strip().lower()
        if eng not in TTS_ENGINES:
            eng = VOICE_DEFAULTS[f"{prefix}engine"]
        allowed = valid_voices_for_engine(eng)
        voice = settings.get(f"{prefix}voice", VOICE_DEFAULTS[f"{prefix}voice"]).strip()
        if voice not in allowed:
            voice = allowed[0]
        return {
            "engine": eng,
            "voice": voice,
            "speed": float(_clamp_float(f"{prefix}speed", settings.get(f"{prefix}speed"), 0.80, 1.20, 2)),
            "temperature": float(_clamp_float(f"{prefix}temperature", settings.get(f"{prefix}temperature"), 0.50, 1.05, 2)),
            "top_p": float(_clamp_float(f"{prefix}top_p", settings.get(f"{prefix}top_p"), 0.50, 0.95, 2)),
            "repetition_penalty": rep_pen,
        }

    p_info = prompts.get_persona_info(norm)
    eng = (p_info.get("tts_engine") or "zonos3").strip().lower()
    if eng not in TTS_ENGINES:
        eng = "zonos3"
    voice = p_info.get("voice_en", "bm_george") if eng == "kokoro" else p_info.get("zonos_en", "rupert")
    return {
        "engine": eng,
        "voice": voice,
        "speed": float(p_info.get("zonos_speed", "1.0")),
        "temperature": float(p_info.get("zonos_temperature", "0.78")),
        "top_p": float(p_info.get("zonos_top_p", "0.72")),
        "repetition_penalty": rep_pen,
    }


def get_audio_config(leads_dir: Path | None = None) -> dict[str, Any]:
    """Return typed live audio/latency/noise-gate settings."""
    settings = get_voice_settings(leads_dir)
    return {
        "incoming_prewarm_enabled": settings.get("incoming_prewarm_enabled", "1") == "1",
        "zonos_repetition_penalty": float(
            _clamp_float("zonos_repetition_penalty", settings.get("zonos_repetition_penalty"), 1.20, 2.60, 2)
        ),
        "smart_turn_stop_secs": float(
            _clamp_float("smart_turn_stop_secs", settings.get("smart_turn_stop_secs"), 0.40, 2.00, 2)
        ),
        "noise_gate_rms_threshold": float(
            _clamp_float("noise_gate_rms_threshold", settings.get("noise_gate_rms_threshold"), 0.004, 0.040, 3)
        ),
        "noise_gate_wet": float(
            _clamp_float("noise_gate_wet", settings.get("noise_gate_wet"), 0.00, 1.00, 2)
        ),
    }
