"""Public text-chat API for embedding an AI chat widget on your website."""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from loguru import logger

import brand_config
import leads_store
import prompts
import voice_guard
from services import DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL

BASE_DIR = Path(__file__).resolve().parent
CHAT_TURNS_LOG = BASE_DIR / "leads" / "chat_turns.jsonl"

CHAT_MAX_MESSAGE_LEN = 1000
CHAT_MAX_SESSION_ID_LEN = 128
CHAT_IP_LIMIT = int(os.getenv("CHAT_IP_LIMIT", "20"))
CHAT_SESSION_LIMIT = int(os.getenv("CHAT_SESSION_LIMIT", "20"))
CHAT_RATE_WINDOW_S = int(os.getenv("CHAT_RATE_WINDOW_S", "300"))
CHAT_SESSION_TTL_S = int(os.getenv("CHAT_SESSION_TTL_S", "2700"))
CHAT_MAX_SESSIONS = 1000
CHAT_MAX_HISTORY = 10
CHAT_LLM_TIMEOUT_S = float(os.getenv("CHAT_LLM_TIMEOUT_S", "20.0"))

_SESSIONS: dict[str, dict[str, Any]] = {}
_IP_HITS: dict[str, list[float]] = {}
_SESSION_HITS: dict[str, list[float]] = {}
_BG_TASKS: set[asyncio.Task] = set()

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_MD_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*+]|\d+\.)\s+")
_MD_HEADING_RE = re.compile(r"(?m)^#{1,6}\s*")
_MD_STYLE_RE = re.compile(r"[*_`~]+")
_HANDOFF_TAG_RE = re.compile(r"\[HANDOFF\]", re.IGNORECASE)
_UK_PHONE_RE = re.compile(r"(?:\+44\s?7\d{3}|\(?07\d{3}\)?)\s?\d{3}\s?\d{3}\b")
_SAFE_SID_RE = re.compile(r"[^A-Za-z0-9_-]+")

_USER_HANDOFF_CUES = (
    "human",
    "real person",
    "speak to someone",
    "talk to someone",
    "complaint",
    "refund",
    "my booking",
    "my payout",
    "account blocked",
    "whatsapp",
)
_REPLY_HANDOFF_CUES = (
    "contact our team",
    "reach our team",
    "speak with our team",
    "speak to our team",
)

router = APIRouter()


def _allowed_origins() -> set[str]:
    domain = brand_config.get_company_domain()
    out = {f"https://{domain}", f"https://www.{domain}"}
    extra = os.getenv("CHAT_ALLOWED_ORIGINS", "").strip()
    if extra:
        for item in extra.split(","):
            cleaned = item.strip().rstrip("/")
            if cleaned:
                out.add(cleaned)
    return out


def _cors_headers(request: Request) -> dict[str, str]:
    headers = {"Vary": "Origin"}
    origin = (request.headers.get("origin") or "").strip().rstrip("/")
    if origin and origin in _allowed_origins():
        headers["Access-Control-Allow-Origin"] = origin
        headers["Access-Control-Allow-Methods"] = "POST, OPTIONS"
        headers["Access-Control-Allow-Headers"] = "Content-Type"
        headers["Access-Control-Max-Age"] = "600"
    return headers


def _client_ip(request: Request) -> str:
    cf_ip = (request.headers.get("cf-connecting-ip") or "").strip()
    if cf_ip:
        return cf_ip
    xff = (request.headers.get("x-forwarded-for") or "").strip()
    if xff:
        return xff.split(",")[0].strip() or "unknown"
    return (request.client.host if request.client else "") or "unknown"


def reset_chat_state() -> None:
    """Clear in-memory sessions and rate-limit counters (used by tests)."""
    _SESSIONS.clear()
    _IP_HITS.clear()
    _SESSION_HITS.clear()


def _prune_sessions(now: float) -> None:
    expired = [sid for sid, data in _SESSIONS.items() if now - data["updated_at"] > CHAT_SESSION_TTL_S]
    for sid in expired:
        _SESSIONS.pop(sid, None)
    if len(_SESSIONS) >= CHAT_MAX_SESSIONS:
        oldest = sorted(_SESSIONS.items(), key=lambda kv: kv[1]["updated_at"])[: len(_SESSIONS) - CHAT_MAX_SESSIONS + 1]
        for sid, _ in oldest:
            _SESSIONS.pop(sid, None)


def _check_rate_limit(bucket: dict[str, list[float]], key: str, limit: int, now: float) -> int | None:
    hits = [t for t in bucket.get(key, []) if now - t < CHAT_RATE_WINDOW_S]
    if len(hits) >= limit:
        bucket[key] = hits
        oldest = hits[0]
        return max(1, int(CHAT_RATE_WINDOW_S - (now - oldest)))
    hits.append(now)
    bucket[key] = hits
    return None


def _clean_reply(raw: str) -> tuple[str, bool]:
    text = _THINK_RE.sub("", raw or "")
    handoff = bool(_HANDOFF_TAG_RE.search(text))
    text = _HANDOFF_TAG_RE.sub("", text)
    text = _MD_LINK_RE.sub(r"\1 (\2)", text)
    text = _MD_HEADING_RE.sub("", text)
    text = _MD_BULLET_RE.sub("", text)
    text = _MD_STYLE_RE.sub("", text)
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    return " ".join(lines).strip(), handoff


def _log_turn(session_id: str, persona_label: str, message: str, reply: str, handoff: bool, flagged: bool) -> None:
    try:
        CHAT_TURNS_LOG.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "timestamp": datetime.now(timezone.utc).astimezone().isoformat(),
            "sessionId": session_id,
            "persona": persona_label,
            "message": message,
            "reply": reply,
            "handoff": handoff,
            "flagged": flagged,
        }
        payload = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
        fd = os.open(str(CHAT_TURNS_LOG), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)
    except Exception as exc:
        logger.warning(f"[CHAT] Could not log chat turn: {exc}")


async def _call_ollama(messages: list[dict[str, str]], ollama_url: str, primary_model: str) -> str:
    models_to_try = [primary_model]
    fallback = os.getenv("FALLBACK_OLLAMA_MODEL", "").strip()
    if fallback and fallback != primary_model:
        models_to_try.append(fallback)

    last_exc: Exception | None = None
    async with httpx.AsyncClient(timeout=httpx.Timeout(CHAT_LLM_TIMEOUT_S, connect=5.0)) as client:
        for idx, model_name in enumerate(models_to_try):
            payload = {
                "model": model_name,
                "messages": messages,
                "stream": False,
                "think": False,
                "keep_alive": "30m",
                "options": {
                    "temperature": 0.5,
                    "num_predict": 240,
                },
            }
            try:
                resp = await client.post(f"{ollama_url.rstrip('/')}/api/chat", json=payload)
                resp.raise_for_status()
                body = resp.json()
                return str(((body.get("message") or {}).get("content")) or "")
            except Exception as exc:
                last_exc = exc
                if idx + 1 < len(models_to_try):
                    logger.warning(f"[CHAT] primary model {model_name} failed ({exc}); failing over to {models_to_try[idx + 1]}")
                    continue
                raise
    if last_exc is not None:
        raise last_exc
    return ""


@router.options("/api/chat")
async def chat_options(request: Request):
    return Response(status_code=204, headers=_cors_headers(request))


@router.post("/api/chat")
async def chat_post(request: Request):
    cors = _cors_headers(request)
    try:
        raw_body = await request.body()
        data = json.loads(raw_body.decode("utf-8"))
    except Exception:
        return JSONResponse(
            {"error": "invalid_request", "detail": "Invalid JSON body."},
            status_code=400,
            headers=cors,
        )

    if not isinstance(data, dict):
        return JSONResponse(
            {"error": "invalid_request", "detail": "JSON body must be an object."},
            status_code=400,
            headers=cors,
        )

    raw_sid = data.get("sessionId")
    raw_msg = data.get("message")
    raw_persona = data.get("persona")
    raw_page = data.get("page")

    if not isinstance(raw_sid, str) or not raw_sid.strip() or len(raw_sid.strip()) > CHAT_MAX_SESSION_ID_LEN:
        return JSONResponse(
            {"error": "invalid_request", "detail": "sessionId is required."},
            status_code=400,
            headers=cors,
        )
    if not isinstance(raw_msg, str):
        return JSONResponse(
            {"error": "invalid_request", "detail": "message is required."},
            status_code=400,
            headers=cors,
        )

    session_id = raw_sid.strip()
    message = raw_msg.strip()
    if not message:
        return JSONResponse(
            {"error": "invalid_request", "detail": "message must not be empty."},
            status_code=400,
            headers=cors,
        )
    if len(message) > CHAT_MAX_MESSAGE_LEN:
        return JSONResponse(
            {"error": "invalid_request", "detail": f"message exceeds {CHAT_MAX_MESSAGE_LEN} characters."},
            status_code=400,
            headers=cors,
        )

    persona_in = raw_persona.strip().lower() if isinstance(raw_persona, str) else "customer"
    support_name = brand_config.get_support_agent_name().lower()
    if persona_in in ("driver", "drivers", "support", "sam", support_name):
        persona_label = "driver"
        persona_key = "sam"
    else:
        persona_label = "customer"
        persona_key = "alex"
    page_str = raw_page if isinstance(raw_page, str) else ""

    now = time.monotonic()
    ip = _client_ip(request)
    retry_ip = _check_rate_limit(_IP_HITS, ip, CHAT_IP_LIMIT, now)
    retry_sid = _check_rate_limit(_SESSION_HITS, session_id, CHAT_SESSION_LIMIT, now) if retry_ip is None else None
    retry_after = retry_ip if retry_ip is not None else retry_sid
    if retry_after is not None:
        hdrs = dict(cors)
        hdrs["Retry-After"] = str(retry_after)
        return JSONResponse(
            {"error": "rate_limited", "retryAfter": retry_after},
            status_code=429,
            headers=hdrs,
        )

    _prune_sessions(now)
    session = _SESSIONS.get(session_id)
    if session is None:
        session = {"history": [], "updated_at": now, "strikes": 0, "synced_contacts": set()}
        _SESSIONS[session_id] = session
    else:
        session["updated_at"] = now

    guard = voice_guard.VoiceCallGuard(persona=persona_key, max_strikes=3)
    guard.strikes = int(session["strikes"])

    inj = voice_guard.detect_prompt_injection(message)
    if inj:
        should_handoff = guard.record_strike(inj, message)
        session["strikes"] = guard.strikes
        reply = guard.refusal_text(hangup=False)
        logger.warning(f"[SECURITY][CHAT_GUARD] Blocked prompt injection sid={session_id[:16]} reason={inj} strike={guard.strikes}")
        _log_turn(session_id, persona_label, message, reply, handoff=should_handoff, flagged=True)
        out: dict[str, Any] = {"reply": reply}
        if should_handoff:
            out["handoff"] = True
        return JSONResponse(out, status_code=200, headers=cors)

    system_prompt = prompts.build_chat_system_prompt(persona_label, page=page_str)
    history: list[dict[str, str]] = list(session["history"][-CHAT_MAX_HISTORY:])
    ollama_messages = [{"role": "system", "content": system_prompt}, *history, {"role": "user", "content": message}]

    ollama_url = os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL)
    ollama_model = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)

    try:
        raw_reply = await _call_ollama(ollama_messages, ollama_url, ollama_model)
    except Exception as exc:
        logger.warning(f"[CHAT] Ollama unavailable: {type(exc).__name__}: {exc}")
        return JSONResponse({"error": "unavailable"}, status_code=503, headers=cors)

    reply, handoff = _clean_reply(raw_reply)
    if not reply:
        return JSONResponse({"error": "unavailable"}, status_code=503, headers=cors)

    msg_low = message.lower()
    reply_low = reply.lower()
    if any(cue in msg_low for cue in _USER_HANDOFF_CUES) or any(cue in reply_low for cue in _REPLY_HANDOFF_CUES):
        handoff = True

    flagged = False
    leak = voice_guard.detect_output_leak(reply)
    bad_urls = voice_guard.find_disallowed_urls(reply)
    if leak or bad_urls:
        flagged = True
        handoff = True
        logger.warning(f"[SECURITY][CHAT_GUARD] Blocked chat output leak sid={session_id[:16]} leak={leak} bad_urls={bad_urls}")
        reply = guard.refusal_text(hangup=False)

    new_history = [*history, {"role": "user", "content": message}, {"role": "assistant", "content": reply}]
    session["history"] = new_history[-CHAT_MAX_HISTORY:]
    session["updated_at"] = time.monotonic()

    _log_turn(session_id, persona_label, message, reply, handoff=handoff, flagged=flagged)

    if not flagged:
        phone_m = _UK_PHONE_RE.search(message)
        safe_sid = _SAFE_SID_RE.sub("_", session_id)[:40]
        caller_val = phone_m.group(0) if phone_m else ""
        task = asyncio.create_task(
            leads_store.save_call_lead(
                call_id=f"chat_{safe_sid}",
                caller=caller_val,
                persona=persona_key,
                mode="web_chat",
                duration_s=0.0,
                messages=list(session["history"]),
                ollama_url=ollama_url,
                ollama_model=ollama_model,
            )
        )
        _BG_TASKS.add(task)
        task.add_done_callback(_BG_TASKS.discard)

    out_body: dict[str, Any] = {"reply": reply}
    if handoff:
        out_body["handoff"] = True
    return JSONResponse(out_body, status_code=200, headers=cors)
