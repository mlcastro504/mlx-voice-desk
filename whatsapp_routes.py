"""WhatsApp Business Cloud API webhook with seamless sales <-> driver-support handoff."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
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
import receptionist
import voice_guard
from services import DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL

BASE_DIR = Path(__file__).resolve().parent
WA_TURNS_LOG = BASE_DIR / "leads" / "whatsapp_turns.jsonl"
GRAPH_BASE = "https://graph.facebook.com/v22.0"

WA_RATE_LIMIT_MAX = int(os.getenv("WA_RATE_LIMIT_MAX", "15"))
WA_RATE_WINDOW_S = int(os.getenv("WA_RATE_WINDOW_S", "300"))
WA_SESSION_TTL_S = int(os.getenv("WA_SESSION_TTL_S", "86400"))
WA_MAX_SESSIONS = 1000
WA_MAX_HISTORY = 10
WA_MSG_DEDUP_TTL_S = 3600
WA_MSG_DEDUP_MAX = 500
WA_STRIKE_MUTE_S = 3600
WA_LLM_TIMEOUT_S = float(os.getenv("WA_LLM_TIMEOUT_S", "20.0"))

_WA_SESSIONS: dict[str, dict[str, Any]] = {}
_WA_SEEN_IDS: dict[str, float] = {}
_WA_SENDER_HITS: dict[str, list[float]] = {}
_BG_TASKS: set[asyncio.Task] = set()

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_MD_BULLET_RE = re.compile(r"(?m)^\s*(?:[-*+]|\d+\.)\s+")
_MD_HEADING_RE = re.compile(r"(?m)^#{1,6}\s*")
_MD_STYLE_RE = re.compile(r"[*_`~]+")
_TRANSFER_SAM_RE = re.compile(r"\[TRANSFER_(?:SAM|SUPPORT)\]", re.IGNORECASE)
_TRANSFER_ALEX_RE = re.compile(r"\[TRANSFER_(?:ALEX|SALES)\]", re.IGNORECASE)

router = APIRouter()


def reset_whatsapp_state() -> None:
    """Clear in-memory WhatsApp sessions, dedup cache, and rate limits (used by tests)."""
    _WA_SESSIONS.clear()
    _WA_SEEN_IDS.clear()
    _WA_SENDER_HITS.clear()


def _own_digits() -> str:
    return brand_config.get_whatsapp_digits()


def _is_local_direct(request: Request) -> bool:
    host = request.client.host if request.client else ""
    if host not in ("127.0.0.1", "::1"):
        return False
    if request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for"):
        return False
    return True


def _verify_meta_signature(raw_body: bytes, sig_header: str, app_secret: str) -> bool:
    if not sig_header or not app_secret:
        return False
    expected = "sha256=" + hmac.new(app_secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig_header.strip(), expected)


def _prune_dedup(now: float) -> None:
    expired = [mid for mid, ts in _WA_SEEN_IDS.items() if now - ts > WA_MSG_DEDUP_TTL_S]
    for mid in expired:
        _WA_SEEN_IDS.pop(mid, None)
    if len(_WA_SEEN_IDS) >= WA_MSG_DEDUP_MAX:
        oldest = sorted(_WA_SEEN_IDS.items(), key=lambda kv: kv[1])[: len(_WA_SEEN_IDS) - WA_MSG_DEDUP_MAX + 1]
        for mid, _ in oldest:
            _WA_SEEN_IDS.pop(mid, None)


def _prune_sessions(now: float) -> None:
    expired = [k for k, s in _WA_SESSIONS.items() if now - s["updated_at"] > WA_SESSION_TTL_S]
    for k in expired:
        _WA_SESSIONS.pop(k, None)
    if len(_WA_SESSIONS) >= WA_MAX_SESSIONS:
        oldest = sorted(_WA_SESSIONS.items(), key=lambda kv: kv[1]["updated_at"])[: len(_WA_SESSIONS) - WA_MAX_SESSIONS + 1]
        for k, _ in oldest:
            _WA_SESSIONS.pop(k, None)


def _check_sender_rate_limit(wa_from: str, now: float) -> bool:
    hits = [t for t in _WA_SENDER_HITS.get(wa_from, []) if now - t < WA_RATE_WINDOW_S]
    if len(hits) >= WA_RATE_LIMIT_MAX:
        _WA_SENDER_HITS[wa_from] = hits
        return False
    hits.append(now)
    _WA_SENDER_HITS[wa_from] = hits
    return True


def _clean_wa_reply(raw: str) -> str:
    text = _THINK_RE.sub("", raw or "")
    text = _TRANSFER_SAM_RE.sub("", text)
    text = _TRANSFER_ALEX_RE.sub("", text)
    text = _MD_LINK_RE.sub(r"\1 (\2)", text)
    text = _MD_HEADING_RE.sub("", text)
    text = _MD_BULLET_RE.sub("", text)
    text = _MD_STYLE_RE.sub("", text)
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    return " ".join(lines).strip()


def _log_turn(wa_from: str, wa_msg_id: str, persona: str, msg_type: str, text: str, reply: str, flagged: bool) -> None:
    try:
        WA_TURNS_LOG.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "timestamp": datetime.now(timezone.utc).astimezone().isoformat(),
            "from": wa_from,
            "waMessageId": wa_msg_id,
            "persona": persona,
            "type": msg_type,
            "message": text,
            "reply": reply,
            "flagged": flagged,
        }
        payload = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
        fd = os.open(str(WA_TURNS_LOG), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)
    except Exception as exc:
        logger.warning(f"[WA] Could not log turn: {exc}")


async def _call_ollama(messages: list[dict[str, str]], ollama_url: str, primary_model: str) -> str:
    models_to_try = [primary_model]
    fallback = os.getenv("FALLBACK_OLLAMA_MODEL", "").strip()
    if fallback and fallback != primary_model:
        models_to_try.append(fallback)
    last_exc: Exception | None = None
    async with httpx.AsyncClient(timeout=httpx.Timeout(WA_LLM_TIMEOUT_S, connect=5.0)) as client:
        for idx, model_name in enumerate(models_to_try):
            payload = {
                "model": model_name,
                "messages": messages,
                "stream": False,
                "think": False,
                "keep_alive": "30m",
                "options": {"temperature": 0.65, "num_predict": 260},
            }
            try:
                resp = await client.post(f"{ollama_url.rstrip('/')}/api/chat", json=payload)
                resp.raise_for_status()
                body = resp.json()
                return str(((body.get("message") or {}).get("content")) or "")
            except Exception as exc:
                last_exc = exc
                if idx + 1 < len(models_to_try):
                    continue
                raise
    if last_exc is not None:
        raise last_exc
    return ""


async def _send_whatsapp_text(to_number: str, body_text: str, *, mark_read_id: str = "") -> bool:
    token = os.getenv("META_ACCESS_TOKEN", "").strip()
    phone_id = os.getenv("META_WA_PHONE_ID", "").strip()
    if not token or not phone_id:
        logger.warning("[WA] Missing META_ACCESS_TOKEN or META_WA_PHONE_ID; cannot send reply")
        return False

    url = f"{GRAPH_BASE}/{phone_id}/messages"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(15.0, connect=5.0)) as client:
            if mark_read_id:
                try:
                    await client.post(
                        url,
                        headers=headers,
                        json={"messaging_product": "whatsapp", "status": "read", "message_id": mark_read_id},
                    )
                except Exception:
                    pass
            resp = await client.post(
                url,
                headers=headers,
                json={
                    "messaging_product": "whatsapp",
                    "to": to_number,
                    "type": "text",
                    "text": {"preview_url": True, "body": body_text[:4000]},
                },
            )
            if 200 <= resp.status_code < 300:
                logger.info(f"[WA] Sent reply to={to_number} ({len(body_text)} chars)")
                return True
            logger.warning(f"[WA] Send failed HTTP {resp.status_code}: {resp.text[:240]}")
            return False
    except Exception as exc:
        logger.warning(f"[WA] Send exception to={to_number}: {type(exc).__name__}: {exc}")
        return False


def _is_explicit_driver_message(text: str) -> bool:
    low = (text or "").lower()
    if receptionist.classify_switchboard_route(text, "") == "sam":
        return True
    extra = (
        "driver app",
        "luton",
        "tow truck",
        "recovery truck",
        "7.5t",
        "right to work",
        "hire and reward",
        "hire & reward",
        "goods in transit",
        "public liability",
        "dvla",
        "tachograph",
        "cpc card",
        "o-licence",
        "loler",
        "back to home",
    )
    return any(k in low for k in extra)


async def _handle_incoming_message(
    *,
    wa_from: str,
    wa_msg_id: str,
    msg_type: str,
    text: str,
    contact_name: str,
) -> None:
    now = time.monotonic()
    _prune_sessions(now)
    if not _check_sender_rate_limit(wa_from, now):
        logger.warning(f"[SECURITY][WA] Rate-limited sender={wa_from}")
        return

    session = _WA_SESSIONS.get(wa_from)
    if session is None:
        session = {"persona": "alex", "history": [], "updated_at": now, "strikes": 0, "muted_until": 0.0}
        _WA_SESSIONS[wa_from] = session
    else:
        session["updated_at"] = now

    if now < float(session.get("muted_until") or 0.0):
        logger.warning(f"[SECURITY][WA] Ignoring muted abusive sender={wa_from}")
        return

    if msg_type != "text" or not text.strip():
        driver_app = brand_config.get_app_links()["drivers"]["app_name"]
        reply = (
            "Hi! On WhatsApp I can only read text messages at the moment. "
            f"If you're trying to send driver documents, please upload them directly inside the {driver_app} app "
            "under Documents rather than on WhatsApp. Otherwise, just type your question here and I'll be glad to help."
        )
        await _send_whatsapp_text(wa_from, reply, mark_read_id=wa_msg_id)
        _log_turn(wa_from, wa_msg_id, session["persona"], msg_type, text or f"[{msg_type}]", reply, False)
        return

    clean_text = text.strip()[:1000]
    guard = voice_guard.VoiceCallGuard(persona=session["persona"], max_strikes=3)
    guard.strikes = int(session["strikes"])

    inj = voice_guard.detect_prompt_injection(clean_text)
    if inj:
        should_mute = guard.record_strike(inj, clean_text)
        session["strikes"] = guard.strikes
        if should_mute:
            session["muted_until"] = now + WA_STRIKE_MUTE_S
        reply = guard.refusal_text(hangup=False)
        logger.warning(f"[SECURITY][WA_GUARD] Blocked prompt injection from={wa_from} reason={inj} strike={guard.strikes}")
        await _send_whatsapp_text(wa_from, reply, mark_read_id=wa_msg_id)
        _log_turn(wa_from, wa_msg_id, session["persona"], "text", clean_text, reply, True)
        return

    persona = session["persona"]
    if persona == "alex" and _is_explicit_driver_message(clean_text):
        persona = "sam"
        session["persona"] = "sam"
        logger.info(f"[WA] Auto-routed {wa_from} from sales -> support (driver keywords)")

    ollama_url = os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL)
    ollama_model = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)
    history = list(session["history"][-WA_MAX_HISTORY:])

    async def _ask_as(target_persona: str) -> str:
        sys_p = prompts.build_whatsapp_system_prompt(target_persona, contact_name=contact_name)
        msgs = [{"role": "system", "content": sys_p}, *history, {"role": "user", "content": clean_text}]
        return await _call_ollama(msgs, ollama_url, ollama_model)

    try:
        raw_reply = await _ask_as(persona)
        if persona == "alex" and _TRANSFER_SAM_RE.search(raw_reply):
            persona = "sam"
            session["persona"] = "sam"
            logger.info(f"[WA] Handed off {wa_from} from sales -> support (LLM signal)")
            raw_reply = await _ask_as("sam")
        elif persona == "sam" and _TRANSFER_ALEX_RE.search(raw_reply):
            persona = "alex"
            session["persona"] = "alex"
            logger.info(f"[WA] Handed off {wa_from} from support -> sales (LLM signal)")
            raw_reply = await _ask_as("alex")
    except Exception as exc:
        domain = brand_config.get_company_domain()
        logger.warning(f"[WA] Ollama error for {wa_from}: {type(exc).__name__}: {exc}")
        fallback_reply = (
            "Sorry, I'm having a brief technical issue right now. Please try again in a moment, "
            f"or visit {domain} and our team will be glad to help."
        )
        await _send_whatsapp_text(wa_from, fallback_reply, mark_read_id=wa_msg_id)
        return

    reply = _clean_wa_reply(raw_reply)
    if not reply:
        return

    flagged = False
    leak = voice_guard.detect_output_leak(reply)
    bad_urls = voice_guard.find_disallowed_urls(reply)
    if leak or bad_urls:
        flagged = True
        guard.persona = persona
        reply = guard.refusal_text(hangup=False)
        logger.warning(f"[SECURITY][WA_GUARD] Blocked output leak from={wa_from} leak={leak} bad_urls={bad_urls}")

    session["history"] = [*history, {"role": "user", "content": clean_text}, {"role": "assistant", "content": reply}][-WA_MAX_HISTORY:]
    session["updated_at"] = time.monotonic()

    await _send_whatsapp_text(wa_from, reply, mark_read_id=wa_msg_id)
    _log_turn(wa_from, wa_msg_id, persona, "text", clean_text, reply, flagged)

    try:
        await leads_store.save_call_lead(
            call_id=f"wa_{wa_from}",
            caller=f"+{wa_from}",
            persona=persona,
            mode="whatsapp",
            duration_s=0.0,
            messages=list(session["history"]),
            ollama_url=ollama_url,
            ollama_model=ollama_model,
            security_flags=["wa_flagged"] if flagged else None,
        )
    except Exception as exc:
        logger.warning(f"[WA] Could not persist WhatsApp lead {wa_from}: {exc}")


@router.get("/whatsapp/webhook")
async def whatsapp_verify(request: Request):
    mode = request.query_params.get("hub.mode", "")
    token = request.query_params.get("hub.verify_token", "")
    challenge = request.query_params.get("hub.challenge", "")
    expected = os.getenv("WHATSAPP_VERIFY_TOKEN", "").strip()
    if mode == "subscribe" and expected and hmac.compare_digest(token, expected):
        return Response(content=challenge, media_type="text/plain", status_code=200)
    logger.warning("[SECURITY] Rejected WhatsApp webhook GET verification")
    return Response(status_code=403)


@router.post("/whatsapp/webhook")
async def whatsapp_incoming(request: Request):
    raw_body = await request.body()
    app_secret = os.getenv("WHATSAPP_APP_SECRET", "").strip()
    if not _is_local_direct(request) and os.getenv("WHATSAPP_VALIDATE_SIGNATURE", "1") != "0":
        sig = request.headers.get("x-hub-signature-256", "")
        if not app_secret or not _verify_meta_signature(raw_body, sig, app_secret):
            logger.warning("[SECURITY] Rejected WhatsApp webhook POST: invalid signature")
            return Response(status_code=403)

    try:
        body = json.loads(raw_body.decode("utf-8"))
    except Exception:
        return JSONResponse({"ok": False, "error": "invalid_json"}, status_code=400)

    try:
        enabled = leads_store.get_settings().get("whatsapp_autoreply_enabled", "1") == "1"
    except Exception:
        enabled = True
    if not enabled:
        return JSONResponse({"ok": True, "autoreply": "disabled"})

    own = _own_digits()
    now = time.monotonic()
    _prune_dedup(now)

    scheduled = 0
    for entry in (body.get("entry") or []):
        for change in (entry.get("changes") or []):
            value = change.get("value") or {}
            contacts = {
                str(c.get("wa_id") or ""): str((c.get("profile") or {}).get("name") or "")
                for c in (value.get("contacts") or [])
            }
            for msg in (value.get("messages") or []):
                wa_from = "".join(ch for ch in str(msg.get("from") or "") if ch.isdigit())
                wa_msg_id = str(msg.get("id") or "").strip()
                if not wa_from or (own and wa_from == own):
                    continue
                if (msg.get("context") or {}).get("group_id"):
                    continue
                if wa_msg_id:
                    if wa_msg_id in _WA_SEEN_IDS:
                        continue
                    _WA_SEEN_IDS[wa_msg_id] = now

                msg_type = str(msg.get("type") or "text").lower()
                text_body = str(((msg.get("text") or {}).get("body")) or "") if msg_type == "text" else ""
                contact_name = contacts.get(wa_from, "")
                task = asyncio.create_task(
                    _handle_incoming_message(
                        wa_from=wa_from,
                        wa_msg_id=wa_msg_id,
                        msg_type=msg_type,
                        text=text_body,
                        contact_name=contact_name,
                    )
                )
                _BG_TASKS.add(task)
                task.add_done_callback(_BG_TASKS.discard)
                scheduled += 1

    return JSONResponse({"ok": True, "queued": scheduled})
