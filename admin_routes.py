"""Password-protected bilingual Admin Desk API & UI routes for MLX Voice Desk."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import os
import time
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from loguru import logger
from pydantic import BaseModel

import brand_config
import leads_store
import mailer
import receptionist
import voice_config
from prompts import knowledge_file_path
from services import (
    DEFAULT_KOKORO_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_TTS_ENGINE,
    DEFAULT_ZONOS_MODEL,
    DEFAULT_ZONOS_REF_AUDIO,
    pcm16_to_wav_bytes,
    synthesize_kokoro_sync,
    synthesize_zonos_wav_sync,
)

BASE_DIR = Path(__file__).resolve().parent
ADMIN_HTML = BASE_DIR / "static" / "admin.html"
AVATARS_DIR = BASE_DIR / "static" / "avatars"
ALLOWED_AVATARS = {"alex.svg", "sam.svg"}
SESSION_COOKIE = "mvd_admin_session"
SESSION_TTL_S = 60 * 60 * 24 * 7  # 7 days

_LOGIN_WINDOW_S = 900
_LOGIN_MAX_FAILS = 5
_LOGIN_LOCKOUT_S = 900
_LOGIN_FAILS: dict[str, list[float]] = {}
_LOGIN_LOCKED_UNTIL: dict[str, float] = {}


def _client_ip(request: Request) -> str:
    cf_ip = request.headers.get("cf-connecting-ip", "").strip()
    if cf_ip:
        return cf_ip
    xff = request.headers.get("x-forwarded-for", "").strip()
    if xff:
        return xff.split(",")[0].strip() or "unknown"
    return (request.client.host if request.client else "") or "unknown"


def reset_login_rate_limits() -> None:
    """Clear in-memory login failure and lockout state (used by tests)."""
    _LOGIN_FAILS.clear()
    _LOGIN_LOCKED_UNTIL.clear()


router = APIRouter()


def _session_secret() -> bytes:
    secret = os.getenv("ADMIN_SESSION_SECRET", "").strip()
    if not secret:
        secret = hashlib.sha256((os.getenv("ADMIN_PASSWORD", "") + ":mlx-voice-desk").encode("utf-8")).hexdigest()
    return secret.encode("utf-8")


def _sign_session(exp: int) -> str:
    payload = f"admin:{exp}"
    sig = hmac.new(_session_secret(), payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}:{sig}"


def _verify_session(cookie_val: str | None) -> bool:
    if not cookie_val:
        return False
    parts = cookie_val.split(":")
    if len(parts) != 3 or parts[0] != "admin":
        return False
    try:
        exp = int(parts[1])
    except ValueError:
        return False
    if exp < int(time.time()):
        return False
    expected = _sign_session(exp)
    return hmac.compare_digest(cookie_val, expected)


def _require_admin(request: Request) -> None:
    if not _verify_session(request.cookies.get(SESSION_COOKIE)):
        raise HTTPException(status_code=401, detail="No autorizado")


def _knowledge_path(scope: str, *, for_write: bool = False) -> Path:
    if scope == "customers":
        return knowledge_file_path("alex", for_write=for_write)
    if scope == "drivers":
        return knowledge_file_path("sam", for_write=for_write)
    raise HTTPException(status_code=404, detail="Scope not found")


class LoginBody(BaseModel):
    password: str


class ComposeBody(BaseModel):
    instruction_es: str


class SendEmailBody(BaseModel):
    to_email: str
    subject: str
    body_en: str


class SendWhatsAppBody(BaseModel):
    to_phone: str
    body_en: str


class CallbackBody(BaseModel):
    persona: str = "alex"


class KnowledgeBody(BaseModel):
    content: str


class VoicePreviewBody(BaseModel):
    engine: str = "zonos3"
    voice: str = "rupert"
    speed: float = 1.0
    temperature: float = 0.78
    top_p: float = 0.72
    repetition_penalty: float = 1.85
    text: str = ""


@router.get("/admin")
async def admin_page():
    if not ADMIN_HTML.exists():
        raise HTTPException(status_code=404, detail="Admin UI not found")
    return FileResponse(ADMIN_HTML, media_type="text/html; charset=utf-8")


@router.get("/avatars/{filename}")
async def serve_avatar(filename: str):
    if filename not in ALLOWED_AVATARS:
        raise HTTPException(status_code=404, detail="Avatar not found")
    avatar_path = AVATARS_DIR / filename
    if not avatar_path.exists():
        raise HTTPException(status_code=404, detail="Avatar not found")
    return FileResponse(avatar_path, media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})


@router.post("/api/admin/login")
async def admin_login(body: LoginBody, request: Request, response: Response):
    expected_pw = os.getenv("ADMIN_PASSWORD", "").strip()
    if not expected_pw:
        raise HTTPException(status_code=500, detail="ADMIN_PASSWORD not configured")
    ip = _client_ip(request)
    now = time.monotonic()
    locked_until = _LOGIN_LOCKED_UNTIL.get(ip, 0.0)
    if now < locked_until:
        remaining = max(1, int(locked_until - now))
        raise HTTPException(
            status_code=429,
            detail="Demasiados intentos fallidos. Espera 15 minutos.",
            headers={"Retry-After": str(remaining)},
        )
    if not hmac.compare_digest(body.password, expected_pw):
        fails = [t for t in _LOGIN_FAILS.get(ip, []) if now - t < _LOGIN_WINDOW_S]
        fails.append(now)
        _LOGIN_FAILS[ip] = fails
        if len(fails) >= _LOGIN_MAX_FAILS:
            _LOGIN_LOCKED_UNTIL[ip] = now + _LOGIN_LOCKOUT_S
            logger.warning(f"[SECURITY] Locked admin login IP={ip} for 15m")
        else:
            logger.warning(f"[ADMIN] Failed login attempt ({len(fails)}/{_LOGIN_MAX_FAILS}) from IP={ip}")
            if os.getenv("ADMIN_LOGIN_NO_DELAY") != "1":
                await asyncio.sleep(min(2.0, 0.4 * len(fails)))
        raise HTTPException(status_code=401, detail="Contraseña incorrecta")
    _LOGIN_FAILS.pop(ip, None)
    _LOGIN_LOCKED_UNTIL.pop(ip, None)
    exp = int(time.time()) + SESSION_TTL_S
    token = _sign_session(exp)
    is_https = (request.headers.get("x-forwarded-proto") or request.url.scheme) == "https"
    response.set_cookie(
        key=SESSION_COOKIE,
        value=token,
        max_age=SESSION_TTL_S,
        httponly=True,
        samesite="lax",
        secure=is_https,
    )
    return {"ok": True}


@router.post("/api/admin/logout")
async def admin_logout(response: Response):
    response.delete_cookie(SESSION_COOKIE)
    return {"ok": True}


@router.get("/api/admin/me")
async def admin_me(request: Request):
    return {"authenticated": _verify_session(request.cookies.get(SESSION_COOKIE))}


@router.get("/api/admin/status")
async def admin_status(request: Request):
    _require_admin(request)
    from server import STATE, get_tunnel_url

    brand = brand_config.get_brand_snapshot()
    return JSONResponse(
        {
            "ok": True,
            "models_loaded": STATE.get("models_loaded", False),
            "active_calls": STATE.get("active_calls", 0),
            "ollama_model": os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
            "fallback_ollama_model": os.getenv("FALLBACK_OLLAMA_MODEL", "") or None,
            "tts_engine": os.getenv("TTS_ENGINE", DEFAULT_TTS_ENGINE),
            "tunnel_url": get_tunnel_url(),
            "has_resend": mailer.has_resend_config(),
            "email_from": brand["email_from"],
            "phone_number": brand["phone_number"],
            "has_whatsapp": bool(os.getenv("META_ACCESS_TOKEN", "").strip() and os.getenv("META_WA_PHONE_ID", "").strip()),
            "whatsapp_number": brand["whatsapp_number"],
            "chat_widget_url": brand["company_website"],
            "brand": brand,
            "settings": leads_store.get_settings(),
        }
    )


@router.get("/api/admin/calls")
async def admin_list_calls(request: Request, department: str = "", channel: str = "", status: str = "", q: str = ""):
    _require_admin(request)
    return JSONResponse(leads_store.list_calls(department=department, channel=channel, status=status, q=q))


@router.get("/api/admin/calls/{call_id}")
async def admin_get_call(call_id: str, request: Request):
    _require_admin(request)
    rec = leads_store.get_call(call_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Llamada no encontrada")
    rec["emails"] = leads_store.list_emails(call_id)
    return JSONResponse(rec)


@router.patch("/api/admin/calls/{call_id}")
async def admin_update_call(call_id: str, request: Request):
    _require_admin(request)
    if leads_store.get_call(call_id) is None:
        raise HTTPException(status_code=404, detail="Llamada no encontrada")
    body = await request.json()
    updated = leads_store.update_call(call_id, body if isinstance(body, dict) else {})
    return JSONResponse(updated)


@router.delete("/api/admin/calls/{call_id}")
async def admin_delete_call(call_id: str, request: Request):
    _require_admin(request)
    ok = leads_store.delete_call(call_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Llamada no encontrada")
    return {"ok": True}


@router.post("/api/admin/calls/{call_id}/compose")
async def admin_compose_reply(call_id: str, body: ComposeBody, request: Request):
    _require_admin(request)
    rec = leads_store.get_call(call_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Llamada no encontrada")
    if not body.instruction_es.strip():
        raise HTTPException(status_code=400, detail="Escribe una instrucción en español")
    try:
        draft = await mailer.compose_bilingual_reply(
            rec,
            body.instruction_es,
            os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL),
            os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        )
    except Exception as exc:
        logger.warning(f"[ADMIN] compose failed for {call_id}: {exc}")
        raise HTTPException(status_code=502, detail=f"No se pudo redactar el correo: {exc}")
    leads_store.update_call(
        call_id,
        {
            "draft_subject": draft["subject"],
            "draft_body_en": draft["body_en"],
            "draft_body_es": draft["body_es"],
            "status": "draft_ready" if rec.get("status") == "new" else rec.get("status"),
        },
    )
    return JSONResponse(draft)


@router.post("/api/admin/calls/{call_id}/send-email")
async def admin_send_email(call_id: str, body: SendEmailBody, request: Request):
    _require_admin(request)
    rec = leads_store.get_call(call_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Llamada no encontrada")
    if not body.to_email or "@" not in body.to_email:
        raise HTTPException(status_code=400, detail="Dirección de correo inválida")
    if not body.subject.strip() or not body.body_en.strip():
        raise HTTPException(status_code=400, detail="Asunto y mensaje son obligatorios")

    company = brand_config.get_company_name()
    sales_name = brand_config.get_sales_agent_name()
    support_name = brand_config.get_support_agent_name()
    support_role = brand_config.get_support_agent_role()
    is_driver = rec.get("department") == "drivers" or rec.get("persona") in ("sam", support_name.lower())
    sender_name = f"{support_name} — {company} {support_role}" if is_driver else f"{sales_name} — {company}"
    reply_to = brand_config.get_email_from()

    res = await mailer.send_email_resend(
        body.to_email.strip(),
        body.subject.strip(),
        body.body_en.strip(),
        reply_to=reply_to,
        from_name=sender_name,
        heading=sender_name,
    )
    email_row = leads_store.record_email(
        call_id=call_id,
        direction="outbound_manual",
        to_email=body.to_email.strip(),
        subject=body.subject.strip(),
        body_text=body.body_en.strip(),
        status="sent" if res.get("ok") else "failed",
        resend_id=res.get("resend_id"),
        error=res.get("error"),
    )
    if not res.get("ok"):
        raise HTTPException(status_code=502, detail=res.get("error") or "Error al enviar correo")

    leads_store.update_call(
        call_id,
        {
            "email": body.to_email.strip(),
            "status": "email_sent",
            "draft_subject": body.subject.strip(),
            "draft_body_en": body.body_en.strip(),
        },
    )
    return JSONResponse({"ok": True, "email": email_row})


@router.post("/api/admin/calls/{call_id}/send-whatsapp")
async def admin_send_whatsapp(call_id: str, body: SendWhatsAppBody, request: Request):
    _require_admin(request)
    rec = leads_store.get_call(call_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Llamada no encontrada")
    digits_only = "".join(ch for ch in (body.to_phone or "") if ch.isdigit())
    if len(digits_only) < 10:
        raise HTTPException(status_code=400, detail="Número de WhatsApp inválido (mínimo 10 dígitos)")
    msg = (body.body_en or "").strip()
    if not (1 <= len(msg) <= 4000):
        raise HTTPException(status_code=400, detail="El mensaje debe tener entre 1 y 4000 caracteres")

    import whatsapp_routes

    ok = await whatsapp_routes._send_whatsapp_text(digits_only, msg)
    wa_display = brand_config.get_whatsapp_display_number()
    leads_store.record_email(
        call_id=call_id,
        direction="whatsapp_outbound",
        to_email=f"+{digits_only}",
        subject=f"WhatsApp ({wa_display})",
        body_text=msg,
        status="sent" if ok else "failed",
        error=None if ok else "Meta Graph API send failed",
    )
    if not ok:
        raise HTTPException(status_code=502, detail="Error al enviar el mensaje de WhatsApp")

    if rec.get("status") in ("new", "draft_ready"):
        leads_store.update_call(call_id, {"status": "following_up"})
    return JSONResponse({"ok": True, "to": f"+{digits_only}"})


@router.post("/api/admin/calls/{call_id}/callback")
async def admin_callback(call_id: str, body: CallbackBody, request: Request):
    _require_admin(request)
    from prompts import normalize_persona
    from server import get_tunnel_url

    rec = leads_store.get_call(call_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Llamada no encontrada")
    to_number = (rec.get("phone") or rec.get("caller") or "").strip()
    if not to_number or sum(c.isdigit() for c in to_number) < 7:
        raise HTTPException(status_code=400, detail="La llamada no tiene un número válido")

    sid = os.getenv("TWILIO_ACCOUNT_SID", "")
    tok = os.getenv("TWILIO_AUTH_TOKEN", "")
    from_number = brand_config.get_twilio_from_number()
    tunnel = get_tunnel_url()
    if not sid or not tok or not tunnel:
        raise HTTPException(status_code=500, detail="Falta configuración de Twilio o túnel activo")

    persona = normalize_persona(body.persona)
    twiml_url = f"{tunnel.rstrip('/')}/twilio/outbound?persona={persona}"

    from twilio.rest import Client

    client = Client(sid, tok)
    call = await asyncio.to_thread(client.calls.create, to=to_number, from_=from_number, url=twiml_url)
    leads_store.update_call(call_id, {"status": "following_up"})
    return JSONResponse({"ok": True, "call_sid": call.sid, "to": to_number, "persona": persona})


@router.get("/api/admin/knowledge")
async def admin_get_knowledge(request: Request):
    _require_admin(request)
    out = {}
    for scope in ("customers", "drivers"):
        p = _knowledge_path(scope, for_write=False)
        out[scope] = p.read_text(encoding="utf-8") if p.exists() else ""
    return JSONResponse(out)


@router.put("/api/admin/knowledge/{scope}")
async def admin_put_knowledge(scope: str, body: KnowledgeBody, request: Request):
    _require_admin(request)
    p = _knowledge_path(scope, for_write=True)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body.content.strip() + "\n", encoding="utf-8")
    logger.info(f"[ADMIN] updated knowledge/{p.name} ({len(body.content)} chars)")
    return JSONResponse({"ok": True, "scope": scope, "chars": len(body.content)})


@router.get("/api/admin/settings")
async def admin_get_settings(request: Request):
    _require_admin(request)
    return JSONResponse(leads_store.get_settings())


@router.put("/api/admin/settings")
async def admin_put_settings(request: Request):
    _require_admin(request)
    body: dict[str, Any] = await request.json()
    updated = leads_store.update_settings(body if isinstance(body, dict) else {})
    logger.info(f"[ADMIN] updated settings keys={list((body or {}).keys())}")
    return JSONResponse(updated)


@router.get("/api/admin/voice-config")
async def admin_get_voice_config(request: Request):
    _require_admin(request)
    clips_ready = {
        name: (receptionist.AUDIO_DIR / name).exists()
        for name in sorted(receptionist.ALLOWED_CLIPS)
    }
    return JSONResponse(
        {
            "config": voice_config.get_voice_settings(),
            "defaults": voice_config.VOICE_DEFAULTS,
            "catalog": voice_config.CATALOG,
            "clips_ready": clips_ready,
            "brand": brand_config.get_brand_snapshot(),
        }
    )


@router.put("/api/admin/voice-config")
async def admin_put_voice_config(request: Request):
    _require_admin(request)
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Payload JSON inválido")
    try:
        clean = voice_config.sanitize_voice_updates(body, current=voice_config.get_voice_settings())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    leads_store.update_settings(clean)
    logger.info(f"[ADMIN] updated voice config keys={sorted(clean.keys())}")
    return JSONResponse({"ok": True, "config": voice_config.get_voice_settings()})


@router.post("/api/admin/voice-preview")
async def admin_voice_preview(body: VoicePreviewBody, request: Request):
    _require_admin(request)
    engine = (body.engine or "").strip().lower()
    voice = (body.voice or "").strip()
    try:
        allowed = voice_config.valid_voices_for_engine(engine)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if voice not in allowed:
        raise HTTPException(status_code=400, detail=f"Voz inválida {voice!r} para el motor {engine!r}")

    company = brand_config.get_company_name()
    sample_text = voice_config.sanitize_text(body.text, max_len=240)
    if not sample_text:
        sample_text = f"Good afternoon, this is a quick voice preview from {company}. How can I help you today?"

    speed = max(0.80, min(1.20, float(body.speed)))
    temperature = max(0.50, min(1.05, float(body.temperature)))
    top_p = max(0.50, min(0.95, float(body.top_p)))
    rep_pen = max(1.20, min(2.60, float(body.repetition_penalty)))

    try:
        if engine == "kokoro":
            pcm16, sr, _ms = await asyncio.to_thread(
                synthesize_kokoro_sync,
                sample_text,
                voice,
                "b",
                speed,
                "bf_alice" if voice.startswith("bf_") else "bm_george",
                os.getenv("KOKORO_MODEL", DEFAULT_KOKORO_MODEL),
            )
            if not pcm16:
                raise RuntimeError("Kokoro produced empty audio")
            wav_bytes = pcm16_to_wav_bytes(pcm16, sr)
        else:
            wav_bytes, _sr, _ms = await asyncio.to_thread(
                synthesize_zonos_wav_sync,
                sample_text,
                voice=voice,
                speed=speed,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=rep_pen,
                model_id=os.getenv("ZONOS_MODEL", DEFAULT_ZONOS_MODEL),
                ref_audio=os.getenv("ZONOS_REF_AUDIO", DEFAULT_ZONOS_REF_AUDIO) or None,
            )
    except Exception as exc:
        logger.warning(f"[ADMIN] voice-preview failed ({engine}/{voice}): {exc}")
        raise HTTPException(status_code=500, detail=f"No se pudo generar la prueba de audio: {exc}")

    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
    )


@router.post("/api/admin/receptionist/regenerate")
async def admin_receptionist_regenerate(request: Request):
    _require_admin(request)
    try:
        generated = await asyncio.to_thread(receptionist.ensure_receptionist_audio, True)
    except Exception as exc:
        logger.warning(f"[ADMIN] receptionist regenerate failed: {exc}")
        raise HTTPException(status_code=500, detail=f"No se pudieron regenerar los audios: {exc}")
    return JSONResponse({"ok": True, "generated": generated})
