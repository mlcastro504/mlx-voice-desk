"""FastAPI omnichannel telephony server for MLX Voice Desk (Pipecat + Ollama + Apple Silicon MLX)."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import parse_qsl
from xml.sax.saxutils import escape as xml_escape

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse, Response
from loguru import logger
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

import admin_routes  # noqa: E402
import brand_config  # noqa: E402
import chat_routes  # noqa: E402
import leads_store  # noqa: E402
import receptionist  # noqa: E402
import voice_config  # noqa: E402
import whatsapp_routes  # noqa: E402
from bot import run_twilio_call  # noqa: E402
from prompts import PERSONAS, normalize_persona  # noqa: E402
from services import (  # noqa: E402
    DEFAULT_KOKORO_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_PARAKEET_MODEL,
    DEFAULT_TTS_ENGINE,
    DEFAULT_ZONOS_MODEL,
    DEFAULT_ZONOS_REF_AUDIO,
    last_tts_idle_secs,
    load_kokoro_model,
    load_parakeet_model,
    load_zonos_model,
    prewarm_zonos_fast_sync,
    synthesize_kokoro_sync,
    warmup_zonos_sync,
)

TUNNEL_FILE = BASE_DIR / "tunnel_url.txt"
WS_TOKEN_TTL_S = 90
MAX_CONCURRENT_CALLS = int(os.getenv("MAX_CONCURRENT_CALLS", "4"))
CALLER_RATE_LIMIT_MAX = int(os.getenv("CALLER_RATE_LIMIT_MAX", "6"))
CALLER_RATE_LIMIT_WINDOW_S = int(os.getenv("CALLER_RATE_LIMIT_WINDOW_S", "900"))
_USED_WS_NONCES: dict[str, float] = {}
_CALLER_HITS: dict[str, list[float]] = {}
_PREWARM_TASK: asyncio.Task | None = None
STATE = {
    "models_loaded": False,
    "active_calls": 0,
    "warmup_error": None,
}


def _schedule_incoming_prewarm() -> None:
    """Page ZONOS3-Mini weights back into unified RAM while welcome.wav plays."""
    global _PREWARM_TASK
    if not STATE.get("models_loaded") or STATE.get("active_calls", 0) > 0:
        return
    try:
        acfg = voice_config.get_audio_config()
        alex_cfg = voice_config.get_agent_voice_config("alex")
        sam_cfg = voice_config.get_agent_voice_config("sam")
    except Exception:
        return
    if not acfg["incoming_prewarm_enabled"]:
        return
    if alex_cfg["engine"] != "zonos3" and sam_cfg["engine"] != "zonos3":
        return
    if last_tts_idle_secs() < 90.0:
        return
    if _PREWARM_TASK is not None and not _PREWARM_TASK.done():
        return
    warm_voice = alex_cfg["voice"] if alex_cfg["engine"] == "zonos3" else sam_cfg["voice"]
    zonos_id = os.getenv("ZONOS_MODEL", DEFAULT_ZONOS_MODEL)
    zonos_ref = os.getenv("ZONOS_REF_AUDIO", DEFAULT_ZONOS_REF_AUDIO) or None
    rep_pen = acfg["zonos_repetition_penalty"]

    async def _run_prewarm() -> None:
        try:
            await asyncio.to_thread(prewarm_zonos_fast_sync, warm_voice, zonos_id, zonos_ref, rep_pen)
        except Exception as exc:
            logger.warning(f"[PREWARM] failed: {exc}")

    _PREWARM_TASK = asyncio.create_task(_run_prewarm())


def reset_caller_rate_limits() -> None:
    """Clear in-memory inbound caller rate-limit state (used by tests)."""
    _CALLER_HITS.clear()


def _check_caller_rate_limit(caller: str) -> bool:
    raw = (caller or "").strip()
    if not raw or raw.lower() in {"anonymous", "unknown", "restricted", "unavailable", "private"}:
        return True
    digits = "".join(ch for ch in raw if ch.isdigit())
    if len(digits) < 7:
        return True
    now = time.monotonic()
    hits = [t for t in _CALLER_HITS.get(digits, []) if now - t < CALLER_RATE_LIMIT_WINDOW_S]
    hits.append(now)
    _CALLER_HITS[digits] = hits
    return len(hits) <= CALLER_RATE_LIMIT_MAX


def get_tunnel_url() -> str | None:
    try:
        val = TUNNEL_FILE.read_text(encoding="utf-8").strip()
        return val or None
    except FileNotFoundError:
        return None


async def _warmup_all() -> None:
    try:
        parakeet_id = os.getenv("PARAKEET_MODEL", DEFAULT_PARAKEET_MODEL)
        tts_engine = os.getenv("TTS_ENGINE", DEFAULT_TTS_ENGINE).strip().lower()
        kokoro_id = os.getenv("KOKORO_MODEL", DEFAULT_KOKORO_MODEL)
        zonos_id = os.getenv("ZONOS_MODEL", DEFAULT_ZONOS_MODEL)
        zonos_ref = os.getenv("ZONOS_REF_AUDIO", DEFAULT_ZONOS_REF_AUDIO) or None
        ollama_url = os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL).rstrip("/")
        ollama_model = os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL)

        leads_store.init_db()
        await asyncio.to_thread(load_parakeet_model, parakeet_id)

        alex_cfg = voice_config.get_agent_voice_config("alex")
        sam_cfg = voice_config.get_agent_voice_config("sam")
        acfg = voice_config.get_audio_config()
        any_kokoro = tts_engine == "kokoro" or alex_cfg["engine"] == "kokoro" or sam_cfg["engine"] == "kokoro"
        any_zonos = tts_engine != "kokoro" or alex_cfg["engine"] == "zonos3" or sam_cfg["engine"] == "zonos3"

        if any_kokoro:
            await asyncio.to_thread(load_kokoro_model, kokoro_id)
            await asyncio.to_thread(synthesize_kokoro_sync, "Ready.", "bm_george", "b", 1.0, "bm_george", kokoro_id)
        if any_zonos:
            warm_voice = alex_cfg["voice"] if alex_cfg["engine"] == "zonos3" else sam_cfg["voice"]
            await asyncio.to_thread(load_zonos_model, zonos_id)
            await asyncio.to_thread(warmup_zonos_sync, warm_voice, "en", zonos_id, zonos_ref, acfg["zonos_repetition_penalty"])
        try:
            await asyncio.to_thread(receptionist.ensure_receptionist_audio)
        except Exception as exc:
            logger.error(f"Receptionist prompt audio generation failed: {exc}")

        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(
                f"{ollama_url}/api/chat",
                json={
                    "model": ollama_model,
                    "messages": [{"role": "user", "content": "Say OK."}],
                    "stream": False,
                    "think": False,
                    "keep_alive": "30m",
                    "options": {"num_predict": 4},
                },
            )
            r.raise_for_status()

        try:
            from whisper_pc import load_whisper_pc
            await asyncio.to_thread(load_whisper_pc)
        except Exception as exc:
            logger.error(f"Whisper postcode warm-up failed: {exc}")

        STATE["models_loaded"] = True
        logger.info("All voice stack models warmed and ready.")
    except Exception as exc:
        STATE["warmup_error"] = str(exc)
        logger.error(f"Warmup error: {exc}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await _warmup_all()
    yield


app = FastAPI(title=brand_config.get_desk_title(), lifespan=lifespan)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "microphone=(), camera=(), geolocation=()"
    path = request.url.path
    if path == "/admin" or path.startswith("/api/admin"):
        response.headers["Cache-Control"] = "no-store"
    if path == "/admin":
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; media-src 'self' blob:; connect-src 'self'; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'"
        )
    return response


app.include_router(admin_routes.router)
app.include_router(chat_routes.router)
app.include_router(whatsapp_routes.router)


@app.get("/audio/{clip_name}")
async def serve_audio_clip(clip_name: str):
    if clip_name not in receptionist.ALLOWED_CLIPS:
        raise HTTPException(status_code=404, detail="Clip not found")
    clip_path = receptionist.AUDIO_DIR / clip_name
    if not clip_path.exists():
        raise HTTPException(status_code=404, detail="Clip not ready")
    return FileResponse(clip_path, media_type="audio/wav")


@app.get("/health")
async def health(request: Request):
    if not _is_local_direct(request):
        return JSONResponse({"ok": True, "models_loaded": STATE["models_loaded"]})
    tts_engine = os.getenv("TTS_ENGINE", DEFAULT_TTS_ENGINE).strip().lower()
    return JSONResponse(
        {
            "ok": True,
            "models_loaded": STATE["models_loaded"],
            "warmup_error": STATE["warmup_error"],
            "active_calls": STATE["active_calls"],
            "ollama_url": os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL),
            "ollama_model": os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
            "parakeet_model": os.getenv("PARAKEET_MODEL", DEFAULT_PARAKEET_MODEL),
            "tts_engine": tts_engine,
            "tts_model": os.getenv("KOKORO_MODEL", DEFAULT_KOKORO_MODEL) if tts_engine == "kokoro" else os.getenv("ZONOS_MODEL", DEFAULT_ZONOS_MODEL),
            "smart_turn_stop_secs": float(os.getenv("SMART_TURN_STOP_SECS", "0.85")),
            "user_turn_stop_timeout": float(os.getenv("USER_TURN_STOP_TIMEOUT", "1.5")),
            "whisper_postcode": __import__("whisper_pc").status(),
            "english_only": True,
            "language": "en-GB",
            "tunnel_url": get_tunnel_url(),
            "personas": {
                k: voice_config.get_agent_voice_config(k)["voice"]
                for k in PERSONAS
            },
            "has_twilio_creds": bool(os.getenv("TWILIO_ACCOUNT_SID") and os.getenv("TWILIO_AUTH_TOKEN")),
        }
    )


def _is_local_direct(request: Request) -> bool:
    host = request.client.host if request.client else ""
    if host not in ("127.0.0.1", "::1"):
        return False
    if request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for"):
        return False
    return True


def _verify_twilio_request(request: Request, form_params: dict[str, str]) -> None:
    if os.getenv("TWILIO_VALIDATE_SIGNATURE", "1") == "0" or _is_local_direct(request):
        return
    auth_token = os.getenv("TWILIO_AUTH_TOKEN", "")
    signature = request.headers.get("x-twilio-signature", "")
    if not auth_token or not signature:
        logger.warning(f"[SECURITY] Rejected Twilio webhook {request.url.path}: missing signature")
        raise HTTPException(status_code=403, detail="Invalid Twilio signature")

    scheme = request.headers.get("x-forwarded-proto") or request.url.scheme or "https"
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or ""
    url = f"{scheme}://{host}{request.url.path}"
    if request.url.query:
        url = f"{url}?{request.url.query}"

    from twilio.request_validator import RequestValidator

    validator = RequestValidator(auth_token)
    if not validator.validate(url, form_params, signature):
        logger.warning(f"[SECURITY] Rejected Twilio webhook {request.url.path}: invalid signature")
        raise HTTPException(status_code=403, detail="Invalid Twilio signature")


def _request_host_and_scheme(request: Request) -> tuple[str, str]:
    host = (
        request.headers.get("x-forwarded-host")
        or request.headers.get("host")
        or (get_tunnel_url() or "").replace("https://", "").replace("http://", "")
    )
    proto = request.headers.get("x-forwarded-proto")
    if proto:
        scheme = proto.strip().lower()
    elif host.startswith("127.0.0.1") or host.startswith("localhost"):
        scheme = "http"
    else:
        scheme = "https"
    return host, scheme


def _is_ws_local_direct(ws: WebSocket) -> bool:
    host = ws.client.host if ws.client else ""
    if host not in ("127.0.0.1", "::1"):
        return False
    if ws.headers.get("cf-connecting-ip") or ws.headers.get("x-forwarded-for"):
        return False
    return True


def _ws_secret() -> bytes:
    raw = f"{os.getenv('TWILIO_AUTH_TOKEN', '').strip()}:{os.getenv('ADMIN_SESSION_SECRET', '').strip()}:mlx-voice-desk-ws"
    return hashlib.sha256(raw.encode("utf-8")).digest()


def issue_ws_token() -> str:
    """Issue a short-lived single-use HMAC token for Twilio Media Stream WebSocket auth."""
    exp = int(time.time()) + WS_TOKEN_TTL_S
    nonce = secrets.token_hex(12)
    payload = f"{exp}.{nonce}"
    sig = hmac.new(_ws_secret(), payload.encode("utf-8"), hashlib.sha256).hexdigest()[:32]
    return f"{payload}.{sig}"


def verify_ws_token(token: str | None) -> bool:
    """Validate expiry, HMAC signature, and single-use nonce for an external /ws token."""
    now = time.time()
    expired = [k for k, v in _USED_WS_NONCES.items() if v < now]
    for k in expired:
        _USED_WS_NONCES.pop(k, None)
    if not token or not isinstance(token, str):
        return False
    parts = token.split(".")
    if len(parts) != 3:
        return False
    exp_str, nonce, sig = parts
    if not exp_str.isdigit() or not nonce:
        return False
    exp = int(exp_str)
    if exp < int(now):
        return False
    expected = hmac.new(_ws_secret(), f"{exp_str}.{nonce}".encode("utf-8"), hashlib.sha256).hexdigest()[:32]
    if not hmac.compare_digest(sig, expected):
        return False
    if nonce in _USED_WS_NONCES:
        return False
    _USED_WS_NONCES[nonce] = float(exp)
    return True


def _build_twiml(request: Request, mode: str, caller: str = "", initial_topic: str = "", persona_override: str | None = None) -> Response:
    persona = normalize_persona(persona_override or request.query_params.get("persona") or request.query_params.get("agent"))
    host, _scheme = _request_host_and_scheme(request)
    safe_host = xml_escape(host, {'"': "&quot;"})
    safe_mode = xml_escape(mode, {'"': "&quot;"})
    safe_persona = xml_escape(persona, {'"': "&quot;"})
    ws_token = issue_ws_token()
    caller_param = ""
    if caller:
        safe_caller = xml_escape(caller.strip(), {'"': "&quot;"})
        caller_param = f'<Parameter name="caller" value="{safe_caller}" />'
    topic_param = ""
    if initial_topic:
        safe_topic = xml_escape(initial_topic.strip()[:240], {'"': "&quot;"})
        topic_param = f'<Parameter name="initial_topic" value="{safe_topic}" />'
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response><Connect>"
        f'<Stream url="wss://{safe_host}/ws">'
        f'<Parameter name="mode" value="{safe_mode}" />'
        f'<Parameter name="persona" value="{safe_persona}" />'
        f'<Parameter name="ws_token" value="{ws_token}" />'
        f"{caller_param}{topic_param}"
        "</Stream></Connect></Response>"
    )
    return Response(content=xml, media_type="application/xml")


def _build_switchboard_twiml(request: Request, caller: str = "") -> Response:
    host, scheme = _request_host_and_scheme(request)
    safe_host = xml_escape(host, {'"': "&quot;"})
    safe_scheme = xml_escape(scheme, {'"': "&quot;"})
    ws_token = issue_ws_token()
    caller_param = ""
    if caller:
        safe_caller = xml_escape(caller.strip(), {'"': "&quot;"})
        caller_param = f'<Parameter name="caller" value="{safe_caller}" />'
    base_url = f"{safe_scheme}://{safe_host}"
    sales_hint = xml_escape(brand_config.get_sales_agent_name(), {'"': "&quot;"})
    support_hint = xml_escape(brand_config.get_support_agent_name(), {'"': "&quot;"})
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response>"
        f'<Gather input="speech dtmf" numDigits="1" timeout="6" speechTimeout="auto" language="en-GB" '
        f'hints="sales, customer, delivery, quote, driver, drivers, driver support, courier, onboarding, one, two, {sales_hint}, {support_hint}" '
        f'action="{base_url}/twilio/route" method="POST">'
        f'<Play>{base_url}/audio/welcome.wav</Play>'
        "</Gather>"
        f'<Play>{base_url}/audio/transfer_alex.wav</Play>'
        f'<Connect><Stream url="wss://{safe_host}/ws">'
        '<Parameter name="mode" value="inbound" />'
        '<Parameter name="persona" value="alex" />'
        f'<Parameter name="ws_token" value="{ws_token}" />'
        f"{caller_param}"
        "</Stream></Connect>"
        "</Response>"
    )
    return Response(content=xml, media_type="application/xml")


def _busy_twiml() -> Response:
    domain = xml_escape(brand_config.get_company_domain())
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response>"
        '<Say language="en-GB">'
        "All our agents are currently on another call. "
        f"Please try again in a few minutes, or visit {domain} or message us on WhatsApp "
        "and we will be glad to help. Goodbye."
        "</Say>"
        "<Hangup/>"
        "</Response>"
    )
    return Response(content=xml, media_type="application/xml")


async def _handle_twilio_webhook(request: Request, mode: str) -> Response:
    if request.method == "POST":
        raw_body = (await request.body()).decode("utf-8", errors="replace")
        form = dict(parse_qsl(raw_body, keep_blank_values=True))
        _verify_twilio_request(request, form)
        caller = form.get("To", "") if mode == "outbound" else form.get("From", "")
    else:
        _verify_twilio_request(request, {})
        caller = request.query_params.get("To", "") if mode == "outbound" else request.query_params.get("From", "")

    if mode == "inbound" and STATE["active_calls"] >= MAX_CONCURRENT_CALLS:
        logger.warning(f"[BUSY] All {MAX_CONCURRENT_CALLS} lines busy; returning polite TwiML for caller={caller or 'unknown'}")
        return _busy_twiml()

    if mode == "inbound" and not _is_local_direct(request) and not _check_caller_rate_limit(caller):
        domain = xml_escape(brand_config.get_company_domain())
        logger.warning(f"[SECURITY] Rate-limited inbound caller={caller or 'unknown'}")
        rl_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            "<Response>"
            '<Say language="en-GB">Sorry, we have received too many calls from this number recently. '
            f"Please try again later or visit {domain}.</Say>"
            "<Hangup/>"
            "</Response>"
        )
        return Response(content=rl_xml, media_type="application/xml")

    explicit_persona = request.query_params.get("persona") or request.query_params.get("agent")
    if mode == "inbound":
        _schedule_incoming_prewarm()
    if mode == "inbound" and not explicit_persona:
        try:
            sw_on = leads_store.get_settings().get("switchboard_enabled", "1") == "1"
        except Exception:
            sw_on = True
        if sw_on and (receptionist.AUDIO_DIR / "welcome.wav").exists():
            return _build_switchboard_twiml(request, caller=caller)
    return _build_twiml(request, mode, caller=caller)


@app.api_route("/twilio/inbound", methods=["GET", "POST"])
async def twilio_inbound(request: Request):
    return await _handle_twilio_webhook(request, "inbound")


@app.api_route("/twilio/outbound", methods=["GET", "POST"])
async def twilio_outbound(request: Request):
    return await _handle_twilio_webhook(request, "outbound")


@app.api_route("/twilio/route", methods=["GET", "POST"])
async def twilio_route(request: Request):
    if request.method == "POST":
        raw_body = (await request.body()).decode("utf-8", errors="replace")
        form = dict(parse_qsl(raw_body, keep_blank_values=True))
        _verify_twilio_request(request, form)
        speech = form.get("SpeechResult", "")
        digits = form.get("Digits", "")
        caller = form.get("From", "")
    else:
        _verify_twilio_request(request, {})
        speech = request.query_params.get("SpeechResult", "")
        digits = request.query_params.get("Digits", "")
        caller = request.query_params.get("From", "")

    if STATE["active_calls"] >= MAX_CONCURRENT_CALLS:
        logger.warning(f"[BUSY] All {MAX_CONCURRENT_CALLS} lines busy at /twilio/route; returning polite TwiML")
        return _busy_twiml()

    persona = receptionist.classify_switchboard_route(speech, digits)
    logger.info(f"[SWITCHBOARD] route speech={speech!r} digits={digits!r} -> persona={persona}")
    host, scheme = _request_host_and_scheme(request)
    safe_host = xml_escape(host, {'"': "&quot;"})
    safe_scheme = xml_escape(scheme, {'"': "&quot;"})
    base_url = f"{safe_scheme}://{safe_host}"
    caller_param = f'<Parameter name="caller" value="{xml_escape(caller.strip(), {chr(34): "&quot;"})}" />' if caller else ""
    topic_param = f'<Parameter name="initial_topic" value="{xml_escape(speech.strip()[:240], {chr(34): "&quot;"})}" />' if speech.strip() else ""
    play_clip = f"transfer_{persona}.wav"
    ws_token = issue_ws_token()
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response>"
        f'<Play>{base_url}/audio/{play_clip}</Play>'
        f'<Connect><Stream url="wss://{safe_host}/ws">'
        '<Parameter name="mode" value="inbound" />'
        f'<Parameter name="persona" value="{persona}" />'
        f'<Parameter name="ws_token" value="{ws_token}" />'
        f"{caller_param}{topic_param}"
        "</Stream></Connect>"
        "</Response>"
    )
    return Response(content=xml, media_type="application/xml")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    if STATE["active_calls"] >= MAX_CONCURRENT_CALLS:
        logger.warning(f"[SECURITY] Rejected /ws: concurrency cap ({MAX_CONCURRENT_CALLS}) reached")
        await websocket.close(code=1013)
        return
    STATE["active_calls"] += 1
    try:
        await run_twilio_call(
            websocket,
            require_ws_token=(not _is_ws_local_direct(websocket)),
            ws_token_validator=verify_ws_token,
        )
    finally:
        STATE["active_calls"] = max(0, STATE["active_calls"] - 1)


class OutboundCallRequest(BaseModel):
    to: str
    persona: str = "alex"


@app.post("/call")
async def trigger_outbound_call(body: OutboundCallRequest, request: Request):
    token = os.getenv("VOICE_API_TOKEN", "").strip()
    auth_header = request.headers.get("authorization", "")
    authorized = _is_local_direct(request) or (
        bool(token) and hmac.compare_digest(auth_header, f"Bearer {token}")
    )
    if not authorized:
        logger.warning("[SECURITY] Rejected unauthorized POST /call")
        raise HTTPException(status_code=403, detail="Forbidden")

    account_sid = os.getenv("TWILIO_ACCOUNT_SID", "")
    auth_token = os.getenv("TWILIO_AUTH_TOKEN", "")
    from_number = brand_config.get_twilio_from_number()
    tunnel = get_tunnel_url()

    if not account_sid or not auth_token:
        raise HTTPException(status_code=500, detail="Missing TWILIO_ACCOUNT_SID or TWILIO_AUTH_TOKEN")
    if not tunnel:
        raise HTTPException(status_code=500, detail="Active tunnel URL not found in tunnel_url.txt")

    persona = normalize_persona(body.persona)
    twiml_url = f"{tunnel.rstrip('/')}/twilio/outbound?persona={persona}"

    from twilio.rest import Client

    client = Client(account_sid, auth_token)
    call = await asyncio.to_thread(
        client.calls.create,
        to=body.to,
        from_=from_number,
        url=twiml_url,
    )
    return JSONResponse({"ok": True, "call_sid": call.sid, "to": body.to, "from": from_number, "persona": persona})


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8096"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")
