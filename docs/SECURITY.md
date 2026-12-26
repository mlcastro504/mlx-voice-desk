# Security Architecture & Hardening

`mlx-voice-desk` includes layered defenses across voice, web chat, WhatsApp, email, and the Admin Desk.

## 1. Prompt Injection & DLP (`voice_guard.py`)
- **Input scanning:** Detects instruction overrides, system-prompt extraction, secret probes, persona hijacking, and command/SQL injection before messages reach the LLM.
- **Per-call/session strikes & caps:** Tracks abusive attempts (`MAX_INJECTION_STRIKES=3`, `MAX_USER_TURNS=40`, `MAX_CALL_DURATION_S=600`) and politely terminates abusive calls or mutes repeat WhatsApp spammers for 1 hour.
- **Output DLP:** Scans streaming LLM output (with a 36-character lookahead buffer on voice) for leaked prompt markers, internal env var names, API token patterns, vendor names, and `/admin` URLs.
- **Strict URL allowlist:** Outbound emails and chat/WhatsApp replies only allow HTTPS URLs derived from your configured `COMPANY_WEBSITE`, app store URLs, `gov.uk/prove-right-to-work`, and `EXTRA_ALLOWED_URLS`. Any disallowed URL causes the AI-generated draft to be replaced by a safe deterministic template.
- **Untrusted speech isolation:** Receptionist `<Gather>` speech and WhatsApp profile names are sanitized (control chars and brackets stripped, truncated, scanned) before entering prompts.

## 2. Webhook & Transport Security
- **Twilio Voice:** Validates `X-Twilio-Signature` (`TWILIO_VALIDATE_SIGNATURE=1`) on non-loopback requests.
- **WebSocket `/ws`:** External connections require a single-use, 90-second HMAC token (`ws_token`) minted by Twilio webhook handlers.
- **WhatsApp Cloud API:** Validates `X-Hub-Signature-256` (`WHATSAPP_VALIDATE_SIGNATURE=1`) against `WHATSAPP_APP_SECRET` and deduplicates message IDs.
- **Web Chat:** Enforces strict CORS origins, payload length caps (1,000 chars), and per-IP + per-session rate limiting.
- **Admin Desk (`/admin`):** HttpOnly HMAC-signed cookie (`SameSite=Lax`, `Secure` on HTTPS), 5-attempt / 15-minute IP lockout, `Cache-Control: no-store`, CSP, `X-Frame-Options: DENY`, and `X-Content-Type-Options: nosniff`.
- **Health endpoint:** `/health` returns minimal status to public callers and detailed diagnostics only to direct loopback requests.

## 3. Outbound Email Safety
- Rejects CR/LF header injection on recipients and subjects.
- Auto-send emails are **OFF by default**, blocked on flagged calls, blocked for `web_chat`/`whatsapp`, and rate-limited (1 per recipient per 24h; 10 global per hour).
- All `.env`, `leads/`, `*.log`, and customized `knowledge/{sales,support}.md` files are excluded via `.gitignore`.

## 4. Production Checklist
- [ ] Generate strong random values for `ADMIN_PASSWORD`, `ADMIN_SESSION_SECRET`, `VOICE_API_TOKEN`, and `WHATSAPP_VERIFY_TOKEN`.
- [ ] Keep `TWILIO_VALIDATE_SIGNATURE=1` and `WHATSAPP_VALIDATE_SIGNATURE=1`.
- [ ] Put the service behind HTTPS (Cloudflare Named Tunnel recommended).
- [ ] Never expose Ollama port `11434` directly to the public internet.
- [ ] Bind `uvicorn` to `127.0.0.1` only.
