# Twilio Voice Switchboard Setup

This guide connects a Twilio phone number to `mlx-voice-desk` for real-time inbound and outbound AI calls.

## 1. Prerequisites
- A Twilio account and a voice-capable phone number (e.g. UK `+44` number).
- A public HTTPS URL reaching your local server on port `8096` (either a Cloudflare Named Tunnel or the quick tunnel started automatically by `./start_service.sh`).

## 2. Configure `.env`
Set the following values in your `.env`:
```env
TWILIO_ACCOUNT_SID=ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
TWILIO_AUTH_TOKEN=your_twilio_auth_token
TWILIO_FROM_NUMBER=+442079460000
TWILIO_VALIDATE_SIGNATURE=1
VOICE_API_TOKEN=generate-a-long-random-token
```

> **Security:** Keep `TWILIO_VALIDATE_SIGNATURE=1` in production so only signed Twilio webhook requests are accepted. External `/ws` Media Stream connections also require a single-use HMAC `ws_token` issued automatically by `/twilio/inbound`, `/twilio/outbound`, and `/twilio/route`.

## 3. Configure Webhooks in Twilio Console
1. Go to **Phone Numbers → Manage → Active numbers** and click your number.
2. Under **Voice Configuration → A call comes in**:
   - Webhook: `https://YOUR_PUBLIC_HOST/twilio/inbound`
   - Method: `POST`
3. Save. If you run `./start_service.sh`, it automatically syncs `VoiceUrl` to your active tunnel URL on startup.

## 4. Switchboard Flow
1. Caller dials in → `/twilio/inbound` plays `welcome.wav` (generated automatically on first startup using `ZONOS3-Mini` voice `imogen`).
2. Caller presses `1` / says *sales* → `/twilio/route` plays `transfer_alex.wav` and connects to your Sales persona (`alex`).
3. Caller presses `2` / says *driver* → `/twilio/route` plays `transfer_sam.wav` and connects to your Support persona (`sam`).
4. You can toggle the switchboard on or off live from `/admin` → **Conocimiento y Ajustes**.

## 5. Outbound Calls
Trigger an outbound call locally (or remotely with `Authorization: Bearer $VOICE_API_TOKEN`):
```bash
curl -X POST http://127.0.0.1:8096/call \
  -H "Content-Type: application/json" \
  -d '{"to": "+447700900123", "persona": "alex"}'
```
You can also click **Llamar de vuelta** directly inside any conversation card in `/admin`.
