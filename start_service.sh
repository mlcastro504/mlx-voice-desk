#!/usr/bin/env bash
set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

APP_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$APP_DIR"

log() {
  printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

rotate_log() {
  local file="$1"
  local max_bytes="$2"
  if [ -f "$file" ]; then
    local size
    size="$(stat -f%z "$file" 2>/dev/null || stat -c%s "$file" 2>/dev/null || echo 0)"
    if [ "$size" -gt "$max_bytes" ]; then
      mv -f "$file" "${file}.1"
      log "Rotated $file (${size} bytes -> ${file}.1)"
    fi
  fi
}

rotate_log "uvicorn.log" 10485760
rotate_log "launchd.log" 5242880

get_env_val() {
  local key="$1"
  local default_val="$2"
  local val=""
  if [ -f .env ]; then
    val="$(grep -E "^[[:space:]]*${key}=" .env | tail -n 1 | cut -d'=' -f2- | tr -d '\r' || true)"
  fi
  if [ -n "$val" ]; then
    printf '%s' "$val"
  else
    printf '%s' "$default_val"
  fi
}

PORT="$(get_env_val PORT 8096)"
OLLAMA_URL="$(get_env_val OLLAMA_URL http://127.0.0.1:11434)"
OLLAMA_URL="${OLLAMA_URL%/}"
OLLAMA_MODEL="$(get_env_val OLLAMA_MODEL gemma4:e4b)"
OLLAMA_MODELS_DIR="$(get_env_val OLLAMA_MODELS_DIR "")"
TWILIO_ACCOUNT_SID="$(get_env_val TWILIO_ACCOUNT_SID "")"
TWILIO_AUTH_TOKEN="$(get_env_val TWILIO_AUTH_TOKEN "")"
TWILIO_FROM_NUMBER="$(get_env_val TWILIO_FROM_NUMBER "")"
PUBLIC_URL="$(get_env_val PUBLIC_URL "")"
PUBLIC_URL="${PUBLIC_URL%/}"
CF_CONFIG_PATH="$(get_env_val CF_CONFIG_PATH "")"
CF_TUNNEL_NAME="$(get_env_val CF_TUNNEL_NAME "")"

UVICORN_PID=""
CF_PID=""
CLEANED_UP=0

cleanup() {
  if [ "$CLEANED_UP" -eq 1 ]; then
    return
  fi
  CLEANED_UP=1
  if [ -n "$CF_PID" ] && kill -0 "$CF_PID" 2>/dev/null; then
    log "Stopping cloudflared (PID $CF_PID)..."
    kill "$CF_PID" 2>/dev/null || true
    wait "$CF_PID" 2>/dev/null || true
  fi
  if [ -n "$UVICORN_PID" ] && kill -0 "$UVICORN_PID" 2>/dev/null; then
    log "Stopping uvicorn (PID $UVICORN_PID)..."
    kill "$UVICORN_PID" 2>/dev/null || true
    wait "$UVICORN_PID" 2>/dev/null || true
  fi
}

trap cleanup SIGTERM SIGINT EXIT

log "=== Starting MLX Voice Desk (port=$PORT, model=$OLLAMA_MODEL) ==="

# 0. Wait briefly for internet connectivity after reboot
for i in $(seq 1 30); do
  if curl -fsS --max-time 3 "https://api.postcodes.io/postcodes/M14BT" >/dev/null 2>&1 \
     || curl -fsS --max-time 3 "https://1.1.1.1" >/dev/null 2>&1; then
    log "Internet connectivity confirmed."
    break
  fi
  sleep 2
done

# 1. Optional custom Ollama models directory (e.g., external SSD)
if [ -n "$OLLAMA_MODELS_DIR" ]; then
  for i in $(seq 1 30); do
    if [ -d "$OLLAMA_MODELS_DIR" ]; then
      export OLLAMA_MODELS="$OLLAMA_MODELS_DIR"
      log "Using OLLAMA_MODELS=$OLLAMA_MODELS_DIR"
      break
    fi
    sleep 2
  done
fi

# 2. Verify Ollama serves the configured model
ollama_has_model() {
  local tags
  tags="$(curl -fsS --max-time 3 "${OLLAMA_URL}/api/tags" 2>/dev/null || true)"
  [ -n "$tags" ] && printf '%s' "$tags" | grep -qF "\"${OLLAMA_MODEL}\""
}

if ollama_has_model; then
  log "Ollama already serves '${OLLAMA_MODEL}'."
else
  log "WARNING: Ollama model '${OLLAMA_MODEL}' not currently listed at ${OLLAMA_URL}/api/tags."
  log "         Make sure Ollama is running and run: ollama pull ${OLLAMA_MODEL}"
fi

# 3. Clean up stale listeners on PORT
OLD_PIDS="$(lsof -ti :"$PORT" 2>/dev/null || true)"
if [ -n "$OLD_PIDS" ]; then
  echo "$OLD_PIDS" | xargs kill -9 2>/dev/null || true
  sleep 1
fi

# 4. Start FastAPI server
log "Starting uvicorn server on 127.0.0.1:${PORT}..."
.venv/bin/uvicorn server:app --host 127.0.0.1 --port "$PORT" >> uvicorn.log 2>&1 &
UVICORN_PID=$!
log "uvicorn PID: $UVICORN_PID"

MODELS_READY=0
for i in $(seq 1 90); do
  if ! kill -0 "$UVICORN_PID" 2>/dev/null; then
    log "ERROR: uvicorn exited prematurely during startup. Check uvicorn.log."
    exit 1
  fi
  HEALTH_JSON="$(curl -fsS --max-time 3 "http://127.0.0.1:${PORT}/health" 2>/dev/null || true)"
  if printf '%s' "$HEALTH_JSON" | grep -q '"models_loaded":true'; then
    log "All models loaded and ready."
    MODELS_READY=1
    break
  fi
  sleep 2
done

if [ "$MODELS_READY" -eq 0 ]; then
  log "WARNING: Timed out waiting for models_loaded:true — continuing so you can inspect uvicorn.log."
fi

# 5. Start Cloudflare tunnel if cloudflared is installed
rm -f cloudflared.log tunnel_url.txt tunnel_url.txt.tmp
TUNNEL_URL=""

if command -v cloudflared >/dev/null 2>&1; then
  if [ -n "$CF_CONFIG_PATH" ] && [ -f "$CF_CONFIG_PATH" ] && [ -n "$CF_TUNNEL_NAME" ] && [ -n "$PUBLIC_URL" ]; then
    log "Starting Cloudflare Named Tunnel '${CF_TUNNEL_NAME}' -> ${PUBLIC_URL}..."
    cloudflared tunnel --config "$CF_CONFIG_PATH" run "$CF_TUNNEL_NAME" > cloudflared.log 2>&1 &
    CF_PID=$!
    TUNNEL_URL="$PUBLIC_URL"
    for i in $(seq 1 20); do
      if curl -fsS --max-time 4 "${TUNNEL_URL}/health" 2>/dev/null | grep -q '"models_loaded":true'; then
        break
      fi
      sleep 1
    done
  else
    log "Starting Cloudflare quick tunnel for http://127.0.0.1:${PORT}..."
    cloudflared tunnel --url "http://127.0.0.1:${PORT}" --protocol http2 > cloudflared.log 2>&1 &
    CF_PID=$!
    for i in $(seq 1 45); do
      if ! kill -0 "$CF_PID" 2>/dev/null; then
        log "ERROR: cloudflared exited prematurely."
        break
      fi
      TUNNEL_URL="$(grep -oE 'https://[a-zA-Z0-9.-]+\.trycloudflare\.com' cloudflared.log | head -n 1 || true)"
      if [ -n "$TUNNEL_URL" ]; then
        break
      fi
      sleep 1
    done
  fi
else
  log "cloudflared not found — running locally at http://127.0.0.1:${PORT}"
fi

if [ -n "$TUNNEL_URL" ]; then
  printf '%s\n' "$TUNNEL_URL" > tunnel_url.txt.tmp
  mv tunnel_url.txt.tmp tunnel_url.txt
  log "Active Tunnel URL: $TUNNEL_URL"
fi

# 6. Optional Twilio VoiceUrl sync (only when credentials + phone + tunnel are present)
if [ -n "$TWILIO_ACCOUNT_SID" ] && [ -n "$TWILIO_AUTH_TOKEN" ] && [ -n "$TWILIO_FROM_NUMBER" ] && [ -n "$TUNNEL_URL" ]; then
  for attempt in 1 2 3; do
    log "Updating Twilio ${TWILIO_FROM_NUMBER} VoiceUrl (attempt ${attempt}/3)..."
    if TWILIO_TARGET_NUMBER="$TWILIO_FROM_NUMBER" .venv/bin/python - <<'PY'
import os
from pathlib import Path
from dotenv import load_dotenv
from twilio.rest import Client

load_dotenv(Path(".env"), override=True)
sid = os.environ["TWILIO_ACCOUNT_SID"]
tok = os.environ["TWILIO_AUTH_TOKEN"]
target = os.environ["TWILIO_TARGET_NUMBER"]
tunnel = Path("tunnel_url.txt").read_text(encoding="utf-8").strip().rstrip("/")
voice_url = f"{tunnel}/twilio/inbound"

client = Client(sid, tok)
nums = client.incoming_phone_numbers.list(phone_number=target)
if not nums:
    raise RuntimeError(f"Phone number {target} not found in Twilio account")
updated = nums[0].update(voice_url=voice_url, voice_method="POST")
print(f"Twilio {updated.phone_number} VoiceUrl -> {updated.voice_url} ({updated.voice_method})")
PY
    then
      break
    fi
    sleep 5
  done
else
  log "Twilio auto-sync skipped (configure TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM_NUMBER, and tunnel to enable)."
fi

log "=== MLX Voice Desk is live. Admin UI: http://127.0.0.1:${PORT}/admin ==="

ticks=0
tunnel_failures=0
while true; do
  if ! kill -0 "$UVICORN_PID" 2>/dev/null; then
    log "ERROR: uvicorn (PID $UVICORN_PID) exited unexpectedly."
    exit 1
  fi
  if [ -n "$CF_PID" ] && ! kill -0 "$CF_PID" 2>/dev/null; then
    log "ERROR: cloudflared (PID $CF_PID) exited unexpectedly."
    exit 1
  fi
  ticks=$((ticks + 1))
  if [ -n "$TUNNEL_URL" ] && { [ "$tunnel_failures" -gt 0 ] || [ $((ticks % 12)) -eq 0 ]; }; then
    if curl -fsS --max-time 8 "${TUNNEL_URL}/health" 2>/dev/null | grep -q '"models_loaded":true'; then
      tunnel_failures=0
    else
      tunnel_failures=$((tunnel_failures + 1))
      log "WARNING: Public tunnel health check failed (${tunnel_failures}/3) for ${TUNNEL_URL}."
      if [ "$tunnel_failures" -ge 3 ]; then
        log "ERROR: Public tunnel unreachable (3 consecutive checks); restarting stack..."
        exit 1
      fi
    fi
  fi
  sleep 15
done
