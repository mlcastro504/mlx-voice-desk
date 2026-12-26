#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_DIR"

echo "=== MLX Voice Desk Installer ==="

ARCH="$(uname -m)"
if [ "$ARCH" != "arm64" ]; then
  echo "WARNING: Detected architecture '$ARCH'. This stack is optimized for Apple Silicon (arm64) Macs."
fi

# 1. Locate Python 3.11+
PYTHON_BIN=""
for cand in python3.12 python3.11 python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    VER="$("$cand" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    MAJ="${VER%%.*}"
    MIN="${VER##*.}"
    if [ "$MAJ" -ge 3 ] && [ "$MIN" -ge 11 ]; then
      PYTHON_BIN="$(command -v "$cand")"
      break
    fi
  fi
done

if [ -z "$PYTHON_BIN" ]; then
  echo "ERROR: Python 3.11 or newer is required. Install it via: brew install python@3.12"
  exit 1
fi
echo "Using Python: $PYTHON_BIN ($("$PYTHON_BIN" --version))"

# 2. Create virtual environment & install dependencies
if [ ! -d ".venv" ]; then
  echo "Creating virtual environment in .venv/..."
  "$PYTHON_BIN" -m venv .venv
fi

echo "Installing Python dependencies..."
.venv/bin/python -m pip install --upgrade pip wheel
.venv/bin/pip install -r requirements.txt

# 3. Download lightweight ONNX audio models (GTCRN denoiser + WeSpeaker voiceprint)
mkdir -p models
GTCRN_PATH="models/gtcrn_simple.onnx"
WESPEAKER_PATH="models/wespeaker_en_voxceleb_resnet34.onnx"

GTCRN_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx"
WESPEAKER_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx"

download_if_missing() {
  local dest="$1"
  local url="$2"
  local label="$3"
  if [ -f "$dest" ] && [ "$(wc -c < "$dest")" -gt 10000 ]; then
    echo "Model already present: $dest"
    return 0
  fi
  echo "Downloading $label..."
  if curl -fL --retry 3 --retry-delay 2 -o "${dest}.tmp" "$url"; then
    mv "${dest}.tmp" "$dest"
    echo "Saved $dest"
  else
    rm -f "${dest}.tmp"
    echo "WARNING: Could not download $label from $url"
    echo "         You can manually place it at $dest later."
  fi
}

download_if_missing "$GTCRN_PATH" "$GTCRN_URL" "GTCRN neural speech denoiser (~0.5 MB)"
download_if_missing "$WESPEAKER_PATH" "$WESPEAKER_URL" "WeSpeaker foreground voiceprint model (~26 MB)"

# 4. Seed local config and editable knowledge bases
if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "Created .env from .env.example — edit it before starting!"
else
  echo ".env already exists (leaving untouched)."
fi

mkdir -p knowledge audio_prompts leads
if [ ! -f "knowledge/sales.md" ] && [ -f "knowledge/sales.example.md" ]; then
  cp knowledge/sales.example.md knowledge/sales.md
  echo "Seeded knowledge/sales.md from knowledge/sales.example.md"
fi
if [ ! -f "knowledge/support.md" ] && [ -f "knowledge/support.example.md" ]; then
  cp knowledge/support.example.md knowledge/support.md
  echo "Seeded knowledge/support.md from knowledge/support.example.md"
fi

# 5. Check external CLI dependencies
echo ""
echo "Checking external tools:"
if command -v ollama >/dev/null 2>&1; then
  echo "  [OK] ollama found ($(ollama --version 2>/dev/null || echo 'installed'))"
else
  echo "  [MISSING] ollama — install from https://ollama.com or: brew install ollama"
fi

if command -v cloudflared >/dev/null 2>&1; then
  echo "  [OK] cloudflared found"
else
  echo "  [OPTIONAL] cloudflared — install via: brew install cloudflared"
fi

echo ""
echo "=== Setup complete ==="
echo "Next steps:"
echo "  1. Pull an Ollama model, e.g.:  ollama pull gemma4:e4b"
echo "  2. Edit .env with your brand, ADMIN_PASSWORD, and API keys."
echo "  3. Start the server:            ./start_service.sh"
echo "     (or local only:              .venv/bin/uvicorn server:app --host 127.0.0.1 --port 8096)"
echo "  4. Open the Admin Desk:         http://127.0.0.1:8096/admin"
