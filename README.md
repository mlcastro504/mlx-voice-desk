# MLX Voice Desk

![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)
![Platform: Apple Silicon](https://img.shields.io/badge/Platform-Apple%20Silicon%20(arm64)-0f172a.svg)
![Python: 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)
![Status: Production-Proven](https://img.shields.io/badge/Status-Production--Proven-10b981.svg)

A self-hosted, real-time omnichannel AI voice, web chat, and WhatsApp operations desk built natively for **Apple Silicon (MLX)** — running **battle-tested in daily production** for a UK logistics operation with real phone calls, live website chat, and WhatsApp Business automation on a single Mac mini.

Rebrand everything (`COMPANY_NAME`, agents, phone numbers, app links, allowed domains) in `.env` without editing a line of Python.

![mlx-voice-desk Architecture](docs/architecture.png)

---

## Key Features

- **Real-time AI phone switchboard (Twilio Media Streams + Pipecat):** British receptionist (`bf_alice` via Kokoro by default, customizable) routes callers by speech (with TwiML `hints`) or DTMF (`1` Sales / `2` Support) to distinct AI personas (`Alex` / `Sam`).
- **Live Voice & Audio Studio (`/admin`):** Switch TTS engine (`ZONOS3-Mini` / `Kokoro`), native voice, speed, prosody (`temperature`, `top_p`, `repetition_penalty`), incoming-call pre-warming, noise-gate sensitivity, and custom receptionist scripts right from the browser — with 1-click WAV audio previews and **zero server restart required**.
- **Apple Silicon MLX speech pipeline (zero per-minute STT/TTS fees):**
  - **GTCRN** real-time neural speech denoising + **WeSpeaker** foreground voiceprint focus to reject distant TV/background voices.
  - **Silero VAD** + **Smart Turn v3.2** for natural barge-in and conversational pacing.
  - **Parakeet TDT 0.6B v3 (MLX)** primary STT + **Whisper large-v3-turbo (MLX)** automatic second pass for UK postcode dictation.
  - **ZONOS3-Mini (44.1 kHz streaming, ~340 ms TTFA with incoming-call pre-warming)** or lighter **Kokoro-82M** TTS, with instant cancellation on interruption. Skips preloading unused Kokoro at startup to save RAM.
  - **Dictation turn tracker** built for noisy 8 kHz phone lines: patiently holds pauses during dictated UK phone numbers, NATO/everyday-word postcodes (verified live via Postcodes.io), and email addresses.
- **Omnichannel shared brain (one Markdown KB per department):**
  - **Phone:** Twilio WebSocket `/ws`
  - **Web Chat:** Embeddable CORS-protected widget API (`POST /api/chat`)
  - **WhatsApp Business Cloud API:** Webhook (`GET/POST /whatsapp/webhook`) with automatic Sales ↔ Support handoff
- **Bilingual Admin Desk (`/admin`):** Password-protected Spanish UI for managing English calls, chats, and WhatsApp threads side by side — with AI-assisted Spanish → British English email drafts (Resend), 1-click WhatsApp reply, outbound callback, live KB editing, and channel tabs.
- **Defense-in-depth security (`voice_guard.py`):** Prompt-injection detection, strike/turn caps, DLP output scanning, strict brand URL allowlisting, header-injection guards, HMAC webhook verification, and single-use WebSocket tokens.

---

## Architecture

```mermaid
flowchart LR
    P[Twilio Voice\n8 kHz Media Stream] --> F[FastAPI Server\nserver.py]
    W[Website Widget\nPOST /api/chat] --> F
    WA[WhatsApp Cloud API\n/whatsapp/webhook] --> F

    subgraph Voice["Real-Time Voice Pipeline (Apple Silicon MLX)"]
        F --> G[GTCRN Denoiser +\nWeSpeaker Focus]
        G --> V[Silero VAD +\nSmart Turn v3.2]
        V --> STT[Parakeet-MLX STT +\nWhisper-MLX 2nd Pass]
        STT --> D[Dictation Tracker\nPhones / Postcodes / Email]
        D --> LLM[Ollama LLM\nthink: false]
        LLM --> TTS[ZONOS3-Mini / Kokoro\nStreaming TTS]
        TTS --> P
    end

    W --> LLM
    WA --> LLM
    F --> DB[(SQLite leads.db\n+ JSONL / Markdown)]
    F --> ADMIN[Bilingual Admin Desk\n/admin]
    ADMIN --> MAIL[Resend Email +\n1-Click WhatsApp Reply]
```

---

## Measured Latencies (Apple Silicon)

Measured in live UK telephony production on an Apple Silicon Mac (12-core M-series, 16 GB unified memory):

| Stage | Component | Typical Latency |
| --- | --- | --- |
| STT (primary) | `parakeet-tdt-0.6b-v3` (MLX) | ~150 ms |
| STT (postcode 2nd pass) | `whisper-large-v3-turbo` (MLX) | ~300 ms (postcode turns only) |
| LLM first token | Ollama (`think: false`, warm) | ~350–650 ms |
| TTS first audio | `ZONOS3-Mini` (streaming MLX) | ~130 ms |
| Turn stop threshold | Smart Turn v3.2 | ~0.85 s |
| **End-to-end reply** | **Caller stops → agent speaks** | **~1.1–1.6 s** |

---

## Hardware & Capacity Recommendations

| Setup | Recommended Hardware | Concurrent Voice Calls | Notes |
| --- | --- | --- | --- |
| **Minimum / Production Baseline** | Apple Silicon Mac (M1/M2/M3/M4, **16 GB** unified memory) | **1–2 optimal** (up to **4** via `MAX_CONCURRENT_CALLS=4`) | ~3.8–4.6 GB RAM steady-state for the voice stack + lightweight/cloud Ollama model. |
| **Heavy Local LLM / Higher Volume** | Apple Silicon Mac (**24–32 GB+** unified memory) | **4+** | Headroom for larger local LLMs alongside MLX STT/TTS models. |

> **Why voice concurrency caps at ~4 on a single Mac:** Parakeet STT, Whisper 2nd-pass, and ZONOS3/Kokoro TTS serialize GPU calls through a shared `MLX_LOCK` so Metal kernels never race. Web Chat (`POST /api/chat`) and WhatsApp (`POST /whatsapp/webhook`) **do not acquire `MLX_LOCK`**, so they scale independently without competing with live phone calls.

If all voice lines are occupied, `/twilio/inbound` and `/twilio/route` automatically play a polite busy message pointing callers to your website or WhatsApp.

---

## 5-Minute Quickstart

### Prerequisites
- macOS on Apple Silicon (`arm64`)
- Python 3.11+ (`brew install python@3.12`)
- [Ollama](https://ollama.com) (`brew install ollama`)
- Optional: `cloudflared` (`brew install cloudflared`) for public webhooks

### 1. Clone & install
```bash
git clone https://github.com/<your-username>/mlx-voice-desk.git
cd mlx-voice-desk
./install.sh
```
`./install.sh` creates `.venv`, installs dependencies, downloads the lightweight ONNX denoiser/voiceprint models (`gtcrn_simple.onnx` and `wespeaker_en_voxceleb_resnet34.onnx`), copies `.env.example` → `.env`, and seeds editable `knowledge/sales.md` and `knowledge/support.md`.

### 2. Pull an Ollama model & configure `.env`
```bash
ollama pull gemma4:e4b
```
Edit `.env` to set your brand name, agents, `ADMIN_PASSWORD`, `ADMIN_SESSION_SECRET`, and any integrations (Twilio, WhatsApp, Resend).

### 3. Start the desk
```bash
# Supervised mode (auto-starts FastAPI + Cloudflare tunnel + optional Twilio sync)
./start_service.sh

# Or local-only development server
.venv/bin/uvicorn server:app --host 127.0.0.1 --port 8096
```
Open **`http://127.0.0.1:8096/admin`** and sign in with `ADMIN_PASSWORD`.

---

## Auto-Start on macOS (`launchd`)

1. Copy `launchd/com.example.mlx-voice-desk.plist.template` to `~/Library/LaunchAgents/com.example.mlx-voice-desk.plist`.
2. Replace `__REPO_DIR__` with the absolute path to your clone and `__USER_HOME__` with `$HOME`.
3. Load the agent:
   ```bash
   launchctl load -w ~/Library/LaunchAgents/com.example.mlx-voice-desk.plist
   ```

---

## Documentation

- [Twilio Voice Switchboard Setup](docs/TWILIO_SETUP.md)
- [WhatsApp Business Cloud API Setup](docs/WHATSAPP_SETUP.md)
- [Website Chat Widget Integration](docs/WEB_CHAT_WIDGET.md)
- [Security Architecture & Hardening](docs/SECURITY.md)

---

## Repository Layout

```text
mlx-voice-desk/
├── brand_config.py            # Dynamic white-label config driven by .env
├── voice_config.py            # Live Voice & Audio Studio allowlist, defaults & clamping
├── server.py                  # FastAPI entrypoint, Twilio webhooks, /ws, /health
├── bot.py                     # Pipecat real-time call pipeline
├── services.py                # Parakeet STT, ZONOS3/Kokoro TTS, GTCRN, WeSpeaker, Ollama LLM
├── dictation.py               # UK phone / postcode / email dictation tracker
├── postcodes.py               # Async Postcodes.io validator with LRU cache
├── whisper_pc.py              # MLX Whisper large-v3-turbo postcode 2nd pass
├── receptionist.py            # British receptionist WAV switchboard
├── prompts.py                 # Voice, chat, and WhatsApp personas & prompts
├── voice_guard.py             # Prompt-injection, DLP, and URL allowlist guards
├── leads_store.py             # SQLite omnichannel store + Resend hooks
├── mailer.py                  # Resend email sender + bilingual reply composer
├── chat_routes.py             # Public CORS-protected POST /api/chat
├── whatsapp_routes.py         # Meta WhatsApp Cloud API webhook + handoff
├── admin_routes.py            # Password-protected /admin API & UI routes
├── static/admin.html          # Bilingual Omnichannel Admin Desk
├── static/avatars/            # Generic demo SVG avatars (alex.svg, sam.svg)
├── knowledge/*.example.md     # Example Markdown knowledge bases
├── docs/                      # Setup & security guides
└── tests/                     # Unit tests (desk, chat, whatsapp, security)
```

---

## Author & License

Created by **Milton Castro**.

Released under the [MIT License](LICENSE) — free to use, modify, and self-host for personal or commercial projects.
