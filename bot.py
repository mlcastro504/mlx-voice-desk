"""Pipecat voice call pipeline: Twilio WebSocket + Silero VAD + Smart Turn v3 + Parakeet + Ollama + ZONOS3/Kokoro."""
from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import WebSocket
from loguru import logger

from pipecat.audio.turn.smart_turn.base_smart_turn import SmartTurnParams
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import EndFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.turns.user_mute.mute_until_first_bot_complete_user_mute_strategy import (
    MuteUntilFirstBotCompleteUserMuteStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies

import brand_config
from dictation import DictationTurnTracker, SegmentStore
from leads_store import save_call_lead
from prompts import build_greeting_text, build_system_prompt, get_persona_info, normalize_persona
from services import (
    DEFAULT_KOKORO_MODEL,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_PARAKEET_MODEL,
    DEFAULT_TTS_ENGINE,
    DEFAULT_ZONOS_MODEL,
    DEFAULT_ZONOS_REF_AUDIO,
    CallIdleGuard,
    KokoroMLXTTSService,
    OllamaDirectLLMService,
    ParakeetMLXSTTService,
    TelephonyNoiseGateProcessor,
    VoiceDeskTurnStopStrategy as TurnAnalyzerUserTurnStopStrategy,
    Zonos3MLXTTSService,
)
import voice_config
import voice_guard

BASE_DIR = Path(__file__).resolve().parent
CALL_LOG = BASE_DIR / "calls.log"
_LEAD_TASKS: set[asyncio.Task] = set()


def log_call(call_id: str, msg: str) -> None:
    ts = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    with open(CALL_LOG, "a", encoding="utf-8") as f:
        f.write(f"{ts} [{call_id}] {msg}\n")


async def _read_twilio_start(websocket: WebSocket) -> tuple[str, str, dict[str, str]]:
    """Consume Twilio's initial 'connected' and 'start' messages to extract SIDs and customParameters."""
    stream_sid = ""
    call_sid = ""
    custom_params: dict[str, str] = {}

    for _ in range(10):
        raw = await websocket.receive_text()
        data = json.loads(raw)
        event = data.get("event")
        if event == "connected":
            continue
        if event == "start":
            start = data.get("start") or {}
            stream_sid = start.get("streamSid") or data.get("streamSid") or ""
            call_sid = start.get("callSid") or ""
            custom_params = start.get("customParameters") or {}
            break
    return stream_sid, call_sid, custom_params


async def run_twilio_call(
    websocket: WebSocket,
    *,
    require_ws_token: bool = False,
    ws_token_validator=None,
) -> None:
    await websocket.accept()
    t_start = time.monotonic()

    try:
        async with asyncio.timeout(5.0):
            stream_sid, call_sid, custom_params = await _read_twilio_start(websocket)
    except Exception as exc:
        logger.warning(f"[SECURITY] Closing /ws before start frame: {type(exc).__name__}: {exc}")
        try:
            await websocket.close(code=1008)
        except Exception:
            pass
        return

    if require_ws_token:
        ws_token = custom_params.get("ws_token")
        if not callable(ws_token_validator) or not ws_token_validator(ws_token):
            logger.warning("[SECURITY] Rejected unauthorized external /ws connection")
            try:
                await websocket.close(code=1008)
            except Exception:
                pass
            return

    persona = normalize_persona(custom_params.get("persona") or custom_params.get("agent"))
    mode = (custom_params.get("mode") or "inbound").strip().lower()
    caller = (custom_params.get("caller") or "").strip()
    initial_topic = (custom_params.get("initial_topic") or "").strip()
    p_info = get_persona_info(persona)
    cid = call_sid or stream_sid or f"call-{int(time.time())}"

    logger.info(
        f"Twilio call started cid={cid} stream={stream_sid} persona={persona} mode={mode} "
        f"caller={caller or 'unknown'} topic={initial_topic!r}"
    )
    log_call(cid, f"Call started persona={persona} mode={mode} caller={caller or 'unknown'} stream={stream_sid}")

    serializer = TwilioFrameSerializer(
        stream_sid=stream_sid,
        call_sid=call_sid or None,
        account_sid=os.getenv("TWILIO_ACCOUNT_SID", ""),
        auth_token=os.getenv("TWILIO_AUTH_TOKEN", ""),
    )

    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,
            serializer=serializer,
        ),
    )

    segment_store = SegmentStore()
    stt = ParakeetMLXSTTService(
        model_id=os.getenv("PARAKEET_MODEL", DEFAULT_PARAKEET_MODEL),
        sample_rate=None,
        segment_store=segment_store,
    )

    def _retranscribe(audio: bytes) -> str:
        from services import transcribe_pcm16_sync

        text, _ms = transcribe_pcm16_sync(audio, 16000, os.getenv("PARAKEET_MODEL", DEFAULT_PARAKEET_MODEL))
        return text

    dictation_tracker = DictationTurnTracker(
        segment_store,
        _retranscribe,
        grace_secs=float(os.getenv("DICTATION_GRACE_SECS", "1.5")),
        complete_grace_secs=float(os.getenv("DICTATION_COMPLETE_GRACE_SECS", "0.3")),
        announce_grace_secs=float(os.getenv("DICTATION_ANNOUNCE_GRACE_SECS", "1.5")),
    )

    call_guard = voice_guard.VoiceCallGuard(
        persona=persona,
        max_strikes=int(os.getenv("MAX_INJECTION_STRIKES", "3")),
        max_turns=int(os.getenv("MAX_USER_TURNS", "40")),
    )
    if initial_topic:
        _clean_topic, topic_flag = voice_guard.sanitize_untrusted_topic(initial_topic)
        if topic_flag:
            call_guard.record_flag(f"reception_topic:{topic_flag}")

    llm = OllamaDirectLLMService(
        model=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        base_url=os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL),
        persona=persona,
        call_guard=call_guard,
    )

    vcfg = voice_config.get_agent_voice_config(persona)
    acfg = voice_config.get_audio_config()
    if vcfg["engine"] == "kokoro":
        fallback_voice = "bm_george" if p_info["gender"] == "m" else "bf_emma"
        tts = KokoroMLXTTSService(
            voice_en=vcfg["voice"],
            voice_es=p_info["voice_es"],
            fallback_voice=fallback_voice,
            speed=vcfg["speed"],
            model_id=os.getenv("KOKORO_MODEL", DEFAULT_KOKORO_MODEL),
            sample_rate=24000,
        )
    else:
        tts = Zonos3MLXTTSService(
            voice_en=vcfg["voice"],
            voice_es=p_info.get("zonos_es", "rodrigo"),
            ref_audio=os.getenv("ZONOS_REF_AUDIO", DEFAULT_ZONOS_REF_AUDIO) or None,
            speed=vcfg["speed"],
            temperature=vcfg["temperature"],
            top_p=vcfg["top_p"],
            repetition_penalty=vcfg["repetition_penalty"],
            model_id=os.getenv("ZONOS_MODEL", DEFAULT_ZONOS_MODEL),
            sample_rate=44100,
        )

    context = LLMContext(
        messages=[
            {
                "role": "system",
                "content": build_system_prompt(persona, mode, caller_phone=caller, initial_topic=initial_topic),
            },
        ]
    )

    idle_guard = CallIdleGuard(first_timeout_secs=25.0, hangup_timeout_secs=15.0)

    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=SileroVADAnalyzer(params=VADParams(confidence=0.58, start_secs=0.20, stop_secs=0.22, min_volume=0.35)),
            user_mute_strategies=[MuteUntilFirstBotCompleteUserMuteStrategy()],
            user_turn_stop_timeout=float(os.getenv("USER_TURN_STOP_TIMEOUT", "1.5")),
            user_turn_strategies=UserTurnStrategies(
                stop=[
                    TurnAnalyzerUserTurnStopStrategy(
                        turn_analyzer=LocalSmartTurnAnalyzerV3(params=SmartTurnParams(stop_secs=acfg["smart_turn_stop_secs"]))
                    )
                ]
            ),
        ),
    )

    pipeline = Pipeline(
        [
            transport.input(),
            TelephonyNoiseGateProcessor(
                rms_threshold=acfg["noise_gate_rms_threshold"],
                hang_secs=0.45,
                wet=acfg["noise_gate_wet"],
            ),
            stt,
            user_aggregator,
            dictation_tracker,
            llm,
            idle_guard,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=16000,
            audio_out_sample_rate=8000,
            enable_metrics=True,
            enable_usage_metrics=False,
        ),
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(_transport, _client):
        greeting = build_greeting_text(persona, mode)
        log_call(cid, f"Greeting: {greeting}")
        frame = TTSSpeakFrame(text=greeting, append_to_context=True)
        try:
            frame.interruptible = False
        except Exception:
            pass
        await task.queue_frames([frame])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport, _client):
        await task.cancel()

    max_call_s = max(60, int(os.getenv("MAX_CALL_DURATION_S", "600")))

    async def _duration_watchdog() -> None:
        domain = brand_config.get_company_domain()
        try:
            await asyncio.sleep(max(1, max_call_s - 15))
            call_guard.record_flag("max_duration_reached")
            logger.warning(f"[SECURITY][VOICE_GUARD] Max call duration ({max_call_s}s) reached for {cid}")
            await task.queue_frames(
                [
                    TTSSpeakFrame(
                        text=(
                            f"We're reaching our call time limit for today — please visit {domain} "
                            "or reply to our email and we'll be happy to keep helping. Goodbye!"
                        )
                    ),
                    EndFrame(),
                ]
            )
        except asyncio.CancelledError:
            pass

    watchdog_task = asyncio.create_task(_duration_watchdog())
    runner = PipelineRunner(handle_sigint=False, force_gc=True)
    try:
        await runner.run(task)
    except Exception as exc:
        logger.error(f"Pipeline error for {cid}: {exc}")
        log_call(cid, f"Pipeline error: {exc}")
    finally:
        watchdog_task.cancel()
        dur = time.monotonic() - t_start
        logger.info(f"Twilio call ended cid={cid} duration={dur:.1f}s flags={call_guard.flags}")
        log_call(cid, f"Call ended duration={dur:.1f}s flags={call_guard.flags}")
        try:
            final_msgs = list(context.get_messages() if hasattr(context, "get_messages") else context.messages)
            lead_task = asyncio.create_task(
                save_call_lead(
                    call_id=cid,
                    caller=caller,
                    persona=persona,
                    mode=mode,
                    duration_s=dur,
                    messages=final_msgs,
                    ollama_url=os.getenv("OLLAMA_URL", DEFAULT_OLLAMA_URL),
                    ollama_model=os.getenv("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
                    security_flags=list(call_guard.flags),
                )
            )
            _LEAD_TASKS.add(lead_task)
            lead_task.add_done_callback(_LEAD_TASKS.discard)
        except Exception as exc:
            logger.warning(f"[LEADS] could not schedule lead save for {cid}: {exc}")
