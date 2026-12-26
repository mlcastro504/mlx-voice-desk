"""Custom Pipecat services for Apple Silicon MLX (Parakeet STT, Kokoro TTS) and Ollama."""
from __future__ import annotations

import asyncio
import io
import json
import os
import re
import tempfile
from pathlib import Path
import threading
import time
import wave
from collections.abc import AsyncGenerator
from typing import Any

import httpx
import numpy as np
from loguru import logger

import brand_config
import voice_guard
from dictation import strip_annotation

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    EndFrame,
    ErrorFrame,
    Frame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
    TranscriptionFrame,
    TranscriptionFinalizedFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.frames.frames import InputAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.llm_service import LLMService
from pipecat.services.settings import LLMSettings, STTSettings, TTSSettings
from pipecat.services.stt_service import SegmentedSTTService
from pipecat.services.tts_service import TTSService
from pipecat.utils.time import time_now_iso8601

# Serialize Metal/MLX GPU operations across STT and TTS so they never race on Apple Silicon.
MLX_LOCK = threading.Lock()

_PARAKEET_MODEL: Any = None
_PARAKEET_MODEL_ID: str = ""
_KOKORO_MODEL: Any = None
_KOKORO_MODEL_ID: str = ""
_ZONOS_MODEL: Any = None
_ZONOS_MODEL_ID: str = ""
_LAST_TTS_MONOTONIC: float = 0.0


def last_tts_idle_secs() -> float:
    """Seconds since TTS last synthesized audio (large value if never run)."""
    if _LAST_TTS_MONOTONIC <= 0.0:
        return 1e9
    return max(0.0, time.monotonic() - _LAST_TTS_MONOTONIC)


def pcm16_to_wav_bytes(pcm16: bytes, sample_rate: int) -> bytes:
    """Wrap mono 16-bit PCM bytes in a WAV container in memory."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16)
    return buf.getvalue()

DEFAULT_PARAKEET_MODEL = os.getenv("PARAKEET_MODEL", "mlx-community/parakeet-tdt-0.6b-v3")
DEFAULT_KOKORO_MODEL = os.getenv("KOKORO_MODEL", "mlx-community/Kokoro-82M-bf16")
DEFAULT_TTS_ENGINE = os.getenv("TTS_ENGINE", "zonos3").strip().lower()
DEFAULT_ZONOS_MODEL = os.getenv("ZONOS_MODEL", "mlx-community/ZONOS3-Mini")
DEFAULT_ZONOS_REF_AUDIO = os.getenv("ZONOS_REF_AUDIO", "").strip()
DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma4:e4b")

_SPANISH_CHARS_RE = re.compile(r"[áéíóúüñ¿¡]", re.IGNORECASE)
_SPANISH_WORDS_RE = re.compile(
    r"\b(hola|buenos|buenas|gracias|necesito|quiero|puedo|puede|pueden|tengo|tiene|"
    r"mudanza|furgoneta|espa[n\u00f1]ol|ayuda|ayudo|ayudar|ma[n\u00f1]ana|usted|ustedes|"
    r"claro|mucho|gusto|tambi[e\u00e9]n|d[i\u00ed]game|dices|dice|cu[a\u00e1]l|c[o\u00f3]mo|qu[e\u00e9]|"
    r"para|pero|con|los|las|del|una|uno|por|favor|recogida|entrega|c[o\u00f3]digos|postales|"
    r"nombre|mover|trasladar|desde|hasta|zonas|servicio|s[i\u00ed]|soy|estoy|hablo|llamo)\b",
    re.IGNORECASE,
)
_ENGLISH_WORDS_RE = re.compile(
    r"\b(the|and|you|your|is|are|to|of|for|with|that|this|what|can|do|does|we|our|have|from|please|thanks|hello|hi)\b",
    re.IGNORECASE,
)
_MARKDOWN_STRIP_RE = re.compile(r"[*_\x60#~>|]+")


def looks_spanish(text: str) -> bool:
    es = len(_SPANISH_WORDS_RE.findall(text))
    en = len(_ENGLISH_WORDS_RE.findall(text))
    if _SPANISH_CHARS_RE.search(text) and es >= en:
        return True
    return es >= 2 and es > en


def load_parakeet_model(model_id: str = DEFAULT_PARAKEET_MODEL) -> Any:
    global _PARAKEET_MODEL, _PARAKEET_MODEL_ID
    with MLX_LOCK:
        if _PARAKEET_MODEL is None or _PARAKEET_MODEL_ID != model_id:
            from parakeet_mlx import from_pretrained

            t0 = time.perf_counter()
            logger.info(f"Loading Parakeet MLX model: {model_id}")
            _PARAKEET_MODEL = from_pretrained(model_id)
            _PARAKEET_MODEL_ID = model_id
            logger.info(f"Parakeet MLX loaded in {(time.perf_counter() - t0)*1000:.0f} ms")
        return _PARAKEET_MODEL


def load_kokoro_model(model_id: str = DEFAULT_KOKORO_MODEL) -> Any:
    global _KOKORO_MODEL, _KOKORO_MODEL_ID
    with MLX_LOCK:
        if _KOKORO_MODEL is None or _KOKORO_MODEL_ID != model_id:
            from mlx_audio.tts.utils import load_model

            t0 = time.perf_counter()
            logger.info(f"Loading Kokoro MLX model: {model_id}")
            _KOKORO_MODEL = load_model(model_id)
            _KOKORO_MODEL_ID = model_id
            logger.info(f"Kokoro MLX loaded in {(time.perf_counter() - t0)*1000:.0f} ms")
        return _KOKORO_MODEL


def transcribe_pcm16_sync(
    pcm16_bytes: bytes,
    sample_rate: int = 16000,
    model_id: str = DEFAULT_PARAKEET_MODEL,
) -> tuple[str, float]:
    """Transcribe 16 kHz mono int16 PCM bytes using Parakeet MLX. Returns (text, elapsed_ms)."""
    model = load_parakeet_model(model_id)
    samples = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if samples.size < int(sample_rate * 0.12):
        return "", 0.0
    rms = float(np.sqrt(np.mean(samples * samples)))
    if rms < 0.012:
        return "", 0.0

    target_sr = getattr(getattr(model, "preprocessor_config", None), "sample_rate", 16000)
    if sample_rate != target_sr:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(target_sr, sample_rate)
        samples = resample_poly(samples, target_sr // g, sample_rate // g).astype(np.float32)

    t0 = time.perf_counter()
    with MLX_LOCK:
        text = ""
        try:
            import mlx.core as mx
            from parakeet_mlx.audio import get_logmel

            audio_mx = mx.array(samples, dtype=mx.float32)
            mel = get_logmel(audio_mx, model.preprocessor_config)
            result = model.generate(mel)
            if isinstance(result, list) and result:
                text = getattr(result[0], "text", str(result[0]))
            else:
                text = getattr(result, "text", str(result))
            mx.eval()
        except Exception as fast_err:
            logger.debug(f"Parakeet in-memory path fell back to temp wav: {fast_err}")
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                with wave.open(tmp.name, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(target_sr)
                    pcm_out = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
                    wf.writeframes(pcm_out.tobytes())
                res = model.transcribe(tmp.name)
                text = getattr(res, "text", str(res))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return text.strip(), elapsed_ms


def synthesize_kokoro_sync(
    text: str,
    voice: str = "bm_george",
    lang_code: str = "b",
    speed: float = 1.02,
    fallback_voice: str = "bm_george",
    model_id: str = DEFAULT_KOKORO_MODEL,
) -> tuple[bytes, int, float]:
    """Synthesize text with Kokoro MLX. Returns (pcm16_bytes, sample_rate, elapsed_ms)."""
    model = load_kokoro_model(model_id)
    sr = int(getattr(model, "sample_rate", 24000) or 24000)
    t0 = time.perf_counter()

    def _run(v: str, lc: str) -> list[np.ndarray]:
        chunks: list[np.ndarray] = []
        for res in model.generate(text=text, voice=v, speed=speed, lang_code=lc):
            audio = getattr(res, "audio", res)
            arr = np.asarray(audio, dtype=np.float32).reshape(-1)
            if arr.size > 0:
                chunks.append(arr)
        return chunks

    with MLX_LOCK:
        try:
            chunks = _run(voice, lang_code)
        except Exception as exc:
            logger.warning(f"Kokoro voice={voice} lang={lang_code} failed ({exc}); falling back to {fallback_voice}/b")
            chunks = _run(fallback_voice, "b")

    if not chunks:
        return b"", sr, (time.perf_counter() - t0) * 1000.0

    full = np.concatenate(chunks)
    # Trim dead leading/trailing silence Kokoro adds (~280ms) so replies start faster and sentences flow continuously
    nz = np.flatnonzero(np.abs(full) > 0.005)
    if nz.size > 0:
        start_i = max(0, int(nz[0]) - int(sr * 0.02))
        end_i = min(full.size, int(nz[-1]) + int(sr * 0.06))
        full = full[start_i:end_i]
    pcm16 = np.clip(full * 32767.0, -32768, 32767).astype(np.int16).tobytes()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    global _LAST_TTS_MONOTONIC
    _LAST_TTS_MONOTONIC = time.monotonic()
    return pcm16, sr, elapsed_ms



# ---------------------------------------------------------------- speaker consistency
_SPK_EXTRACTOR: Any = None


def _speaker_extractor():
    global _SPK_EXTRACTOR
    if _SPK_EXTRACTOR is None:
        import sherpa_onnx

        path = Path(__file__).resolve().parent / "models" / "wespeaker_en_voxceleb_resnet34.onnx"
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(path), num_threads=1)
        _SPK_EXTRACTOR = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
    return _SPK_EXTRACTOR


def _speaker_embed(samples: np.ndarray) -> np.ndarray | None:
    try:
        ex = _speaker_extractor()
        st = ex.create_stream()
        st.accept_waveform(16000, samples.astype(np.float32))
        st.input_finished()
        e = np.asarray(ex.compute(st), dtype=np.float32)
        n = float(np.linalg.norm(e))
        return e / n if n > 0 else None
    except Exception as exc:  # pragma: no cover
        logger.warning(f"[SPEAKER] embedding failed: {exc}")
        return None


class SpeakerConsistency:
    """Soft primary-caller check (WeSpeaker) running on GTCRN-cleaned speech.

    Enrolls the near caller from their first clean, loud, >=1.5 s multi-word utterance.
    Afterwards a segment is flagged as another voice only when ALL of these hold:
      * it is long (>= 1.8 s of audio) and has >= 3 spoken words,
      * it is NOT dictation (no digits / postcode / spelling cues),
      * it is NOT near-field loud (srms < 0.80 * caller_rms), and
      * its voiceprint similarity to the caller is low (< 0.34, or < 0.45 when clearly quieter).
    Short replies, digits, postcodes and loud foreground caller speech are never rejected.
    """

    def __init__(self):
        self.ref: np.ndarray | None = None
        self.caller_rms: float | None = None

    @staticmethod
    def speech_rms(samples: np.ndarray) -> float:
        act = samples[np.abs(samples) > 0.01]
        return float(np.sqrt(np.mean(act * act))) if act.size > 50 else 0.0

    def check(self, audio: bytes, text: str, dur_s: float) -> tuple[bool, str]:
        """Returns (reject, info)."""
        if os.getenv("SPEAKER_FILTER", "1") == "0":
            return False, "off"
        samples = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768.0
        srms = self.speech_rms(samples)
        word_count = len(re.findall(r"[a-zA-Z]+", text or ""))
        if self.ref is None:
            if text and dur_s >= 1.5 and word_count >= 3 and srms >= 0.040:
                e = _speaker_embed(samples)
                if e is not None:
                    self.ref = e
                    self.caller_rms = srms
                    return False, f"enrolled srms={srms:.3f}"
            return False, "not-enrolled"
        if not text or dur_s < 1.8 or word_count < 3:
            return False, "short"
        if re.search(r"\d", text) or _looks_like_dictation(text):
            return False, "dictation"
        near_loud = self.caller_rms is not None and srms >= 0.80 * self.caller_rms
        e = _speaker_embed(samples)
        if e is None:
            return False, "no-emb"
        sim = float(np.dot(self.ref, e))
        if near_loud:
            if sim >= 0.55 and self.caller_rms is not None:
                new_ref = 0.85 * self.ref + 0.15 * e
                nrm = float(np.linalg.norm(new_ref))
                if nrm > 0:
                    self.ref = new_ref / nrm
                self.caller_rms = 0.9 * self.caller_rms + 0.1 * srms
            return False, f"caller-loud sim={sim:.2f} srms={srms:.3f} caller={self.caller_rms:.3f}"
        quieter = self.caller_rms is not None and srms < 0.55 * self.caller_rms
        if sim < 0.34 or (quieter and sim < 0.45):
            return True, f"other-voice sim={sim:.2f} srms={srms:.3f} caller={self.caller_rms:.3f}"
        if sim >= 0.55 and (self.caller_rms is None or srms >= 0.65 * self.caller_rms):
            new_ref = 0.85 * self.ref + 0.15 * e
            nrm = float(np.linalg.norm(new_ref))
            if nrm > 0:
                self.ref = new_ref / nrm
            if self.caller_rms is not None:
                self.caller_rms = 0.9 * self.caller_rms + 0.1 * srms
        return False, f"caller sim={sim:.2f} srms={srms:.3f}"


_DIGIT_WORDS = {
    "zero", "oh", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
    "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty",
    "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "double", "triple",
    "cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once",
    "doce", "trece", "catorce", "quince", "veinte", "treinta", "cuarenta", "cincuenta",
}


def _looks_like_dictation(text: str) -> bool:
    words = re.findall(r"[a-záéíóúñ]+", text.lower())
    if not words:
        return False
    hits = sum(1 for w in words if w in _DIGIT_WORDS)
    if hits >= 1:
        return True
    # spelled letters / postcode pieces: "M eleven three B L", "A P"
    letters = sum(1 for w in words if len(w) == 1 and w not in {"a", "i", "y", "o", "e"})
    if letters >= 1 and len(words) <= 3:
        return True  # a lone spelled letter ("L") from the caller must never be dropped
    if letters >= 2:
        return True
    # phonetic spelling (NATO words, Spanish letter names): "november", "Lima", "eme", "equis"
    return len(words) <= 4 and any(w in _SPELLING_WORDS for w in words)


_SPELLING_WORDS = {
    "alpha", "alfa", "bravo", "charlie", "delta", "echo", "eco", "foxtrot", "golf", "hotel", "india",
    "juliet", "juliett", "kilo", "lima", "mike", "november", "noviembre", "oscar", "papa", "quebec",
    "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "whisky", "yankee", "zulu", "xray",
    "efe", "hache", "jota", "ele", "eme", "ene", "erre", "uve", "equis", "zeta", "doble", "double",
}


class ParakeetMLXSTTService(SegmentedSTTService):
    """Apple Silicon MLX Parakeet TDT 0.6B v3 STT service for Pipecat."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_PARAKEET_MODEL,
        sample_rate: int | None = None,
        segment_store=None,
        **kwargs,
    ):
        kwargs.setdefault("ttfs_p99_latency", 0.25)
        self._segment_store = segment_store
        self._speaker = SpeakerConsistency()
        settings = kwargs.pop("settings", None) or STTSettings(model=model_id, language="en")
        super().__init__(sample_rate=sample_rate, settings=settings, **kwargs)
        self._model_id = model_id
        self.last_latency_ms: float = 0.0

    @property
    def wants_wav_segments(self) -> bool:
        return False

    @property
    def segment_sample_rate(self) -> int:
        # Always hand Parakeet 16 kHz audio, whatever the transport input rate (Twilio is 8 kHz).
        return 16000

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        if not audio:
            return
        seg_sr = self.segment_sample_rate
        if audio[:4] == b"RIFF":
            import io
            with wave.open(io.BytesIO(audio), "rb") as wf:
                seg_sr = wf.getframerate()
                audio = wf.readframes(wf.getnframes())

        # Lightweight diagnostics + optional rolling last-5 WAV dump for real-call inspection
        samples_i16 = np.frombuffer(audio, dtype=np.int16)
        dur_s = samples_i16.size / float(seg_sr) if seg_sr else 0.0
        rms = float(np.sqrt(np.mean((samples_i16.astype(np.float32) / 32768.0) ** 2))) if samples_i16.size else 0.0
        if os.getenv("DEBUG_STT_DUMP", "0") == "1":
            try:
                idx = getattr(self, "_dump_idx", 0)
                self._dump_idx = (idx + 1) % 5
                dump_path = Path(f"/tmp/mlx_voice_desk_stt_{idx}.wav")
                with wave.open(str(dump_path), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(seg_sr)
                    wf.writeframes(audio)
            except Exception:
                pass

        try:
            await self.start_ttfb_metrics()
            text, elapsed_ms = await asyncio.to_thread(
                transcribe_pcm16_sync, audio, seg_sr, self._model_id
            )
            await self.stop_ttfb_metrics()
            self.last_latency_ms = elapsed_ms
            speaker_rejected = False
            if text and seg_sr == 16000:
                try:
                    reject, info = await asyncio.to_thread(self._speaker.check, audio, text, dur_s)
                except Exception as exc:
                    reject, info = False, f"err {exc}"
                if reject:
                    logger.info(f"[SPEAKER reject {info}] {text}")
                    text = ""
                    speaker_rejected = True
                elif info.startswith("enrolled") or info.startswith("other") or info.startswith("caller"):
                    logger.debug(f"[SPEAKER {info}] {text}")
            if getattr(self, "_segment_store", None) is not None and seg_sr == 16000 and not speaker_rejected:
                try:
                    self._segment_store.add(audio, "")
                except Exception:
                    pass
            if text:
                logger.info(f"[STT {elapsed_ms:.0f}ms dur={dur_s:.2f}s rms={rms:.4f} sr={seg_sr}] {text}")
                yield TranscriptionFrame(
                    text=text,
                    user_id=self._user_id,
                    timestamp=time_now_iso8601(),
                )
            else:
                logger.debug(f"[STT empty {elapsed_ms:.0f}ms dur={dur_s:.2f}s rms={rms:.4f} sr={seg_sr}]")
                # BES-34: tell the turn controller this segment produced no more text. If the turn
                # already has transcript text, VoiceDeskTurnStopStrategy ends it instead of letting an
                # empty trailing segment hold the turn open until user_turn_stop_timeout.
                await self.push_frame(TranscriptionFinalizedFrame(user_id=self._user_id, timestamp=time_now_iso8601()))
        except Exception as exc:
            logger.error(f"Parakeet STT error: {exc}")
            yield ErrorFrame(f"Parakeet STT error: {exc}")


class KokoroMLXTTSService(TTSService):
    """Apple Silicon MLX Kokoro-82M TTS service for Pipecat."""

    def __init__(
        self,
        *,
        voice_en: str = "bm_george",
        voice_es: str = "em_alex",
        fallback_voice: str = "bm_george",
        speed: float = 1.02,
        model_id: str = DEFAULT_KOKORO_MODEL,
        sample_rate: int = 24000,
        **kwargs,
    ):
        settings = kwargs.pop("settings", None) or TTSSettings(model=model_id, voice=voice_en, language="en")
        super().__init__(sample_rate=sample_rate, settings=settings, **kwargs)
        self._voice_en = voice_en
        self._voice_es = voice_es
        self._fallback_voice = fallback_voice
        self._speed = speed
        self._model_id = model_id
        self.last_latency_ms: float = 0.0
        self._lang = "en"

    def can_generate_metrics(self) -> bool:
        return True

    async def run_tts(self, text: str, context_id: str | None = None) -> AsyncGenerator[Frame, None]:
        clean = _MARKDOWN_STRIP_RE.sub("", text).strip()
        if not clean:
            return

        voice = self._voice_en
        lang_code = "b"

        try:
            await self.start_ttfb_metrics()
            yield TTSStartedFrame()

            pcm16, sr, elapsed_ms = await asyncio.to_thread(
                synthesize_kokoro_sync,
                clean,
                voice,
                lang_code,
                self._speed,
                self._fallback_voice,
                self._model_id,
            )
            await self.stop_ttfb_metrics()
            self.last_latency_ms = elapsed_ms
            logger.info(f"[TTS {elapsed_ms:.0f}ms voice={voice}/{lang_code}] {clean}")

            if pcm16:
                chunk_bytes = int(sr * 2 * 0.04)
                for i in range(0, len(pcm16), chunk_bytes):
                    yield TTSAudioRawFrame(
                        audio=pcm16[i : i + chunk_bytes],
                        sample_rate=sr,
                        num_channels=1,
                    )
        except Exception as exc:
            logger.error(f"Kokoro TTS error: {exc}")
            yield ErrorFrame(f"Kokoro TTS error: {exc}")
        finally:
            yield TTSStoppedFrame()


def load_zonos_model(model_id: str = DEFAULT_ZONOS_MODEL) -> Any:
    global _ZONOS_MODEL, _ZONOS_MODEL_ID
    with MLX_LOCK:
        if _ZONOS_MODEL is None or _ZONOS_MODEL_ID != model_id:
            from mlx_audio.tts.utils import load_model

            t0 = time.perf_counter()
            logger.info(f"Loading ZONOS3-Mini MLX model: {model_id}")
            _ZONOS_MODEL = load_model(model_id)
            _ZONOS_MODEL_ID = model_id
            logger.info(f"ZONOS3-Mini MLX loaded in {(time.perf_counter() - t0)*1000:.0f} ms")
        return _ZONOS_MODEL


def warmup_zonos_sync(
    voice: str = "rupert",
    lang_code: str = "en",
    model_id: str = DEFAULT_ZONOS_MODEL,
    ref_audio: str | None = None,
    repetition_penalty: float = 1.85,
) -> float:
    """Run one short streaming pass at startup to compile MLX kernels before first call."""
    model = load_zonos_model(model_id)
    t0 = time.perf_counter()
    with MLX_LOCK:
        gen_kwargs: dict[str, Any] = {
            "text": "Good afternoon, how can I help you today?",
            "lang_code": lang_code,
            "stream": True,
            "streaming_interval": 0.35,
            "temperature": 0.78,
            "top_p": 0.72,
            "top_k": 80,
            "repetition_penalty": float(repetition_penalty),
            "speaker_cfg_scale": 1.15,
            "speed": 1.0,
        }
        if ref_audio:
            gen_kwargs["ref_audio"] = ref_audio
        else:
            gen_kwargs["voice"] = voice
        for _ in model.generate(**gen_kwargs):
            pass
    ms = (time.perf_counter() - t0) * 1000.0
    global _LAST_TTS_MONOTONIC
    _LAST_TTS_MONOTONIC = time.monotonic()
    logger.info(f"ZONOS3-Mini MLX warmed in {ms:.0f} ms (voice={ref_audio or voice})")
    return ms


def prewarm_zonos_fast_sync(
    voice: str = "rupert",
    model_id: str = DEFAULT_ZONOS_MODEL,
    ref_audio: str | None = None,
    repetition_penalty: float = 1.85,
) -> float:
    """Run a tiny 1-word pass to page ZONOS3-Mini MLX weights back into unified RAM."""
    model = load_zonos_model(model_id)
    t0 = time.perf_counter()
    with MLX_LOCK:
        gen_kwargs: dict[str, Any] = {
            "text": "Ready.",
            "lang_code": "en",
            "stream": True,
            "streaming_interval": 0.35,
            "temperature": 0.78,
            "top_p": 0.72,
            "top_k": 80,
            "repetition_penalty": float(repetition_penalty),
            "speaker_cfg_scale": 1.15,
            "speed": 1.0,
        }
        if ref_audio:
            gen_kwargs["ref_audio"] = ref_audio
        else:
            gen_kwargs["voice"] = voice
        for _ in model.generate(**gen_kwargs):
            pass
    ms = (time.perf_counter() - t0) * 1000.0
    global _LAST_TTS_MONOTONIC
    _LAST_TTS_MONOTONIC = time.monotonic()
    logger.info(f"[PREWARM] ZONOS3 paged back into RAM in {ms:.0f} ms (voice={ref_audio or voice})")
    return ms


def synthesize_zonos_wav_sync(
    text: str,
    *,
    voice: str = "rupert",
    speed: float = 1.0,
    temperature: float = 0.78,
    top_p: float = 0.72,
    repetition_penalty: float = 1.85,
    speaker_cfg_scale: float = 1.15,
    model_id: str = DEFAULT_ZONOS_MODEL,
    ref_audio: str | None = None,
) -> tuple[bytes, int, float]:
    """Synthesize text with ZONOS3-Mini MLX into in-memory WAV bytes for preview/clip rendering."""
    model = load_zonos_model(model_id)
    t0 = time.perf_counter()
    chunks: list[np.ndarray] = []
    sr = 44100
    with MLX_LOCK:
        gen_kwargs: dict[str, Any] = {
            "text": text,
            "lang_code": "en",
            "stream": False,
            "temperature": float(temperature),
            "top_p": float(top_p),
            "top_k": 80,
            "repetition_penalty": float(repetition_penalty),
            "speaker_cfg_scale": float(speaker_cfg_scale),
            "speed": float(speed),
        }
        if ref_audio:
            gen_kwargs["ref_audio"] = ref_audio
        else:
            gen_kwargs["voice"] = voice
        for res in model.generate(**gen_kwargs):
            arr = np.asarray(res.audio, dtype=np.float32).reshape(-1)
            if arr.size:
                chunks.append(arr)
                sr = int(getattr(res, "sample_rate", sr) or sr)
    if not chunks:
        raise RuntimeError("ZONOS3 produced empty audio")
    full = np.concatenate(chunks)
    nz = np.flatnonzero(np.abs(full) > 0.004)
    if nz.size:
        s0 = max(0, int(nz[0]) - int(sr * 0.03))
        s1 = min(full.size, int(nz[-1]) + int(sr * 0.10))
        full = full[s0:s1]
    pcm16 = np.clip(full * 32767.0, -32768, 32767).astype(np.int16).tobytes()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    global _LAST_TTS_MONOTONIC
    _LAST_TTS_MONOTONIC = time.monotonic()
    return pcm16_to_wav_bytes(pcm16, sr), sr, elapsed_ms


class Zonos3MLXTTSService(TTSService):
    """Streaming Apple Silicon MLX ZONOS3-Mini TTS service with natural conversational prosody & instant barge-in."""

    def __init__(
        self,
        *,
        voice_en: str = "rupert",
        voice_es: str = "rodrigo",
        ref_audio: str | None = None,
        speed: float = 1.0,
        streaming_interval: float = 0.35,
        temperature: float = 0.78,
        top_p: float = 0.72,
        repetition_penalty: float = 1.85,
        speaker_cfg_scale: float = 1.15,
        model_id: str = DEFAULT_ZONOS_MODEL,
        sample_rate: int = 44100,
        **kwargs,
    ):
        settings = kwargs.pop("settings", None) or TTSSettings(model=model_id, voice=voice_en, language="en")
        super().__init__(sample_rate=sample_rate, settings=settings, **kwargs)
        self._voice_en = voice_en
        self._voice_es = voice_es
        self._ref_audio = (ref_audio or "").strip() or None
        self._speed = speed
        self._streaming_interval = streaming_interval
        self._temperature = temperature
        self._top_p = top_p
        self._repetition_penalty = float(repetition_penalty)
        self._speaker_cfg_scale = speaker_cfg_scale
        self._model_id = model_id
        self.last_latency_ms: float = 0.0
        self._lang = "en"
        self._cancel_event: threading.Event | None = None

    def can_generate_metrics(self) -> bool:
        return True

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, (InterruptionFrame, CancelFrame)) and self._cancel_event is not None:
            self._cancel_event.set()
        await super().process_frame(frame, direction)

    async def run_tts(self, text: str, context_id: str | None = None) -> AsyncGenerator[Frame, None]:
        clean = _MARKDOWN_STRIP_RE.sub("", text).strip()
        if not clean:
            return

        voice = self._voice_en
        lang_code = "en"

        cancel_event = threading.Event()
        self._cancel_event = cancel_event
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        t_start = time.perf_counter()

        def _worker():
            try:
                model = load_zonos_model(self._model_id)
                gen_kwargs: dict[str, Any] = {
                    "text": clean,
                    "lang_code": lang_code,
                    "stream": True,
                    "streaming_interval": self._streaming_interval,
                    "temperature": self._temperature,
                    "top_p": self._top_p,
                    "top_k": 80,
                    "repetition_penalty": self._repetition_penalty,
                    "speaker_cfg_scale": self._speaker_cfg_scale,
                    "speed": self._speed,
                }
                if self._ref_audio:
                    gen_kwargs["ref_audio"] = self._ref_audio
                else:
                    gen_kwargs["voice"] = voice

                first_emitted = False
                with MLX_LOCK:
                    for result in model.generate(**gen_kwargs):
                        if cancel_event.is_set():
                            break
                        arr = np.asarray(result.audio, dtype=np.float32).reshape(-1)
                        if arr.size == 0:
                            continue
                        sr = int(getattr(result, "sample_rate", self._sample_rate or 44100))
                        if not first_emitted:
                            nz = np.flatnonzero(np.abs(arr) > 0.004)
                            if nz.size == 0:
                                continue
                            start_i = max(0, int(nz[0]) - int(sr * 0.025))
                            arr = arr[start_i:]
                            first_emitted = True
                        pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16).tobytes()
                        loop.call_soon_threadsafe(q.put_nowait, ("chunk", (pcm16, sr)))
                loop.call_soon_threadsafe(q.put_nowait, ("done", None))
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, ("error", exc))

        worker_fut = loop.run_in_executor(None, _worker)
        ttfa_ms: float | None = None
        chunks_sent = 0
        try:
            await self.start_ttfb_metrics()
            yield TTSStartedFrame()

            while True:
                kind, payload = await q.get()
                if kind == "chunk":
                    pcm16, sr = payload
                    if ttfa_ms is None:
                        ttfa_ms = (time.perf_counter() - t_start) * 1000.0
                        self.last_latency_ms = ttfa_ms
                        await self.stop_ttfb_metrics()
                    chunks_sent += 1
                    slice_bytes = int(sr * 2 * 0.04)
                    for i in range(0, len(pcm16), slice_bytes):
                        if cancel_event.is_set():
                            break
                        yield TTSAudioRawFrame(
                            audio=pcm16[i : i + slice_bytes],
                            sample_rate=sr,
                            num_channels=1,
                        )
                elif kind == "error":
                    raise payload
                elif kind == "done":
                    break

            total_ms = (time.perf_counter() - t_start) * 1000.0
            tag = "cancelled" if cancel_event.is_set() else f"{chunks_sent}ch"
            logger.info(
                f"[TTS-ZONOS3 ttfa={(ttfa_ms or 0):.0f}ms total={total_ms:.0f}ms {tag} voice={self._ref_audio or voice}/{lang_code}] {clean}"
            )
        except asyncio.CancelledError:
            cancel_event.set()
            raise
        except Exception as exc:
            cancel_event.set()
            logger.error(f"ZONOS3 TTS error: {exc}")
            yield ErrorFrame(f"ZONOS3 TTS error: {exc}")
        finally:
            cancel_event.set()
            try:
                await worker_fut
            except Exception:
                pass
            if self._cancel_event is cancel_event:
                self._cancel_event = None
            global _LAST_TTS_MONOTONIC
            _LAST_TTS_MONOTONIC = time.monotonic()
            yield TTSStoppedFrame()


class OllamaDirectLLMService(LLMService):
    """Direct streaming Ollama /api/chat LLM service with think=false enforced."""

    _DLP_LOOKAHEAD = 36

    def __init__(
        self,
        *,
        model: str = DEFAULT_OLLAMA_MODEL,
        base_url: str = DEFAULT_OLLAMA_URL,
        fallback_model: str | None = None,
        temperature: float = 0.6,
        max_tokens: int = 220,
        keep_alive: str = "30m",
        persona: str = "alex",
        call_guard: voice_guard.VoiceCallGuard | None = None,
        **kwargs,
    ):
        settings = kwargs.pop("settings", None) or LLMSettings(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=None,
            top_k=None,
            frequency_penalty=None,
            presence_penalty=None,
            seed=None,
            filter_incomplete_user_turns=None,
            user_turn_completion_config=None,
        )
        super().__init__(settings=settings, **kwargs)
        self._model = model
        self._fallback_model = (
            fallback_model
            if fallback_model is not None
            else (os.getenv("FALLBACK_OLLAMA_MODEL", "").strip() or None)
        )
        self._base_url = base_url.rstrip("/")
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._keep_alive = keep_alive
        self._call_guard = call_guard if call_guard is not None else voice_guard.VoiceCallGuard(persona=persona)
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0))
        self._active_task: asyncio.Task | None = None
        self.last_ttft_ms: float = 0.0

    def can_generate_metrics(self) -> bool:
        return True

    async def stop(self, frame):
        await self._cancel_active()
        await self._client.aclose()
        await super().stop(frame)

    async def cancel(self, frame: CancelFrame):
        await self._cancel_active()
        await super().cancel(frame)

    async def _cancel_active(self):
        if self._active_task and not self._active_task.done():
            self._active_task.cancel()
            try:
                await self._active_task
            except asyncio.CancelledError:
                pass
            self._active_task = None

    @staticmethod
    def _extract_messages(frame: Frame) -> list[dict[str, str]] | None:
        raw_msgs = None
        if isinstance(frame, LLMContextFrame):
            ctx = frame.context
            raw_msgs = ctx.get_messages() if hasattr(ctx, "get_messages") else getattr(ctx, "messages", None)
        elif hasattr(frame, "context") and hasattr(frame.context, "get_messages"):
            raw_msgs = frame.context.get_messages()

        if not raw_msgs:
            return None

        cleaned: list[dict[str, str]] = []
        for m in raw_msgs:
            role = m.get("role", "user") if isinstance(m, dict) else getattr(m, "role", "user")
            if role == "developer":
                role = "system"
            content = m.get("content", "") if isinstance(m, dict) else getattr(m, "content", "")
            if isinstance(content, list):
                content = " ".join(
                    part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"
                )
            if content:
                cleaned.append({"role": role, "content": str(content)})
        return cleaned

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, InterruptionFrame):
            await self._cancel_active()
            await self.push_frame(frame, direction)
            return

        messages = self._extract_messages(frame)
        if messages is not None:
            await self._cancel_active()
            last_user = ""
            for m in reversed(messages):
                if m.get("role") == "user":
                    last_user = strip_annotation(m.get("content") or "")
                    break
            self._call_guard.turns += 1
            if self._call_guard.turns > self._call_guard.max_turns:
                self._call_guard.record_flag("max_turns_reached")
                logger.warning(f"[SECURITY][VOICE_GUARD] Max user turns ({self._call_guard.max_turns}) reached")
                self._active_task = asyncio.create_task(
                    self._emit_canned_reply(
                        "We've covered quite a lot on this call, so I'll wrap up for now. "
                        f"Please visit {brand_config.get_company_domain()} or reply to our email and we'll be happy to help further. Goodbye!",
                        hangup=True,
                    )
                )
                return
            hit = voice_guard.detect_prompt_injection(last_user)
            if hit:
                should_hangup = self._call_guard.record_strike(hit, last_user)
                logger.warning(
                    f"[SECURITY][VOICE_GUARD] Blocked prompt injection turn "
                    f"(reason={hit}, strike={self._call_guard.strikes}/{self._call_guard.max_strikes})"
                )
                self._active_task = asyncio.create_task(
                    self._emit_canned_reply(self._call_guard.refusal_text(hangup=should_hangup), hangup=should_hangup)
                )
                return
            self._active_task = asyncio.create_task(self._stream_chat(messages))
            return

        await self.push_frame(frame, direction)

    async def _emit_canned_reply(self, text: str, hangup: bool = False):
        await self.push_frame(LLMFullResponseStartFrame())
        try:
            await self.push_frame(LLMTextFrame(text=text))
        finally:
            await self.push_frame(LLMFullResponseEndFrame())
        if hangup:
            await self.push_frame(EndFrame())

    async def _stream_chat(self, messages: list[dict[str, str]]):
        t0 = time.perf_counter()
        first_token = True
        emitted_any = False
        leak_detected = False
        full_reply_parts: list[str] = []
        pending_buf = ""

        models_to_try = [self._model]
        if self._fallback_model and self._fallback_model != self._model:
            models_to_try.append(self._fallback_model)

        await self.push_frame(LLMFullResponseStartFrame())
        try:
            await self.start_ttfb_metrics()
            last_exc: Exception | None = None
            used_model = self._model
            for idx, model_name in enumerate(models_to_try):
                payload = {
                    "model": model_name,
                    "messages": messages,
                    "stream": True,
                    "think": False,
                    "keep_alive": self._keep_alive,
                    "options": {
                        "temperature": self._temperature,
                        "num_predict": self._max_tokens,
                    },
                }
                in_think = False
                try:
                    async with self._client.stream("POST", f"{self._base_url}/api/chat", json=payload) as resp:
                        resp.raise_for_status()
                        async for line in resp.aiter_lines():
                            if not line:
                                continue
                            data = json.loads(line)
                            msg = data.get("message") or {}
                            token = msg.get("content") or ""
                            if not token:
                                if data.get("done"):
                                    break
                                continue

                            if "<think>" in token:
                                in_think = True
                                token = token.split("<think>", 1)[0]
                            if "</think>" in token:
                                in_think = False
                                token = token.split("</think>", 1)[1]
                            if in_think or not token:
                                continue

                            token = _MARKDOWN_STRIP_RE.sub("", token)
                            if not token:
                                continue

                            if first_token:
                                first_token = False
                                self.last_ttft_ms = (time.perf_counter() - t0) * 1000.0
                                await self.stop_ttfb_metrics()

                            full_reply_parts.append(token)
                            pending_buf += token

                            leak = voice_guard.detect_output_leak("".join(full_reply_parts))
                            if leak:
                                leak_detected = True
                                self._call_guard.record_flag(f"output_leak:{leak}")
                                logger.warning(f"[SECURITY][VOICE_GUARD] Blocked LLM output leak (reason={leak})")
                                pending_buf = ""
                                if not emitted_any:
                                    refusal = self._call_guard.refusal_text(hangup=False)
                                    await self.push_frame(LLMTextFrame(text=refusal))
                                    emitted_any = True
                                break

                            if len(pending_buf) > self._DLP_LOOKAHEAD:
                                to_emit = pending_buf[: -self._DLP_LOOKAHEAD]
                                pending_buf = pending_buf[-self._DLP_LOOKAHEAD :]
                                if to_emit:
                                    await self.push_frame(LLMTextFrame(text=to_emit))
                                    emitted_any = True

                            if data.get("done"):
                                break
                    last_exc = None
                    used_model = model_name
                    break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    last_exc = exc
                    if first_token and idx + 1 < len(models_to_try):
                        logger.warning(
                            f"[LLM] primary model {model_name} failed ({exc}); failing over to {models_to_try[idx + 1]}"
                        )
                        continue
                    raise

            if last_exc is not None:
                raise last_exc

            if not leak_detected and pending_buf:
                await self.push_frame(LLMTextFrame(text=pending_buf))
                emitted_any = True

            total_ms = (time.perf_counter() - t0) * 1000.0
            if leak_detected:
                logger.info(f"[LLM {used_model} ttft={self.last_ttft_ms:.0f}ms total={total_ms:.0f}ms] <REDACTED_BY_DLP>")
            else:
                logger.info(
                    f"[LLM {used_model} ttft={self.last_ttft_ms:.0f}ms total={total_ms:.0f}ms] "
                    f"{''.join(full_reply_parts).strip()}"
                )
        except asyncio.CancelledError:
            logger.debug("Ollama stream cancelled due to barge-in/interruption")
            raise
        except Exception as exc:
            logger.error(f"Ollama LLM error: {exc}")
            await self.push_frame(ErrorFrame(f"Ollama LLM error: {exc}"))
        finally:
            await self.push_frame(LLMFullResponseEndFrame())


class TelephonyNoiseGateProcessor(FrameProcessor):
    """Real-time GTCRN neural noise cancellation + near-field foreground-speech gate.

    Placed before VAD/STT/WeSpeaker so every downstream stage receives clean, near-field
    speech with household noise, AC rumble, TV and distant chatter stripped out:
      * 1st-order ~85 Hz high-pass filter removes low-end rumble and mic handling thumps.
      * Sample-aligned GTCRN neural denoiser (0-sample lag, 80/20 wet/dry mix by default via
        NOISE_GATE_GTCRN_WET) preserves natural UK postcode and phone consonants.
      * Gentle soft-limiter prevents loud near-field speech from hard-clipping VAD/STT.
      * Adaptive floor + near-field caller loudness gate silences constant room noise and
        quieter distant voices when the gate is closed or during bot speech (barge-in).
    Look-back frames are released in order with at most ~180 ms of onset look-back.
    """

    LOOKBACK = 9  # frames (~180 ms at 20 ms)
    _HP_B = np.array([0.967, -0.967], dtype=np.float32)
    _HP_A = np.array([1.0, -0.967], dtype=np.float32)

    def __init__(
        self,
        rms_threshold: float = 0.015,
        hang_secs: float = 0.45,
        wet: float | None = None,
        gtcrn_path: str | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        base = Path(__file__).resolve().parent / "models"
        self._rms_threshold = rms_threshold
        self._hang_secs = hang_secs
        self._wet = float(wet) if wet is not None else float(os.getenv("NOISE_GATE_GTCRN_WET", "0.80"))
        self._bot_speaking = False
        self._open = False
        self._hang_left = 0.0
        self._hist: list[float] = []
        self._fg_levels: list[float] = []
        self._sr = 16000
        self._pending: list[dict] = []  # unconfirmed frames, in order
        self._hp_zi = np.zeros(1, dtype=np.float32)
        self._raw_q = np.zeros(0, dtype=np.float32)
        self._dn_q = np.zeros(0, dtype=np.float32)
        self._dn = None
        try:
            import sherpa_onnx

            p = gtcrn_path or str(base / "gtcrn_simple.onnx")
            if os.getenv("NOISE_GATE_GTCRN", "1") != "0" and Path(p).exists():
                cfg = sherpa_onnx.OnlineSpeechDenoiserConfig(
                    model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                        gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(model=p), num_threads=1
                    )
                )
                self._dn = sherpa_onnx.OnlineSpeechDenoiser(cfg)
                logger.info(f"[GATE] GTCRN neural denoiser loaded (wet={self._wet:.2f})")
        except Exception as exc:  # pragma: no cover
            logger.warning(f"[GATE] GTCRN unavailable, level-only gating: {exc}")

    @staticmethod
    def _rms(a: np.ndarray) -> float:
        return float(np.sqrt(np.mean(a * a))) if a.size else 0.0

    def _floor(self) -> float:
        if len(self._hist) < 15:
            return 0.003
        return float(np.percentile(np.asarray(self._hist[-150:]), 30))

    def _caller_level(self) -> float | None:
        if len(self._fg_levels) < 25:
            return None
        return float(np.percentile(np.asarray(self._fg_levels[-400:]), 65))

    @staticmethod
    def _silenced(frame: InputAudioRawFrame) -> InputAudioRawFrame:
        return InputAudioRawFrame(
            audio=bytes(len(frame.audio)),
            sample_rate=frame.sample_rate,
            num_channels=frame.num_channels,
        )

    def _highpass(self, a: np.ndarray) -> np.ndarray:
        from scipy.signal import lfilter

        y, self._hp_zi = lfilter(self._HP_B, self._HP_A, a, zi=self._hp_zi)
        return y.astype(np.float32)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        from pipecat.frames.frames import BotStartedSpeakingFrame, BotStoppedSpeakingFrame

        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False

        if not (isinstance(frame, InputAudioRawFrame) and frame.audio):
            # keep ordering: flush anything still held before non-audio frames like End/Cancel
            if self._pending and not isinstance(frame, InputAudioRawFrame):
                for p in self._pending:
                    await self.push_frame(self._silenced(p["frame"]), direction)
                self._pending.clear()
            await self.push_frame(frame, direction)
            return

        self._sr = frame.sample_rate or 16000
        arr = np.frombuffer(frame.audio, dtype=np.int16).astype(np.float32) / 32768.0
        n_samples = arr.size
        dur = n_samples / float(self._sr)
        hp = self._highpass(arr)

        if self._dn is not None:
            self._raw_q = np.concatenate([self._raw_q, hp])
            try:
                o = self._dn.run(hp, self._sr)
                y_out = np.asarray(o.samples, dtype=np.float32)
                if y_out.size:
                    self._dn_q = np.concatenate([self._dn_q, y_out])
            except Exception as exc:
                logger.warning(f"[GATE] GTCRN run failed, disabling denoiser: {exc}")
                self._dn = None

        if self._dn is not None:
            if self._dn_q.size < n_samples:
                # First ~16 ms warm-up frame while GTCRN fills its 256-sample hop
                await self.push_frame(self._silenced(frame), direction)
                return
            y_dn = self._dn_q[:n_samples]
            self._dn_q = self._dn_q[n_samples:]
            y_raw = self._raw_q[:n_samples]
            self._raw_q = self._raw_q[n_samples:]
            cleaned = self._wet * y_dn + (1.0 - self._wet) * y_raw
            if cleaned.size and float(np.max(np.abs(cleaned))) > 0.85:
                cleaned = np.tanh(cleaned * 1.1) / 1.1
            clean_pcm = (np.clip(cleaned, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
            clean_frame = InputAudioRawFrame(
                audio=clean_pcm,
                sample_rate=frame.sample_rate,
                num_channels=frame.num_channels,
            )
            raw_rms = self._rms(y_raw)
            dn_rms = self._rms(y_dn)
            voice_like = True if raw_rms <= 0.003 else (dn_rms >= max(0.004, 0.28 * raw_rms))
        else:
            clean_frame = frame
            raw_rms = self._rms(hp)
            dn_rms = raw_rms
            voice_like = True

        floor = self._floor()
        caller = self._caller_level()

        barge = self._bot_speaking and not self._open
        base_thr = max(0.004, float(self._rms_threshold))
        abs_thr = max(0.010, base_thr * 1.6) if barge else base_thr
        margin = 3.0 if barge else 2.2
        level_thr = max(abs_thr, floor * margin)
        far = caller is not None and dn_rms < 0.42 * caller and dn_rms < 0.045
        fg = voice_like and dn_rms >= level_thr and not far

        emit: list[InputAudioRawFrame] = []

        if self._open:
            if fg:
                self._hang_left = self._hang_secs
                if dn_rms >= 0.025:
                    self._fg_levels.append(dn_rms)
                emit.append(clean_frame)
            else:
                self._hist.append(dn_rms)
                self._hang_left -= dur
                if self._hang_left > 0:
                    emit.append(clean_frame)  # keep natural pauses/tails inside an utterance
                else:
                    self._open = False
                    emit.append(self._silenced(clean_frame))
        else:
            if not fg:
                self._hist.append(dn_rms)
            self._pending.append({"frame": clean_frame, "fg": fg, "rms": dn_rms, "emitted": False})
            # confirmation: enough foreground frames among the pending window
            recent = self._pending[-self.LOOKBACK:]
            fg_count = sum(1 for p in recent if p["fg"])
            need = 6 if barge else 5
            if fg and fg_count >= need:
                # open: release pending frames in order; audio from 3 frames before first fg
                idx_first = next((i for i, p in enumerate(self._pending) if p["fg"]), 0)
                start = max(0, idx_first - 3)
                for i, p in enumerate(self._pending):
                    if p["emitted"]:
                        continue
                    if i >= start:
                        emit.append(p["frame"])
                        if p["fg"] and p["rms"] >= 0.025:
                            self._fg_levels.append(p["rms"])
                    else:
                        emit.append(self._silenced(p["frame"]))
                self._pending.clear()
                self._open = True
                self._hang_left = self._hang_secs
                logger.debug(
                    f"[GATE open] barge={barge} dn_rms={dn_rms:.4f} raw_rms={raw_rms:.4f} "
                    f"floor={floor:.4f} caller={-1 if caller is None else round(caller, 4)}"
                )
            else:
                # emit oldest pending as silence once it leaves the look-back window (in order)
                while len(self._pending) > self.LOOKBACK:
                    p = self._pending.pop(0)
                    if not p["emitted"]:
                        emit.append(self._silenced(p["frame"]))
                if not fg and fg_count == 0:
                    # nothing promising: don't hold silence back
                    while self._pending:
                        p = self._pending.pop(0)
                        if not p["emitted"]:
                            emit.append(self._silenced(p["frame"]))

        for fr in emit:
            await self.push_frame(fr, direction)


from pipecat.turns.user_stop.turn_analyzer_user_turn_stop_strategy import (  # noqa: E402
    TurnAnalyzerUserTurnStopStrategy,
)


class VoiceDeskTurnStopStrategy(TurnAnalyzerUserTurnStopStrategy):
    """Smart Turn stop strategy that doesn't let an empty trailing STT segment stall the turn.

    Pipecat clears the strategy's transcript when VAD reports new speech, and a turn only ends
    when the analyzer says COMPLETE *and* text is in hand. A trailing noise segment that
    transcribes to nothing therefore left the turn open until user_turn_stop_timeout.
    Here, if text was already transcribed earlier in this turn and a later segment is
    finalized empty while the user is silent, the turn ends.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._turn_had_text = False

    async def handle_user_turn_started(self):
        self._turn_had_text = False
        await super().handle_user_turn_started()

    async def handle_user_turn_stopped(self):
        self._turn_had_text = False
        await super().handle_user_turn_stopped()

    async def _handle_transcription(self, frame):
        if getattr(frame, "text", ""):
            self._turn_had_text = True
        await super()._handle_transcription(frame)

    async def _handle_transcription_finalized(self):
        await super()._handle_transcription_finalized()
        if (
            self._turn_had_text
            and not self._text
            and not self._vad_user_speaking
            and self._vad_stopped
        ):
            logger.info("[TURN] empty trailing STT segment after transcript in this turn -> ending turn")
            await self.report_user_turn_stopped()


class CallIdleGuard(FrameProcessor):
    """Prompts once after silence, then politely says goodbye and ends the call."""

    def __init__(
        self,
        *,
        first_timeout_secs: float = 25.0,
        hangup_timeout_secs: float = 15.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._first_timeout_secs = first_timeout_secs
        self._hangup_timeout_secs = hangup_timeout_secs
        self._bot_speaking = False
        self._user_speaking = False
        self._idle_prompts = 0
        self._timer: asyncio.Task | None = None

    def _cancel_timer(self) -> None:
        if self._timer and not self._timer.done() and self._timer is not asyncio.current_task():
            self._timer.cancel()
        self._timer = None

    def _arm_timer(self, delay: float) -> None:
        self._cancel_timer()

        async def _fire() -> None:
            try:
                await asyncio.sleep(delay)
            except asyncio.CancelledError:
                return
            if self._bot_speaking or self._user_speaking:
                return
            if self._idle_prompts == 0:
                self._idle_prompts = 1
                logger.info(f"[IDLE] {delay:.0f}s silence -> prompting caller")
                await self.push_frame(TTSSpeakFrame(text="Are you still there?"), FrameDirection.DOWNSTREAM)
            elif self._idle_prompts == 1:
                self._idle_prompts = 2
                logger.info(f"[IDLE] {delay:.0f}s more silence -> polite goodbye & hangup")
                await self.push_frame(
                    TTSSpeakFrame(text="I'll let you go for now — feel free to call back anytime. Goodbye!"),
                    FrameDirection.DOWNSTREAM,
                )
                await self.push_frame(EndFrame(), FrameDirection.DOWNSTREAM)

        self._timer = asyncio.create_task(_fire())

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, (EndFrame, CancelFrame)):
            self._cancel_timer()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
            self._cancel_timer()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            if not self._user_speaking:
                if self._idle_prompts == 0:
                    self._arm_timer(self._first_timeout_secs)
                elif self._idle_prompts == 1:
                    self._arm_timer(self._hangup_timeout_secs)
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            self._user_speaking = True
            self._idle_prompts = 0
            self._cancel_timer()
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._user_speaking = False
        elif isinstance(frame, TranscriptionFrame):
            self._idle_prompts = 0
            self._cancel_timer()

        await self.push_frame(frame, direction)
