"""Realtime model factory.

`openai.realtime.ServerVadOptions` never existed in livekit-plugins-openai
1.3.x, so every `pipeline_type="realtime"` session raised AttributeError before
it produced a single frame. The real kwarg type is `TurnDetection` from the
OpenAI SDK. This module also follows the fallback-and-log shape of
`factories/stt.py`: a provider that cannot be built logs an error and degrades
to a working default instead of taking the session down.
"""

from typing import Any, cast

from livekit.agents import inference
from livekit.agents.types import NOT_GIVEN
from livekit.plugins import openai

from ..constants import resolve_realtime_voice
from ..domain import KwamiVoiceConfig
from ..domain.models import current_model
from ..domain.pipelines import HYBRID_PIPELINE
from ..settings import get_settings
from ..utils.logging import get_logger
from ..utils.provider import strip_model_prefix
from .availability import LIVEKIT_INFERENCE, _met
from .optional import optional_plugin

try:
    from openai.types.beta.realtime.session import TurnDetection
except ImportError:  # pragma: no cover - openai SDK is a hard dependency
    TurnDetection = None  # type: ignore

try:
    from google.genai import types as genai_types
except ImportError:  # pragma: no cover - arrives with livekit-plugins-google
    genai_types = None  # type: ignore

# Guarded like the other factories: typed `Any`, so mypy accepts the None branch
# whether or not the plugin happens to be installed where it runs.
google = optional_plugin("google")

logger = get_logger("factories")

DEFAULT_OPENAI_REALTIME_MODEL = "gpt-realtime-2.1"
DEFAULT_OPENAI_REALTIME_VOICE = "marin"
DEFAULT_GOOGLE_REALTIME_MODEL = "gemini-3.8-live"
DEFAULT_GOOGLE_REALTIME_VOICE = "Charon"

#: Gemini Live models LiveKit Inference serves (livekit-agents 1.8.8+). Through
#: Inference a session needs only the LiveKit project's credentials and is billed
#: to it, so a deployment without a Google key still gets the Gemini Live the user
#: chose instead of being moved to another vendor's realtime model.
INFERENCE_GEMINI_LIVE_MODELS = frozenset(
    {"gemini-3.8-live", "gemini-3.8-live-extended-thinking", "gemini-live"}
)


def _google_key_available(config: KwamiVoiceConfig) -> bool:
    """A Google key the plugin can use: the user's own, or this deployment's."""
    return bool(config.key_for("GOOGLE_API_KEY")) or bool(
        get_settings().provider_keys.get("GOOGLE_API_KEY")
    )


def _gemini_live_through_inference(config: KwamiVoiceConfig, model: str, text_only: bool):
    """Gemini Live on LiveKit Inference, or None when it cannot serve this session."""
    model = model or DEFAULT_GOOGLE_REALTIME_MODEL
    if model not in INFERENCE_GEMINI_LIVE_MODELS:
        return None
    if not _met((LIVEKIT_INFERENCE,), get_settings().provider_keys):
        return None
    logger.info("Using Gemini Live through LiveKit Inference: google/%s (no Google key)", model)
    return inference.RealtimeModel(
        model=f"google/{model}",
        voice=_realtime_voice("google", config.realtime_voice, DEFAULT_GOOGLE_REALTIME_VOICE),
        modalities=cast(Any, ["text"] if text_only else ["text", "audio"]),
    )


def _server_vad(config: KwamiVoiceConfig):
    """OpenAI's server-side turn detection, or NOT_GIVEN for the provider default.

    It was always `server_vad` with the Silero settings -- a 0.5 threshold and
    300 ms of silence -- which a door or a keyboard crosses: the model took the
    noise for the user starting to talk, cut its own answer, and with nothing
    said afterwards never replied. `semantic_vad` decides on what was said, not
    on loudness, and still interrupts for real speech.
    """
    if TurnDetection is None or config.turn_detection == "none":
        return NOT_GIVEN
    if config.turn_detection == "server_vad":
        return TurnDetection(
            type="server_vad",
            threshold=config.vad_threshold,
            prefix_padding_ms=300,
            silence_duration_ms=int(config.vad_min_silence_duration * 1000),
        )
    return TurnDetection(
        type="semantic_vad",
        eagerness="auto",
        create_response=True,
        interrupt_response=config.allow_interruptions,
    )


#: Gemini Live keeps every second of the call's audio in its context and bills
#: it again as input on every reply, so a long call grew dearer by the minute
#: (and stopped at Live's 15-minute audio limit). Past `trigger` tokens the
#: oldest turns slide out down to `target`: about 16 and 8 minutes of audio.
GEMINI_CONTEXT_TRIGGER_TOKENS = 32_000
GEMINI_CONTEXT_TARGET_TOKENS = 16_000


def _gemini_context_window() -> Any:
    """Gemini Live's sliding context window (the SDK arrives with the Google plugin)."""
    return genai_types.ContextWindowCompressionConfig(
        trigger_tokens=GEMINI_CONTEXT_TRIGGER_TOKENS,
        sliding_window=genai_types.SlidingWindow(target_tokens=GEMINI_CONTEXT_TARGET_TOKENS),
    )


def _gemini_activity_detection(config: KwamiVoiceConfig) -> Any:
    """Gemini Live's server-side turn detection, or NOT_GIVEN for its default.

    Live's default start-of-speech sensitivity is high: background noise counts
    as the user barging in, and Live drops the answer it was speaking. Low
    sensitivity needs clearer speech to start a turn; the end of the turn is
    left to Live's default, which does not cut Spanish pauses short.
    """
    if config.turn_detection == "none" or genai_types is None:
        return NOT_GIVEN
    start = (
        genai_types.StartSensitivity.START_SENSITIVITY_HIGH
        if config.turn_detection == "server_vad"
        else genai_types.StartSensitivity.START_SENSITIVITY_LOW
    )
    return genai_types.RealtimeInputConfig(
        automatic_activity_detection=genai_types.AutomaticActivityDetection(
            start_of_speech_sensitivity=start,
            prefix_padding_ms=300,
        ),
        activity_handling=(
            genai_types.ActivityHandling.START_OF_ACTIVITY_INTERRUPTS
            if config.allow_interruptions
            else genai_types.ActivityHandling.NO_INTERRUPTION
        ),
    )


def _gemini_modalities(text_only: bool) -> dict[str, Any]:
    """Live's answer modality: text for the hybrid pipeline, else its default (audio).

    Passed only when asked for, so the audio session is built exactly as before.
    """
    if not text_only or genai_types is None:
        return {}
    return {"modalities": [genai_types.Modality.TEXT]}


def _realtime_voice(provider: str, voice: str | None, default: str) -> str:
    """The provider's spelling of `voice`, or `default` if it doesn't offer it.

    A voice saved for another provider (the config default is OpenAI's
    "alloy") makes Gemini Live close the socket with 1007 at connect, which on
    the realtime pipeline means a silent agent rather than an error the user
    can see.
    """
    if not voice:
        return default
    resolved = resolve_realtime_voice(provider, voice)
    if resolved is None:
        logger.warning(
            "Realtime voice '%s' is not available for provider '%s'; using '%s'.",
            voice,
            provider,
            default,
        )
        return default
    return resolved


def _default_openai_realtime():
    return openai.realtime.RealtimeModel(
        model=DEFAULT_OPENAI_REALTIME_MODEL,
        voice=DEFAULT_OPENAI_REALTIME_VOICE,
    )


def create_realtime_model(config: KwamiVoiceConfig):
    """Create a Realtime model instance for ultra-low latency.

    On the hybrid pipeline it answers in text only, for the session's TTS to
    speak; `domain.pipelines.resolve_pipeline` only lets a model that can do
    that get here.
    """
    provider = (config.realtime_provider or "openai").lower()
    model = current_model(provider, strip_model_prefix(config.realtime_model or "", provider))
    text_only = config.pipeline_type == HYBRID_PIPELINE

    try:
        if provider == "openai":
            return openai.realtime.RealtimeModel(
                **config.key_for("OPENAI_API_KEY"),
                model=model or DEFAULT_OPENAI_REALTIME_MODEL,
                voice=_realtime_voice(
                    provider, config.realtime_voice, DEFAULT_OPENAI_REALTIME_VOICE
                ),
                temperature=config.llm_temperature,
                # Validated by the provider; the config carries plain strings.
                modalities=cast(
                    Any, ["text"] if text_only else config.realtime_modalities or ["text", "audio"]
                ),
                turn_detection=_server_vad(config),
            )

        if provider == "google":
            if not _google_key_available(config):
                served = _gemini_live_through_inference(config, model, text_only)
                if served is not None:
                    return served
            if google is None:
                logger.error(
                    "Realtime provider 'google' requested but livekit-plugins-google "
                    "is not installed; falling back to OpenAI Realtime."
                )
                return _default_openai_realtime()
            return google.beta.realtime.RealtimeModel(
                **config.key_for("GOOGLE_API_KEY"),
                model=model or DEFAULT_GOOGLE_REALTIME_MODEL,
                voice=_realtime_voice(
                    provider, config.realtime_voice, DEFAULT_GOOGLE_REALTIME_VOICE
                ),
                temperature=config.llm_temperature,
                realtime_input_config=_gemini_activity_detection(config),
                context_window_compression=_gemini_context_window(),
                **_gemini_modalities(text_only),
            )

        logger.warning(
            "Unknown realtime provider '%s'; falling back to OpenAI Realtime %s. "
            "The configured provider is NOT in use.",
            provider,
            DEFAULT_OPENAI_REALTIME_MODEL,
        )
        return _default_openai_realtime()

    except Exception:
        logger.exception(
            "Failed to create %s realtime model; falling back to OpenAI Realtime %s.",
            provider,
            DEFAULT_OPENAI_REALTIME_MODEL,
        )
        return _default_openai_realtime()
