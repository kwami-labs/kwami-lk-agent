"""Building a configured agent from a config object.

This decides the entire voice pipeline -- realtime model, or STT + LLM + TTS --
and it lived at module scope in `main.py` next to the `AgentServer` singleton
and a `load_dotenv()` side effect, so importing it meant starting a worker.
Nothing exercised it, including the realtime branch, which raised
AttributeError for every session it was asked to build.
"""

from __future__ import annotations

from typing import Any

from ..agent import KwamiAgent
from ..domain import KwamiConfig
from ..domain.pipelines import HYBRID_PIPELINE, REALTIME_PIPELINE, resolve_pipeline
from ..factories import create_llm, create_realtime_model, create_stt, create_tts
from ..factories.fallback import with_llm_fallback, with_stt_fallback, with_tts_fallback
from ..factories.vad import create_vad
from ..utils.logging import get_logger
from .turn_taking import agent_turn_handling

logger = get_logger("pipeline")


def create_agent_from_config(
    config: KwamiConfig,
    vad: Any,
    memory: Any = None,
    skip_greeting: bool = False,
) -> KwamiAgent:
    """Create a KwamiAgent with the pipeline its config asks for.

    Args:
        config: The Kwami configuration.
        vad: Voice Activity Detection instance.
        memory: Optional memory instance.
        skip_greeting: If True, skip the initial greeting (for reconfigurations).

    Returns:
        Configured KwamiAgent instance.
    """
    voice_config = config.voice
    # A Live model that only answers in audio cannot speak through a TTS: build
    # it with its own voice rather than open a socket it would close (1007).
    choice = resolve_pipeline(
        voice_config.pipeline_type, voice_config.realtime_provider, voice_config.realtime_model
    )
    if choice.adjusted:
        logger.warning(
            "Pipeline %s adjusted to %s: %s",
            voice_config.pipeline_type,
            choice.pipeline,
            choice.reason,
        )
        voice_config.pipeline_type = choice.pipeline  # type: ignore[assignment]

    # Reuses the prewarmed model unless this session actually asks for
    # different turn-taking; the VAD settings were previously ignored entirely.
    session_vad = create_vad(voice_config, prewarmed=vad)

    if voice_config.pipeline_type == REALTIME_PIPELINE:
        logger.info(
            "Using realtime pipeline: %s/%s",
            voice_config.realtime_provider,
            voice_config.realtime_model,
        )
        return KwamiAgent(
            config,
            vad=session_vad,
            memory=memory,
            llm=create_realtime_model(voice_config),
            skip_greeting=skip_greeting,
            turn_handling=agent_turn_handling(voice_config.pipeline_type),
        )

    if voice_config.pipeline_type == HYBRID_PIPELINE:
        logger.info(
            "Using hybrid pipeline: %s/%s thinks, TTS=%s/%s speaks",
            voice_config.realtime_provider,
            voice_config.realtime_model,
            voice_config.tts_provider,
            voice_config.tts_model,
        )
        return KwamiAgent(
            config,
            vad=session_vad,
            memory=memory,
            llm=create_realtime_model(voice_config),
            tts=with_tts_fallback(create_tts(voice_config), voice_config, create_tts),
            skip_greeting=skip_greeting,
            turn_handling=agent_turn_handling(voice_config.pipeline_type),
        )

    logger.info(
        "Using standard pipeline: STT=%s/%s, LLM=%s/%s, TTS=%s/%s",
        voice_config.stt_provider,
        voice_config.stt_model,
        voice_config.llm_provider,
        voice_config.llm_model,
        voice_config.tts_provider,
        voice_config.tts_model,
    )
    return KwamiAgent(
        config,
        vad=session_vad,
        memory=memory,
        # Each stage falls back to another provider with a key when the chosen
        # one fails (a spent quota, an outage): see factories/fallback.py.
        stt=with_stt_fallback(create_stt(voice_config), voice_config, create_stt, session_vad),
        llm=with_llm_fallback(create_llm(voice_config), voice_config, create_llm),
        tts=with_tts_fallback(create_tts(voice_config), voice_config, create_tts),
        skip_greeting=skip_greeting,
        turn_handling=agent_turn_handling(voice_config.pipeline_type),
    )
