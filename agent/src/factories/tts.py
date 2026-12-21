"""TTS (Text-to-Speech) Factory Module.

Provides comprehensive TTS creation with:
- Voice ID validation per provider
- API key validation
- Detailed error handling
- Provider-specific voice constants
- Caching support
"""

import re
from dataclasses import replace
from typing import Any

from livekit.agents import NOT_GIVEN, inference
from livekit.plugins import cartesia, deepgram, elevenlabs, openai

from ..constants import (
    CartesiaVoices,
    DeepgramVoices,
    ElevenLabsVoices,
    EnvVars,
    GoogleVoices,
    OpenAIModels,
    OpenAIVoices,
    TTSProviders,
    resolve_realtime_voice,
)
from ..domain import KwamiVoiceConfig
from ..domain.models import current_model
from ..settings import get_settings
from ..utils.logging import get_logger
from ..utils.provider import strip_model_prefix
from .availability import LIVEKIT_INFERENCE, _met
from .optional import optional_plugin

logger = get_logger("tts")

google = optional_plugin("google")


# =============================================================================
# API Key Validation
# =============================================================================


def _check_api_key(provider: str) -> bool:
    """Check if the required API key is set for a provider."""
    key_map = {
        TTSProviders.OPENAI: EnvVars.OPENAI,
        TTSProviders.ELEVENLABS: EnvVars.ELEVENLABS,
        TTSProviders.CARTESIA: EnvVars.CARTESIA,
        TTSProviders.DEEPGRAM: EnvVars.DEEPGRAM,
        TTSProviders.GOOGLE: EnvVars.GOOGLE,
        TTSProviders.GEMINI: EnvVars.GOOGLE,
    }
    env_vars = key_map.get(provider, [])
    if not env_vars:
        return True  # Unknown provider, assume OK

    settings = get_settings()
    if any(settings.has_provider_key(env_var) for env_var in env_vars):
        return True

    logger.warning("⚠️ %s not set for %s TTS", " or ".join(env_vars), provider)
    return False


#: A voice designed in LiveKit Cloud: "v_" and letters or digits. Not a Cartesia
#: UUID, so it only speaks through LiveKit Inference.
_LIVEKIT_VOICE = re.compile(r"^v_[A-Za-z0-9]{6,40}$")

#: The model LiveKit Cloud designs voices on. A "v_" voice with no model speaks on it.
LIVEKIT_VOICE_MODEL = "sonic-3.5"


def is_livekit_voice(voice: str | None) -> bool:
    """Whether a voice id is one designed in LiveKit Cloud ("v_...")."""
    return bool(voice) and bool(_LIVEKIT_VOICE.match(str(voice).strip()))


# =============================================================================
# TTS Factory
# =============================================================================


def create_tts(config: KwamiVoiceConfig):
    """Create TTS instance based on configuration.

    Args:
        config: Voice configuration with provider, model, voice, speed settings.

    Returns:
        TTS instance for the specified provider.

    Raises:
        VoiceProviderError: If creation fails and fallback is not possible/desired.
    """
    provider = config.tts_provider.lower()

    logger.info(
        "🔊 Creating TTS: provider=%s, model=%s, voice=%s",
        provider,
        config.tts_model,
        config.tts_voice,
    )

    # Check API key (warning only, don't block). A LiveKit voice needs none of
    # ours: LiveKit Inference bills the project.
    if not (provider == TTSProviders.CARTESIA and is_livekit_voice(config.tts_voice)):
        _check_api_key(provider)

    try:
        if provider == TTSProviders.OPENAI:
            return _create_openai_tts(config)

        elif provider == TTSProviders.ELEVENLABS:
            return _create_elevenlabs_tts(config)

        elif provider == TTSProviders.CARTESIA:
            return _create_cartesia_tts(config)

        elif provider == TTSProviders.DEEPGRAM:
            return _create_deepgram_tts(config)

        elif provider == TTSProviders.GOOGLE:
            return _create_google_tts(config)

        elif provider == TTSProviders.RIME:
            return _create_rime_tts(config)

        elif provider == TTSProviders.GEMINI:
            return _create_gemini_tts(config)

        else:
            logger.warning("Unknown TTS provider '%s', falling back to OpenAI", provider)
            return _fallback_to_openai_tts(config, provider)

    except Exception:
        logger.exception("Failed to create %s TTS; falling back to OpenAI", provider)
        return _fallback_to_openai_tts(config, provider)


def _fallback_to_openai_tts(config: KwamiVoiceConfig, attempted_provider: str):
    """Speak with a working voice and record that the configured provider is not in use.

    The config must be corrected, not just logged: `_update_tts_options` in the
    config handler re-detects the provider to validate incoming voice changes,
    so leaving `tts_provider` reading "elevenlabs" while another client is
    actually running made every later voice update validate against the wrong
    provider's voice list.
    """
    instance = _create_openai_tts(config)
    if config.tts_provider == attempted_provider:
        config.tts_provider = TTSProviders.OPENAI
    logger.warning(
        "TTS provider recorded as %s after '%s' could not be created; "
        "voice validation now follows its voice list.",
        config.tts_provider,
        attempted_provider,
    )
    return instance


# =============================================================================
# Provider-Specific Factories
# =============================================================================


#: OpenAI's female voices; the rest are male or neutral.
OPENAI_FEMALE_VOICES = frozenset({"coral", "nova", "sage", "shimmer", "marin"})


def _inference_available() -> bool:
    return _met((LIVEKIT_INFERENCE,), get_settings().provider_keys)


def _has_cartesia_key(config: KwamiVoiceConfig) -> bool:
    names = EnvVars.CARTESIA
    return bool(config.key_for(*names)) or any(map(get_settings().has_provider_key, names))


def _create_openai_tts(config: KwamiVoiceConfig):
    """An OpenAI voice, spoken by a Cartesia one of the same register.

    OpenAI shuts down its whole speech endpoint on 2027-01-06 and names no model that
    endpoint takes instead (developers.openai.com/api/docs/deprecations, read 2026-12-18).
    The config is corrected to what speaks, so the panel shows it and later voice changes
    are checked against the right list. Only a worker with neither a Cartesia key nor
    LiveKit Inference still asks OpenAI, for as long as it answers.
    """
    if _has_cartesia_key(config) or _inference_available():
        from .fallback import is_female_voice  # It imports this module.

        voice = (config.tts_voice or OpenAIVoices.DEFAULT).strip()
        female = voice.lower() in OPENAI_FEMALE_VOICES or is_female_voice(voice)
        spoken = replace(
            config,
            tts_provider=TTSProviders.CARTESIA,
            tts_model="sonic-3",
            tts_voice=CartesiaVoices.BRITISH_LADY if female else CartesiaVoices.BRITISH_NARRATOR,
        )
        try:
            instance = _create_cartesia_tts(spoken)
        except Exception:
            logger.exception("Could not build the Cartesia voice that replaces OpenAI's")
        else:
            logger.info("OpenAI's voices are retired; speaking with a Cartesia one instead")
            config.tts_provider = spoken.tts_provider
            config.tts_model = spoken.tts_model
            config.tts_voice = spoken.tts_voice
            return instance

    voice = config.tts_voice or OpenAIVoices.DEFAULT
    model = strip_model_prefix(config.tts_model or "", "openai") or OpenAIModels.TTS_1

    # Validate model
    if model not in OpenAIModels.ALL_TTS:
        logger.warning(
            "Model '%s' not supported by OpenAI TTS. Using '%s'. Valid: %s",
            model,
            OpenAIModels.TTS_1,
            ", ".join(sorted(OpenAIModels.ALL_TTS)),
        )
        model = OpenAIModels.TTS_1

    # Validate voice
    valid = OpenAIVoices.for_tts_model(model)
    if voice not in valid:
        logger.warning(
            "Voice '%s' not supported by OpenAI TTS %s. Using '%s'. Valid: %s",
            voice,
            model,
            OpenAIVoices.DEFAULT,
            ", ".join(sorted(valid)),
        )
        voice = OpenAIVoices.DEFAULT

    return openai.TTS(
        **config.key_for("OPENAI_API_KEY"),
        model=model,
        voice=voice,
        speed=float(config.tts_speed or 1.0),
    )


#: The speaking rates each engine takes; one left out has none to set (Gemini follows its
#: direction, Rime has no rate we can send). The app's slider has the same table
#: (kwami-app, src/lib/voiceCatalog.ts).
SPEED_RANGES: dict[str, tuple[float, float]] = {
    "openai": (0.25, 4.0),
    "cartesia": (0.6, 2.0),
    "elevenlabs": (0.8, 1.2),
    "deepgram": (0.7, 1.5),
    "google": (0.25, 2.0),
}

#: Deepgram refuses the whole request when it gets a rate for any other voice.
_DEEPGRAM_SPEED_VOICE = re.compile(r"^aura-2-[a-z]+-(en|es)$")


def voice_options(config: KwamiVoiceConfig) -> dict[str, Any]:
    """`tts_speed` and `tts_tuning` as the options their engine takes, built and live.

    Empty when the engine has no speaking rate. LiveKit's own voices, the default one
    included, were built without it, so the slider moved and nothing changed.
    """
    provider = config.tts_provider.lower()
    if provider not in SPEED_RANGES:
        return {}
    low, high = SPEED_RANGES[provider]
    rate = min(max(float(config.tts_speed or 1.0), low), high)
    tuning = config.tts_tuning.get(provider, {})
    if provider == TTSProviders.GOOGLE:
        return {"speaking_rate": rate}
    if provider == TTSProviders.CARTESIA and (
        is_livekit_voice(config.tts_voice)
        or (not _has_cartesia_key(config) and _inference_available())
    ):
        return {"extra_kwargs": {"speed": rate, **tuning}}
    if provider == TTSProviders.DEEPGRAM:
        return {"speed": rate} if _DEEPGRAM_SPEED_VOICE.match(config.tts_voice or "") else {}
    if provider == TTSProviders.ELEVENLABS:
        if not elevenlabs_key(config, config.tts_voice):
            return {}  # Served by LiveKit Inference, which takes none of it.
        # The plugin takes the rate only with these two: ElevenLabs' own defaults.
        settings = {"stability": 0.5, "similarity_boost": 0.75, **tuning, "speed": rate}
        return {"voice_settings": elevenlabs.VoiceSettings(**settings)}
    return {"speed": rate, **tuning}


def _built_options(config: KwamiVoiceConfig) -> dict[str, Any]:
    """`voice_options` at build time: nothing when nothing was set, so a voice keeps its own."""
    untouched = float(config.tts_speed or 1.0) == 1.0 and not config.tts_tuning.get(
        config.tts_provider.lower()
    )
    return {} if untouched else voice_options(config)


def session_language(config: KwamiVoiceConfig) -> str:
    """The session's language as a bare code ("es-ES" -> "es"), or "" for multi."""
    language = (config.stt_language or "").split("-")[0].lower()
    return "" if language == "multi" else language


#: Voices designed for the characters (the app's `voicePersonas.ts`). They live in this
#: deployment's ElevenLabs account, so a user's own key cannot speak them.
DESIGNED_ELEVENLABS_VOICES = frozenset(
    {
        "hJ8c5S51sAyQqz7QaCFy",  # Cine
        "gPMMGH6RuQIzTEF7tPvh",  # Grave
        "qSukQ8DWG391NxzhQB8J",  # Sobrio
        "TPiookPUZQ1R0cC2Enwe",  # Claro
        "WHOJDqzCafRk2dAUIxxB",  # Británico
        "tjU8IXOtwi9SR61U8hgY",  # Seco
        "7DhuphZTKDjiMKbUjawV",  # Irlandesa
        "r38nWKEfEkdcb3l6HqyC",  # Serena
    }
)


def elevenlabs_key(config: KwamiVoiceConfig | None = None, voice: str = "") -> str:
    """The user's ElevenLabs key, else ours under either spelling, else "".

    Ours first for a `voice` that only our account has.
    """
    own = config.key_for(*EnvVars.ELEVENLABS).get("api_key", "") if config is not None else ""
    keys = get_settings().provider_keys
    ours = next((keys[name] for name in EnvVars.ELEVENLABS if keys.get(name)), "")
    return (ours or own) if voice in DESIGNED_ELEVENLABS_VOICES else (own or ours)


def _create_elevenlabs_tts(config: KwamiVoiceConfig):
    """ElevenLabs TTS: the plugin on our own key, LiveKit Inference without one.

    Inference was the only path, so the agent's ELEVEN_API_KEY was never used,
    and on 2026-10-18 Inference answered "model not found" for
    elevenlabs/eleven_turbo_v2_5, which left the provider unusable.
    """
    voice_id = config.tts_voice or ElevenLabsVoices.DEFAULT

    # ElevenLabs uses 20-char alphanumeric voice IDs (e.g. "21m00Tcm4TlvDq8ikWAM").
    # Short names like "nova" or "alloy" are OpenAI voices that leak through when
    # the TTS provider is changed but the voice isn't updated. Fall back to default.
    if voice_id and voice_id not in ElevenLabsVoices.ALL and len(voice_id) < 15:
        logger.warning(
            "Voice '%s' is not a valid ElevenLabs voice ID. Using default: %s",
            voice_id,
            ElevenLabsVoices.DEFAULT,
        )
        voice_id = ElevenLabsVoices.DEFAULT

    model = strip_model_prefix(config.tts_model or "", "elevenlabs") or "eleven_turbo_v2_5"

    # Normalize model name: dashes to underscores, dots to underscores
    # Valid format: eleven_flash_v2_5, eleven_turbo_v2_5, etc.
    model = model.replace("-", "_").replace(".", "_")

    # Flash and Turbo v2.5 read every sentence as the language they guess
    # unless told; a short Spanish reply then came out with English phonetics.
    # Models without language enforcement ignore it.
    language = session_language(config) or NOT_GIVEN

    api_key = elevenlabs_key(config, voice_id)
    if api_key:
        logger.info("🔊 Using the ElevenLabs plugin: %s:%s", model, voice_id)
        return elevenlabs.TTS(
            voice_id=voice_id,
            model=model,
            api_key=api_key,
            language=language,
            **_built_options(config),
        )

    # Format: "elevenlabs/model:voice_id"
    model_string = f"elevenlabs/{model}"

    logger.info("🔊 Using LiveKit Inference for ElevenLabs: %s:%s", model_string, voice_id)

    return inference.TTS(
        model=model_string,
        voice=voice_id,
        language=language,
    )


def _create_rime_tts(config: KwamiVoiceConfig):
    """Create Rime TTS using LiveKit Inference.

    Supported models: rime/arcana, rime/mistv2
    Voices: astra, celeste, luna, ursa, orion, etc.
    """
    voice = config.tts_voice or "luna"
    model = strip_model_prefix(config.tts_model or "", "rime") or "arcana"

    # Use LiveKit Inference for Rime - format: "rime/model:voice"
    model_string = f"rime/{model}"

    logger.info("🔊 Using LiveKit Inference for Rime: %s:%s", model_string, voice)

    return inference.TTS(
        model=model_string,
        voice=voice,
    )


def _create_cartesia_tts(config: KwamiVoiceConfig):
    """Create Cartesia TTS.

    A voice designed in LiveKit carries a "v_" id and is served through LiveKit
    Inference; Cartesia's own library voices (UUID ids) use the direct plugin.
    """
    voice = config.tts_voice or CartesiaVoices.DEFAULT

    # Check for friendly name mapping
    if voice.lower() in CartesiaVoices.NAME_MAP:
        voice = CartesiaVoices.NAME_MAP[voice.lower()]

    livekit_voice = is_livekit_voice(voice)
    # Inference also serves Cartesia's library voices, for a worker with no Cartesia key.
    through_livekit = livekit_voice or (not _has_cartesia_key(config) and _inference_available())
    # A LiveKit voice is designed on Sonic 3.5; one saved without a model speaks there.
    default_model = LIVEKIT_VOICE_MODEL if livekit_voice else "sonic-3"
    model = strip_model_prefix(config.tts_model or "", "cartesia")
    # Cartesia only has Sonic models. The config's own default is OpenAI's "tts-1",
    # which reached Cartesia as "cartesia/tts-1" when a save carried no model.
    if not model.startswith("sonic"):
        model = default_model

    # Without it the plugin speaks English: a Spanish voice then reads Spanish
    # text with English phonetics. Cartesia takes the bare code ("es").
    language = session_language(config)

    # Voices designed in LiveKit carry a "v_" id, not a Cartesia UUID. The direct
    # plugin rejects them ("voice ID must be a valid UUID"), so route them through
    # LiveKit Inference, the way Rime and the ElevenLabs fallback already do.
    if through_livekit:
        voice = voice.strip()
        logger.info("🔊 Using LiveKit Inference for Cartesia: cartesia/%s:%s", model, voice)
        return inference.TTS(
            model=f"cartesia/{model}",
            voice=voice,
            language=language or NOT_GIVEN,
            **_built_options(config),
        )

    # The direct Cartesia plugin takes UUID voice IDs only.
    if voice and len(voice) < 30 and "-" not in voice:
        logger.warning(
            "Voice '%s' may be invalid for Cartesia (expected UUID format). Using default: %s",
            voice,
            CartesiaVoices.DEFAULT,
        )
        voice = CartesiaVoices.DEFAULT

    return cartesia.TTS(
        **config.key_for("CARTESIA_API_KEY"),
        model=model,
        voice=voice,
        **_built_options(config),
        encoding="pcm_s16le",
        # The plugin's own default when there is no single language to pin.
        language=language or "en",
    )


#: A full Aura model id, voice and language included: aura-asteria-en, aura-2-thalia-en.
_DEEPGRAM_TTS_MODEL = re.compile(r"^aura-(2-)?[a-z]+-[a-z]{2}$")


def _create_deepgram_tts(config: KwamiVoiceConfig):
    """Create Deepgram Aura TTS with voice validation."""
    voice = config.tts_voice or DeepgramVoices.DEFAULT

    # An Aura 2 voice is a whole model id, and what the user picked last: the
    # family in `tts_model` ("aura-2") does not say which of them to speak with.
    if _DEEPGRAM_TTS_MODEL.match(voice):
        return deepgram.TTS(
            model=voice, **_built_options(config), **config.key_for("DEEPGRAM_API_KEY")
        )

    if voice not in DeepgramVoices.ALL:
        logger.warning(
            "Voice '%s' not in known Deepgram voices. Using '%s'. Valid: %s",
            voice,
            DeepgramVoices.DEFAULT,
            ", ".join(sorted(DeepgramVoices.ALL)),
        )
        voice = DeepgramVoices.DEFAULT

    # Deepgram model includes voice (e.g., "aura-asteria-en"). Anything else is
    # not a Deepgram model: the config default is OpenAI's "tts-1" and the app
    # sends the family "aura-1", and Deepgram answered 400 to both on LiveKit
    # Cloud (2026-10-18).
    model = strip_model_prefix(config.tts_model or "", "deepgram")
    if not _DEEPGRAM_TTS_MODEL.match(model):
        model = f"aura-{voice}-en"

    return deepgram.TTS(model=model, **config.key_for("DEEPGRAM_API_KEY"))


def _create_google_tts(config: KwamiVoiceConfig):
    """Create Google Cloud TTS with fallback handling."""
    if google is None:
        logger.warning("Google TTS plugin not installed, falling back to OpenAI")
        return _create_openai_tts(config)

    # Cloud Text-to-Speech authenticates with a service account only. Without
    # one the plugin fails later with an opaque auth error; GOOGLE_API_KEY is
    # what Gemini TTS uses, and it does not count here.
    if not get_settings().has_provider_key("GOOGLE_APPLICATION_CREDENTIALS"):
        raise ValueError(
            "Google Cloud TTS needs GOOGLE_APPLICATION_CREDENTIALS (a service account); "
            "GOOGLE_API_KEY only serves the 'gemini' TTS provider"
        )

    voice = config.tts_voice or GoogleVoices.DEFAULT

    return google.TTS(
        voice_name=voice,
        speaking_rate=float(config.tts_speed or 1.0),
    )


DEFAULT_GEMINI_TTS_MODEL = "gemini-3.8-flash-tts"
DEFAULT_GEMINI_TTS_VOICE = "Charon"


def gemini_tts_instructions(direction: str) -> str | None:
    """The direction in Google's prompt structure for Gemini TTS.

    The plugin sends `f'{instructions}:\\n"{text}"'` for every sentence, so this
    ends where the transcript begins. It is the structure the character
    samples the user chose were generated with (audio profile, scene,
    director's notes, transcript); a bare one-line style sounded flatter.
    None leaves the plugin's own neutral instruction in place.
    """
    direction = direction.strip()
    if not direction:
        return None
    return (
        "# AUDIO PROFILE\n"
        f"{direction}\n\n"
        "## THE SCENE\n"
        "La voz llega por el auricular del usuario, cercana y clara, mientras trabaja.\n\n"
        "### DIRECTOR'S NOTES\n"
        "Respeta exactamente el perfil, la entonación, el ritmo y la actitud descritos. "
        "Lee el texto tal cual, sin añadir ni omitir palabras.\n\n"
        "#### TRANSCRIPT"
    )


def _create_gemini_tts(config: KwamiVoiceConfig):
    """Gemini TTS: a prebuilt Gemini voice steered by the character's direction."""
    if google is None:
        logger.warning("Google plugin not installed, falling back to OpenAI TTS")
        return _create_openai_tts(config)

    instructions = gemini_tts_instructions(config.tts_style)
    model = current_model("google", strip_model_prefix(config.tts_model or "", "gemini"))
    # Only a Gemini model: the config default is OpenAI's "tts-1", which would
    # otherwise ride along into a Gemini request and 404.
    if not model.startswith("gemini-"):
        model = DEFAULT_GEMINI_TTS_MODEL
    # Likewise only a Gemini prebuilt voice (Live and TTS share them): the
    # config default is OpenAI's "nova", which Gemini rejects.
    voice = resolve_realtime_voice("google", config.tts_voice) or DEFAULT_GEMINI_TTS_VOICE
    return google.beta.GeminiTTS(
        **config.key_for("GOOGLE_API_KEY"),
        model=model,
        voice_name=voice,
        **({"instructions": instructions} if instructions else {}),
    )


# =============================================================================
# Utility Functions
# =============================================================================


def get_available_providers() -> list[str]:
    """Get list of available TTS providers based on installed plugins."""
    # ElevenLabs is served through LiveKit Inference and its plugin is a
    # mandatory dependency, so it is always available.
    providers = [
        TTSProviders.OPENAI,
        TTSProviders.DEEPGRAM,
        TTSProviders.CARTESIA,
        TTSProviders.RIME,
        TTSProviders.ELEVENLABS,
    ]

    if google is not None:
        providers.append(TTSProviders.GOOGLE)
        providers.append(TTSProviders.GEMINI)

    return providers


def get_voices_for_provider(provider: str) -> list[str]:
    """Get list of valid voice IDs for a provider."""
    provider = provider.lower()

    if provider == TTSProviders.OPENAI:
        return list(OpenAIVoices.STANDARD)
    elif provider == TTSProviders.ELEVENLABS:
        return list(ElevenLabsVoices.ALL)
    elif provider == TTSProviders.DEEPGRAM:
        return list(DeepgramVoices.ALL)
    elif provider == TTSProviders.CARTESIA:
        return list(CartesiaVoices.NAME_MAP.keys())  # Return friendly names
    elif provider == TTSProviders.GOOGLE:
        return [GoogleVoices.STUDIO_O, GoogleVoices.STUDIO_Q]

    return []


def get_default_voice(provider: str) -> str:
    """Get the default voice ID for a provider."""
    provider = provider.lower()

    defaults = {
        TTSProviders.OPENAI: OpenAIVoices.DEFAULT,
        TTSProviders.ELEVENLABS: ElevenLabsVoices.DEFAULT,
        TTSProviders.CARTESIA: CartesiaVoices.DEFAULT,
        TTSProviders.DEEPGRAM: DeepgramVoices.DEFAULT,
        TTSProviders.GOOGLE: GoogleVoices.DEFAULT,
    }

    return defaults.get(provider, "default")
