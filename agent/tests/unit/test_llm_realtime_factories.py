"""LLM and realtime-model construction.

Both factories are built never to raise: a provider that cannot be constructed
degrades to OpenAI rather than killing the session. Every degradation path here
is reached through real behaviour -- a missing credential our own code checks
for, an uninstalled optional plugin -- not by patching the thing under test.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from src.domain import KwamiVoiceConfig
from src.factories import llm as llm_module
from src.factories import realtime as realtime_module
from src.factories.llm import create_llm, temperature_for
from src.factories.realtime import (
    DEFAULT_OPENAI_REALTIME_MODEL,
    create_realtime_model,
)


def voice(**overrides) -> KwamiVoiceConfig:
    return KwamiVoiceConfig(**overrides)


@pytest.fixture(autouse=True)
def keys(fake_key):
    # GOOGLE_API_KEY too: without it Gemini Live goes to LiveKit Inference, which
    # has its own tests at the end of this module.
    for name in ("OPENAI_API_KEY", "GOOGLE_API_KEY", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"):
        fake_key(name)


# =============================================================================
# temperature_for
# =============================================================================


def test_a_fixed_temperature_model_is_forced_to_one() -> None:
    """These models reject any temperature but the default with a 400."""
    assert temperature_for(voice(llm_temperature=0.2), "o1-preview") == 1.0


def test_matching_is_by_prefix_not_substring() -> None:
    """The bug this replaced: `"o1-" in model` forced temperature 1.0 on any
    model whose name merely contained it, such as llama-o1-8b."""
    assert temperature_for(voice(llm_temperature=0.2), "llama-o1-8b") == 0.2


def test_an_ordinary_model_keeps_its_temperature() -> None:
    assert temperature_for(voice(llm_temperature=0.3), "gpt-4o-mini") == 0.3


def test_no_model_keeps_the_configured_temperature() -> None:
    assert temperature_for(voice(llm_temperature=0.4), "") == 0.4


# =============================================================================
# create_llm
# =============================================================================


def test_openai_is_constructed() -> None:
    instance = create_llm(voice(llm_provider="openai", llm_model="gpt-4o-mini"))

    assert instance is not None


def test_a_prefixed_model_is_stripped() -> None:
    assert create_llm(voice(llm_provider="openai", llm_model="openai/gpt-4o-mini")) is not None


@pytest.mark.parametrize("provider", ["deepseek", "cerebras", "ollama"])
def test_openai_protocol_providers_construct(provider: str, fake_key) -> None:
    """These reach their endpoint through an openai.LLM helper rather than a
    dedicated plugin."""
    fake_key("DEEPSEEK_API_KEY", "CEREBRAS_API_KEY")

    assert create_llm(voice(llm_provider=provider)) is not None


def test_mistral_uses_its_own_key(fake_key) -> None:
    """This used to route through `with_x_ai`, which reached the right endpoint
    but read XAI_API_KEY -- so a deployment that correctly set MISTRAL_API_KEY
    failed with "XAI API key is required"."""
    fake_key("MISTRAL_API_KEY")

    assert create_llm(voice(llm_provider="mistral")) is not None


def test_mistral_without_its_key_falls_back(env_setting, caplog) -> None:
    """A real ValueError from our own check, through the catch-all, to OpenAI."""
    env_setting("MISTRAL_API_KEY", None)

    with caplog.at_level(logging.WARNING):
        instance = create_llm(voice(llm_provider="mistral"))

    assert instance is not None
    assert "MISTRAL_API_KEY is required" in caplog.text


@pytest.mark.parametrize("provider", ["google", "anthropic", "groq"])
def test_an_uninstalled_plugin_falls_back_to_openai(
    provider: str, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """These three need their own livekit-plugins package; without it the
    session must still get an LLM."""
    monkeypatch.setattr(llm_module, provider, None)

    with caplog.at_level(logging.WARNING):
        instance = create_llm(voice(llm_provider=provider))

    assert instance is not None
    assert "plugin not installed" in caplog.text


def test_no_provider_configured_falls_back(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        instance = create_llm(voice(llm_provider=""))

    assert instance is not None
    assert "no provider configured" in caplog.text


def test_an_unknown_provider_falls_back(caplog) -> None:
    with caplog.at_level(logging.WARNING):
        instance = create_llm(voice(llm_provider="nonesuch"))

    assert instance is not None
    assert "plugin not installed" in caplog.text


# =============================================================================
# create_realtime_model
# =============================================================================


def test_openai_realtime_is_constructed() -> None:
    instance = create_realtime_model(voice(realtime_provider="openai"))

    assert instance is not None


def test_the_realtime_model_prefix_is_stripped() -> None:
    assert (
        create_realtime_model(
            voice(realtime_provider="openai", realtime_model="openai/gpt-realtime")
        )
        is not None
    )


def test_no_provider_defaults_to_openai() -> None:
    assert create_realtime_model(voice(realtime_provider="")) is not None


def test_an_unknown_realtime_provider_falls_back(caplog) -> None:
    """The log has to say the configured provider is not in use; a silent
    fallback reads as the setting having worked."""
    with caplog.at_level(logging.WARNING):
        instance = create_realtime_model(voice(realtime_provider="nonesuch"))

    assert instance is not None
    assert "NOT in use" in caplog.text
    assert DEFAULT_OPENAI_REALTIME_MODEL in caplog.text


def test_google_realtime_without_the_plugin_falls_back(
    monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    monkeypatch.setattr(realtime_module, "google", None)

    with caplog.at_level(logging.ERROR):
        instance = create_realtime_model(voice(realtime_provider="google"))

    assert instance is not None
    assert "livekit-plugins-google" in caplog.text


def test_turn_detection_is_omitted_when_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Older plugin builds have no TurnDetection; the provider's own default
    applies rather than the session failing to start."""
    monkeypatch.setattr(realtime_module, "TurnDetection", None)

    assert create_realtime_model(voice(realtime_provider="openai")) is not None


def test_a_construction_failure_falls_back_to_openai(caplog) -> None:
    """A realtime model that cannot be built must not end the call."""
    instance = create_realtime_model(
        voice(realtime_provider="openai", realtime_modalities=["not-a-modality"])
    )

    assert instance is not None


# =============================================================================
# Optional plugins
#
# google, anthropic and groq are extras and none is installed in the locked
# environment, so the lines that call their constructors cannot reach a real
# SDK. The stand-ins below have strict keyword signatures, so what is pinned is
# *our* call shape -- drop a kwarg or rename one and these fail. The real
# constructors are exercised only where the extra is installed.
# =============================================================================


class StrictLLMPlugin:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def LLM(self, *, model: str, **kwargs: float):  # noqa: N802
        allowed = {
            "temperature",
            "_strict_tool_schema",
            "caching",
            "max_tokens",
            "max_output_tokens",
            "thinking_config",
        }
        assert set(kwargs) <= allowed, kwargs
        self.calls.append({"model": model, **kwargs})
        return f"llm:{model}"


@pytest.mark.parametrize(
    ("provider", "default_model", "sent"),
    [
        (
            "google",
            "gemini-3.5-flash-lite",
            {
                "temperature": 0.25,
                "thinking_config": {"thinking_level": "minimal"},
                "max_output_tokens": 1024,
            },
        ),
        # Claude 5 answers 400 to any temperature, so none is sent.
        (
            "anthropic",
            "claude-haiku-5-5",
            {"_strict_tool_schema": False, "caching": "ephemeral", "max_tokens": 1024},
        ),
        ("groq", "openai/gpt-oss-120b", {"temperature": 0.25}),
    ],
)
def test_an_installed_plugin_receives_the_model_and_temperature(
    provider: str, default_model: str, sent: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin = StrictLLMPlugin()
    monkeypatch.setattr(llm_module, provider, plugin)

    result = create_llm(voice(llm_provider=provider, llm_model="", llm_temperature=0.25))

    assert result == f"llm:{default_model}"
    assert plugin.calls == [{"model": default_model, **sent}]


@pytest.mark.parametrize(
    ("model", "takes_temperature"),
    [
        ("claude-opus-4-6", True),
        ("claude-sonnet-4-6", True),
        ("claude-haiku-4-5-20251001", True),
        ("claude-opus-4-7", False),
        ("claude-opus-4-8", False),
        ("claude-sonnet-5-5", False),
        ("claude-fable-5-1", False),
    ],
)
def test_temperature_reaches_only_the_claude_models_that_accept_it(
    model: str, takes_temperature: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin = StrictLLMPlugin()
    monkeypatch.setattr(llm_module, "anthropic", plugin)

    create_llm(voice(llm_provider="anthropic", llm_model=model, llm_temperature=0.25))

    assert ("temperature" in plugin.calls[0]) is takes_temperature


def test_claude_tools_are_not_sent_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    """Anthropic takes at most 20 strict tools and the agent has more, so a
    strict schema turned every Claude request into a 400."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    result = create_llm(voice(llm_provider="anthropic", llm_model="claude-sonnet-5-5"))

    assert result._opts.strict_tool_schema is False


@pytest.mark.parametrize("provider", ["google", "anthropic", "groq"])
def test_an_explicit_model_reaches_an_installed_plugin(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin = StrictLLMPlugin()
    monkeypatch.setattr(llm_module, provider, plugin)

    create_llm(voice(llm_provider=provider, llm_model=f"{provider}/chosen-model"))

    assert plugin.calls[0]["model"] == "chosen-model"


class StrictGoogleRealtime:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.input_configs: list[Any] = []
        self.windows: list[Any] = []
        self.beta = self

    @property
    def realtime(self):
        return self

    def RealtimeModel(  # noqa: N802
        self,
        *,
        model: str,
        voice: str,
        temperature: float,
        realtime_input_config: Any,
        context_window_compression: Any,
    ):
        self.calls.append({"model": model, "voice": voice, "temperature": temperature})
        self.input_configs.append(realtime_input_config)
        self.windows.append(context_window_compression)
        return f"realtime:{model}"


def test_installed_google_realtime_receives_model_voice_and_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plugin = StrictGoogleRealtime()
    monkeypatch.setattr(realtime_module, "google", plugin)

    result = create_realtime_model(
        voice(
            realtime_provider="google",
            realtime_model="",
            realtime_voice="Puck",
            llm_temperature=0.6,
        )
    )

    assert result == "realtime:gemini-3.8-live"
    assert plugin.calls == [{"model": "gemini-3.8-live", "voice": "Puck", "temperature": 0.6}]


def test_an_openai_voice_on_gemini_falls_back_to_the_google_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Gemini Live closes the socket with 1007 for "alloy": a silent agent."""
    plugin = StrictGoogleRealtime()
    monkeypatch.setattr(realtime_module, "google", plugin)

    create_realtime_model(
        voice(realtime_provider="google", realtime_model="", realtime_voice="alloy")
    )

    assert plugin.calls[0]["voice"] == "Charon"


def test_a_realtime_construction_failure_is_logged_before_the_fallback(env_setting, caplog) -> None:
    """The catch-all has one limit worth stating: its fallback is *also*
    OpenAI Realtime, so when the reason the provider failed is a missing
    OPENAI_API_KEY, the fallback cannot succeed either and the error reaches
    the caller. The log still names the provider first.
    """
    env_setting("OPENAI_API_KEY", None)

    with caplog.at_level(logging.ERROR), pytest.raises(Exception):
        create_realtime_model(voice(realtime_provider="openai"))

    assert "Failed to create openai realtime model" in caplog.text


def test_no_realtime_voice_uses_the_providers_default(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = StrictGoogleRealtime()
    monkeypatch.setattr(realtime_module, "google", plugin)

    create_realtime_model(voice(realtime_provider="google", realtime_model="", realtime_voice=""))

    assert plugin.calls[0]["voice"] == "Charon"


# =============================================================================
# Realtime turn detection: noise must not count as the user talking
# =============================================================================


def test_openai_realtime_waits_for_meaning_not_loudness() -> None:
    from src.factories.realtime import _server_vad

    detection = _server_vad(voice())
    assert detection.type == "semantic_vad"
    assert detection.interrupt_response is True
    assert _server_vad(voice(allow_interruptions=False)).interrupt_response is False


def test_openai_server_vad_is_still_available_on_request() -> None:
    from src.factories.realtime import _server_vad

    detection = _server_vad(
        voice(turn_detection="server_vad", vad_threshold=0.7, vad_min_silence_duration=0.6)
    )
    assert detection.type == "server_vad"
    assert detection.threshold == 0.7
    assert detection.silence_duration_ms == 600


def test_none_leaves_the_providers_own_turn_detection() -> None:
    from livekit.agents.types import NOT_GIVEN

    from src.factories.realtime import _gemini_activity_detection, _server_vad

    assert _server_vad(voice(turn_detection="none")) is NOT_GIVEN
    assert _gemini_activity_detection(voice(turn_detection="none")) is NOT_GIVEN


def test_gemini_live_needs_clear_speech_to_start_a_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    from google.genai import types

    plugin = StrictGoogleRealtime()
    monkeypatch.setattr(realtime_module, "google", plugin)

    create_realtime_model(voice(realtime_provider="google", realtime_model=""))

    detection = plugin.input_configs[0].automatic_activity_detection
    assert detection.start_of_speech_sensitivity == types.StartSensitivity.START_SENSITIVITY_LOW
    assert detection.disabled is None, "disabled would mean manual turns: a silent agent"
    assert (
        plugin.input_configs[0].activity_handling
        == types.ActivityHandling.START_OF_ACTIVITY_INTERRUPTS
    )


def test_gemini_live_honours_the_interruption_and_server_vad_choices() -> None:
    from google.genai import types

    from src.factories.realtime import _gemini_activity_detection

    config = _gemini_activity_detection(
        voice(turn_detection="server_vad", allow_interruptions=False)
    )
    assert (
        config.automatic_activity_detection.start_of_speech_sensitivity
        == types.StartSensitivity.START_SENSITIVITY_HIGH
    )
    assert config.activity_handling == types.ActivityHandling.NO_INTERRUPTION


def test_a_saved_model_openai_withdrew_is_replaced(monkeypatch):
    from src.factories import llm as llm_factory

    built = {}
    monkeypatch.setattr(
        llm_factory, "_openai_llm", lambda _config, model, **_kw: built.setdefault("model", model)
    )

    llm_factory._build(object(), "openai", "gpt-5.1-chat-latest")

    assert built["model"] == "gpt-6-luna"


# =============================================================================
# Gemini Live through LiveKit Inference
# =============================================================================


@pytest.fixture
def no_google_key(env_setting):
    env_setting("GOOGLE_API_KEY", None)


def test_without_a_google_key_gemini_live_runs_on_livekit_inference(
    no_google_key, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin = StrictGoogleRealtime()
    monkeypatch.setattr(realtime_module, "google", plugin)

    result = create_realtime_model(
        voice(realtime_provider="google", realtime_model="", realtime_voice="Puck")
    )

    assert type(result).__module__ == "livekit.agents.inference.realtime.openai"
    assert result.model == "google/gemini-3.8-live"
    assert result._opts.voice == "Puck"
    assert plugin.calls == []


def test_on_the_hybrid_pipeline_inference_gemini_answers_in_text(no_google_key) -> None:
    result = create_realtime_model(
        voice(
            pipeline_type="hybrid",
            realtime_provider="google",
            realtime_model="gemini-3.8-live",
            realtime_voice="Charon",
        )
    )

    assert result._opts.modalities == ["text"]


class KeyedGoogleRealtime(StrictGoogleRealtime):
    """The same strict stand-in, for a call that carries the user's own key."""

    def RealtimeModel(self, *, api_key: str, **kwargs: Any):  # noqa: N802
        self.calls.append({"api_key": api_key})
        return super().RealtimeModel(**kwargs)


def test_a_users_own_google_key_keeps_the_google_plugin(
    no_google_key, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin = KeyedGoogleRealtime()
    monkeypatch.setattr(realtime_module, "google", plugin)
    config = voice(realtime_provider="google", realtime_model="", realtime_voice="Puck")
    config.user_keys = {"GOOGLE_API_KEY": "their-own-key"}

    assert create_realtime_model(config) == "realtime:gemini-3.8-live"
    assert plugin.calls[0] == {"api_key": "their-own-key"}


def test_a_model_inference_does_not_serve_stays_on_the_plugin(
    no_google_key, monkeypatch: pytest.MonkeyPatch
) -> None:
    plugin = StrictGoogleRealtime()
    monkeypatch.setattr(realtime_module, "google", plugin)

    result = create_realtime_model(
        voice(realtime_provider="google", realtime_model="gemini-2.5-flash-native-audio")
    )

    assert result == "realtime:gemini-2.5-flash-native-audio"


def test_without_livekit_credentials_there_is_no_inference_either(
    no_google_key, env_setting, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_setting("LIVEKIT_API_KEY", None)
    plugin = StrictGoogleRealtime()
    monkeypatch.setattr(realtime_module, "google", plugin)

    config = voice(realtime_provider="google", realtime_model="")
    assert create_realtime_model(config) == "realtime:gemini-3.8-live"


def test_the_app_offers_gemini_live_on_livekit_credentials_alone(env_setting) -> None:
    from src.factories.availability import REALTIME_REQUIREMENTS, _met

    assert _met(REALTIME_REQUIREMENTS["google"], {"GOOGLE_API_KEY": "k"})
    assert _met(
        REALTIME_REQUIREMENTS["google"], {"LIVEKIT_API_KEY": "k", "LIVEKIT_API_SECRET": "s"}
    )
    assert not _met(REALTIME_REQUIREMENTS["google"], {"LIVEKIT_API_KEY": "k"})


def test_gemini_live_slides_old_turns_out_instead_of_rebilling_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plugin = StrictGoogleRealtime()
    monkeypatch.setattr(realtime_module, "google", plugin)

    create_realtime_model(voice(realtime_provider="google", realtime_model=""))

    (window,) = plugin.windows
    assert window.trigger_tokens == realtime_module.GEMINI_CONTEXT_TRIGGER_TOKENS
    assert window.sliding_window.target_tokens == realtime_module.GEMINI_CONTEXT_TARGET_TOKENS
