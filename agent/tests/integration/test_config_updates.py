"""Partial config updates: `updateType` messages from a live frontend.

`handle_config_update` and `handle_full_config` both catch every exception and
only log, so a test that gets the shape wrong passes green while asserting
nothing. Everything here asserts on the resulting agent or config, never on the
absence of a raise.

The agent is a real KwamiAgent wherever the path touches instructions or tools,
because those go through the framework.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from livekit.plugins import deepgram

from src.agent import KwamiAgent
from src.domain import KwamiConfig
from src.handlers.config_handler import (
    _update_stt_if_needed,
    _update_tts_options,
    handle_config_update,
    update_memory,
    update_soul,
    update_tools,
)
from src.memory.context import MemoryContext
from src.session import SessionState


class FakeSession:
    def __init__(self) -> None:
        self.agent: Any = None

    def update_agent(self, agent: Any) -> None:
        self.agent = agent


class RecordingTTS:
    """Stands in for a plugin TTS that supports live option updates."""

    def __init__(self, provider: str = "", model: str = "") -> None:
        self.provider = provider
        self.model = model
        self.updates: list[dict[str, Any]] = []
        self.fail = False

    def update_options(self, **kwargs: Any) -> None:
        if self.fail:
            raise RuntimeError("plugin refused the update")
        self.updates.append(kwargs)


class RecordingSTT:
    def __init__(self) -> None:
        self.updates: list[dict[str, Any]] = []

    def update_options(self, **kwargs: Any) -> None:
        self.updates.append(kwargs)


class FakeAgent:
    """Only the surface the TTS/STT option paths reach for."""

    def __init__(self, config: KwamiConfig | None = None, tts: Any = None, stt: Any = None):
        self.kwami_config = config or KwamiConfig()
        self.tts = tts
        self.stt = stt
        self._memory = None


def tool_names(agent: Any) -> set[str]:
    """FunctionTool exposes its name through `info`, not an attribute."""
    from livekit.agents.llm.tool_context import get_function_info

    return {get_function_info(tool).name for tool in agent.tools}


@pytest.fixture
def captured() -> dict:
    return {}


@pytest.fixture
def create_agent_fn(captured: dict):
    def _create(config, vad, memory=None, skip_greeting=False):
        captured["config"] = config
        captured["memory"] = memory
        captured["skip_greeting"] = skip_greeting
        return FakeAgent(config)

    return _create


def state_with(agent: Any) -> SessionState:
    state = SessionState()
    state.current_agent = agent
    return state


# =============================================================================
# handle_config_update dispatch
# =============================================================================


async def test_an_update_for_a_foreign_agent_is_ignored(create_agent_fn) -> None:
    """A non-KwamiAgent means the session is mid-swap; applying would write
    config onto an object that is about to be discarded."""
    state = state_with(FakeAgent())

    await handle_config_update(
        FakeSession(),
        state,
        {"updateType": "soul", "config": {"name": "Ada"}},
        vad=None,
        create_agent_fn=create_agent_fn,
    )

    assert state.current_agent.kwami_config.soul.name != "Ada"


async def test_an_unknown_update_type_is_ignored() -> None:
    agent = KwamiAgent()
    state = state_with(agent)

    await handle_config_update(
        FakeSession(),
        state,
        {"updateType": "nonesuch", "config": {}},
        vad=None,
        create_agent_fn=lambda *a, **k: None,
    )

    assert state.current_agent is agent


async def test_a_soul_update_is_dispatched() -> None:
    agent = KwamiAgent()
    state = state_with(agent)

    await handle_config_update(
        FakeSession(),
        state,
        {"updateType": "soul", "config": {"name": "Ada"}},
        vad=None,
        create_agent_fn=lambda *a, **k: None,
    )

    assert agent.kwami_config.soul.name == "Ada"


async def test_the_legacy_persona_update_type_still_works() -> None:
    agent = KwamiAgent()
    state = state_with(agent)

    await handle_config_update(
        FakeSession(),
        state,
        {"updateType": "persona", "config": {"name": "Ada"}},
        vad=None,
        create_agent_fn=lambda *a, **k: None,
    )

    assert agent.kwami_config.soul.name == "Ada"


async def test_a_memory_update_is_dispatched() -> None:
    agent = KwamiAgent()
    state = state_with(agent)

    await handle_config_update(
        FakeSession(),
        state,
        {"updateType": "memory", "config": {"includeFacts": False}},
        vad=None,
        create_agent_fn=lambda *a, **k: None,
    )

    assert agent.kwami_config.memory.include_facts is False


async def test_a_failing_update_is_logged_not_raised(caplog) -> None:
    """A raise here would propagate into the data-channel handler."""
    agent = KwamiAgent()
    state = state_with(agent)

    with caplog.at_level(logging.ERROR):
        await handle_config_update(
            FakeSession(),
            state,
            {"updateType": "soul", "config": None},
            vad=None,
            create_agent_fn=lambda *a, **k: None,
        )

    assert "Error updating soul" in caplog.text


async def test_a_pipeline_update_with_no_type_is_a_no_op(caplog) -> None:
    agent = KwamiAgent()
    state = state_with(agent)

    with caplog.at_level(logging.WARNING):
        await handle_config_update(
            FakeSession(),
            state,
            {"updateType": "pipeline", "config": {}},
            vad=None,
            create_agent_fn=lambda *a, **k: None,
        )

    assert "no usable pipeline type" in caplog.text


# =============================================================================
# update_soul
# =============================================================================


@pytest.mark.parametrize(
    ("key", "value", "attr"),
    [
        ("name", "Ada", "name"),
        ("personality", "dry", "personality"),
        ("systemPrompt", "be brief", "system_prompt"),
        ("system_prompt", "be brief", "system_prompt"),
        ("traits", ["warm"], "traits"),
        ("conversationStyle", "casual", "conversation_style"),
        ("conversation_style", "casual", "conversation_style"),
        ("responseLength", "short", "response_length"),
        ("response_length", "short", "response_length"),
        ("emotionalTone", "upbeat", "emotional_tone"),
        ("emotional_tone", "upbeat", "emotional_tone"),
        # `language` decides what the model writes. It was parsed into the soul
        # config and then read by nothing at all, so a soul set to Spanish was
        # heard and spoken in Spanish and answered in English.
        ("language", "es", "language"),
        ("lang", "es", "language"),
    ],
)
async def test_every_soul_field_updates_under_both_spellings(
    key: str, value: Any, attr: str
) -> None:
    agent = KwamiAgent()

    await update_soul(FakeSession(), agent, {key: value})

    assert getattr(agent.kwami_config.soul, attr) == value


async def test_emotional_traits_must_be_a_mapping() -> None:
    agent = KwamiAgent()
    original = agent.kwami_config.soul.emotional_traits

    await update_soul(FakeSession(), agent, {"emotionalTraits": ["not", "a", "dict"]})

    assert agent.kwami_config.soul.emotional_traits == original


async def test_emotional_traits_are_applied_when_a_mapping() -> None:
    agent = KwamiAgent()

    await update_soul(FakeSession(), agent, {"emotionalTraits": {"warmth": 0.8}})

    assert agent.kwami_config.soul.emotional_traits == {"warmth": 0.8}


async def test_a_soul_update_rewrites_the_instructions() -> None:
    agent = KwamiAgent()

    await update_soul(FakeSession(), agent, {"name": "Ada", "personality": "dry and precise"})

    assert "Ada" in agent.instructions
    assert "dry and precise" in agent.instructions


async def test_an_empty_soul_update_changes_nothing() -> None:
    agent = KwamiAgent()
    before = agent.instructions

    await update_soul(FakeSession(), agent, {})

    assert agent.instructions == before


async def test_memory_context_survives_a_soul_update() -> None:
    """A live persona change must not silently drop what the agent remembers."""
    agent = KwamiAgent()
    agent._last_memory_context = MemoryContext(facts=["the user likes tea"])

    await update_soul(FakeSession(), agent, {"name": "Ada"})

    assert "the user likes tea" in agent.instructions


async def test_an_unreadable_memory_context_does_not_block_the_soul_update() -> None:
    class Unrenderable:
        def to_system_prompt_addition(self) -> str:
            raise RuntimeError("cannot render")

    agent = KwamiAgent()
    agent._last_memory_context = Unrenderable()

    await update_soul(FakeSession(), agent, {"name": "Ada"})

    assert "Ada" in agent.instructions


# =============================================================================
# update_tools
# =============================================================================


@pytest.mark.parametrize(
    "payload",
    [pytest.param([], id="empty"), pytest.param(None, id="null"), pytest.param({}, id="dict")],
)
async def test_an_unusable_tools_payload_is_skipped(payload: Any, caplog) -> None:
    agent = KwamiAgent()
    before = len(agent.tools)

    with caplog.at_level(logging.WARNING):
        await update_tools(agent, payload)

    assert len(agent.tools) == before
    assert "empty or non-list" in caplog.text


async def test_client_tools_are_registered_alongside_the_builtins(all_tools_available) -> None:
    """The defect this guards: assigning client tools straight onto the agent
    deleted every built-in for the rest of the session."""
    agent = KwamiAgent()
    builtin_count = len(agent.tools)

    await update_tools(
        agent, [{"name": "set_theme", "description": "change theme", "parameters": {}}]
    )

    names = tool_names(agent)
    assert "set_theme" in names
    assert "web_search" in names
    assert len(agent.tools) == builtin_count + 1


async def test_re_registering_replaces_the_previous_client_tools() -> None:
    agent = KwamiAgent()

    await update_tools(agent, [{"name": "first", "description": "d", "parameters": {}}])
    await update_tools(agent, [{"name": "second", "description": "d", "parameters": {}}])

    names = tool_names(agent)
    assert "second" in names
    assert "first" not in names


async def test_a_tools_failure_is_logged_not_raised(caplog) -> None:
    agent = KwamiAgent()

    with caplog.at_level(logging.ERROR):
        await update_tools(agent, [{"not": "a tool definition"}])

    assert agent.tools


# =============================================================================
# update_memory
# =============================================================================


async def test_memory_retrieval_settings_are_applied() -> None:
    agent = KwamiAgent()

    await update_memory(
        agent, {"maxContextMessages": 20, "includeFacts": False, "minFactRelevance": 0.8}
    )

    cfg = agent.kwami_config.memory
    assert cfg.max_context_messages == 20
    assert cfg.include_facts is False
    assert cfg.min_fact_relevance == 0.8


@pytest.mark.parametrize(
    ("sent", "expected"),
    [(0, 1), (-5, 1), (999, 50), (25, 25)],
)
async def test_the_context_message_count_is_clamped(sent: int, expected: int) -> None:
    """A 999-message context is a bill, not a feature."""
    agent = KwamiAgent()

    await update_memory(agent, {"maxContextMessages": sent})

    assert agent.kwami_config.memory.max_context_messages == expected


@pytest.mark.parametrize(
    ("sent", "expected"),
    [(-1.0, 0.0), (5.0, 1.0), (0.3, 0.3)],
)
async def test_the_relevance_threshold_is_clamped(sent: float, expected: float) -> None:
    agent = KwamiAgent()

    await update_memory(agent, {"minFactRelevance": sent})

    assert agent.kwami_config.memory.min_fact_relevance == expected


async def test_an_unparseable_context_count_is_warned(caplog) -> None:
    agent = KwamiAgent()
    before = agent.kwami_config.memory.max_context_messages

    with caplog.at_level(logging.WARNING):
        await update_memory(agent, {"maxContextMessages": "lots"})

    assert agent.kwami_config.memory.max_context_messages == before
    assert "Invalid maxContextMessages" in caplog.text


async def test_an_unparseable_relevance_is_warned(caplog) -> None:
    agent = KwamiAgent()

    with caplog.at_level(logging.WARNING):
        await update_memory(agent, {"minFactRelevance": "high"})

    assert "Invalid minFactRelevance" in caplog.text


async def test_an_empty_memory_update_changes_nothing() -> None:
    agent = KwamiAgent()
    before = agent.kwami_config.memory.max_context_messages

    await update_memory(agent, {})

    assert agent.kwami_config.memory.max_context_messages == before


async def test_the_live_memory_instance_sees_the_new_settings() -> None:
    """Otherwise the change applies only to the next agent, not this session."""

    class Mem:
        config = None

    agent = KwamiAgent()
    agent._memory = Mem()

    await update_memory(agent, {"includeFacts": False})

    assert agent._memory.config is agent.kwami_config.memory


async def test_a_real_memory_change_reaches_the_prompt_of_this_call() -> None:
    class Mem:
        config = None
        reads = 0

        async def get_context(self) -> MemoryContext:
            self.reads += 1
            return MemoryContext(context_block=f"block {self.reads}")

    agent = KwamiAgent()
    agent._memory = Mem()

    await update_memory(agent, {"maxContextMessages": 16})
    assert "block 1" in agent.instructions

    # What the app restates on connect is not a change, and a read is billed.
    await update_memory(agent, {"maxContextMessages": 16, "includeFacts": True})
    assert agent._memory.reads == 1


# =============================================================================
# _update_tts_options
# =============================================================================


async def test_no_tts_means_no_option_update() -> None:
    await _update_tts_options(FakeAgent(tts=None), {"tts_voice": "nova"}, "nova", False)


async def test_a_voice_update_reaches_the_plugin() -> None:
    tts = RecordingTTS()
    agent = FakeAgent(tts=tts)

    await _update_tts_options(agent, {}, "some-voice", False)

    assert tts.updates == [{"voice": "some-voice"}]
    assert agent.kwami_config.voice.tts_voice == "some-voice"


async def test_the_direct_elevenlabs_plugin_uses_voice_id() -> None:
    """inference.TTS always takes `voice`; only the direct plugin takes
    `voice_id`, and sending the wrong one is a TypeError mid-session."""
    tts = RecordingTTS(provider="elevenlabs")
    agent = FakeAgent(tts=tts)

    await _update_tts_options(agent, {}, "21m00Tcm4TlvDq8ikWAM", True)

    assert tts.updates == [{"voice_id": "21m00Tcm4TlvDq8ikWAM"}]


class OpenAITTS(RecordingTTS):
    """Its module decides the provider, exactly as the real plugin's does."""


OpenAITTS.__module__ = "livekit.plugins.openai.tts"


async def test_an_invalid_voice_for_openai_is_skipped(caplog) -> None:
    """A Rime voice left over from a provider fallback must not be sent to
    OpenAI, where it is rejected on every turn."""
    tts = OpenAITTS()
    agent = FakeAgent(tts=tts)

    with caplog.at_level(logging.WARNING):
        await _update_tts_options(agent, {}, "orion", False)

    assert tts.updates == []
    assert "not valid for current OpenAI TTS" in caplog.text


async def test_a_speed_update_reaches_the_plugin() -> None:
    tts = RecordingTTS()
    agent = FakeAgent(tts=tts)

    await _update_tts_options(agent, {"tts_speed": 1.25}, None, False)

    assert tts.updates == [{"speed": 1.25}]
    assert agent.kwami_config.voice.tts_speed == 1.25


async def test_a_speed_the_engine_refuses_is_brought_into_its_range() -> None:
    tts = RecordingTTS()
    agent = FakeAgent(tts=tts)

    await _update_tts_options(agent, {"tts_speed": 9}, None, False)

    assert tts.updates == [{"speed": 4.0}]


async def test_the_same_speed_again_is_not_sent() -> None:
    """The app restates voice and speed on every connect; for ElevenLabs the rate
    travels with settings that would replace the voice's own."""
    tts = RecordingTTS()
    agent = FakeAgent(tts=tts)

    await _update_tts_options(agent, {"tts_speed": 1.0}, None, False)

    assert tts.updates == []


async def test_nothing_to_update_touches_the_plugin() -> None:
    tts = RecordingTTS()

    await _update_tts_options(FakeAgent(tts=tts), {}, None, False)

    assert tts.updates == []


async def test_a_plugin_that_refuses_the_update_is_warned(caplog) -> None:
    tts = RecordingTTS()
    tts.fail = True
    agent = FakeAgent(tts=tts)

    with caplog.at_level(logging.WARNING):
        await _update_tts_options(agent, {}, "some-voice", False)

    assert "Failed to update TTS options" in caplog.text


async def test_a_plugin_without_update_options_is_left_alone() -> None:
    class Static:
        provider = ""

    await _update_tts_options(FakeAgent(tts=Static()), {}, "some-voice", False)


# =============================================================================
# _update_stt_if_needed
# =============================================================================


async def test_an_stt_provider_change_recreates_the_agent(captured, create_agent_fn) -> None:
    agent = FakeAgent()
    state = state_with(agent)

    await _update_stt_if_needed(
        FakeSession(), state, agent, {"stt_provider": "openai"}, None, create_agent_fn
    )

    assert captured["config"].voice.stt_provider == "openai"
    assert captured["skip_greeting"] is True


async def test_an_stt_model_change_recreates_the_agent(captured, create_agent_fn) -> None:
    agent = FakeAgent()
    state = state_with(agent)

    await _update_stt_if_needed(
        FakeSession(), state, agent, {"stt_model": "deepgram/nova-3"}, None, create_agent_fn
    )

    assert captured["config"].voice.stt_model == "nova-3"


async def test_the_language_travels_with_an_stt_recreation(captured, create_agent_fn) -> None:
    agent = FakeAgent()
    state = state_with(agent)

    await _update_stt_if_needed(
        FakeSession(),
        state,
        agent,
        {"stt_provider": "openai", "stt_language": "fr"},
        None,
        create_agent_fn,
    )

    assert captured["config"].voice.stt_language == "fr"


async def test_a_new_language_rebuilds_the_ear_and_the_voice(captured, create_agent_fn) -> None:
    """Pushed onto the live STT alone, the voice went on speaking the old language,
    and engines whose `update_options` takes none (AssemblyAI, ElevenLabs) raised."""
    agent = FakeAgent(stt=RecordingSTT())
    state = state_with(agent)

    await _update_stt_if_needed(
        FakeSession(), state, agent, {"stt_language": "fr"}, None, create_agent_fn
    )

    assert captured["config"].voice.stt_language == "fr"
    assert captured["skip_greeting"] is True


async def test_the_language_it_already_has_is_not_a_rebuild(captured, create_agent_fn) -> None:
    agent = FakeAgent(stt=RecordingSTT())
    same = agent.kwami_config.voice.stt_language

    await _update_stt_if_needed(
        FakeSession(), state_with(agent), agent, {"stt_language": same}, None, create_agent_fn
    )

    assert "config" not in captured


async def test_changing_who_thinks_reaches_the_running_call(captured, create_agent_fn) -> None:
    """The Voice panel sends every engine field with the pipeline it is already on.
    Only TTS and STT were read, so the old LLM went on answering."""
    agent = KwamiAgent()
    voice = agent.kwami_config.voice
    unchanged = {
        "pipelineType": "stt-llm-tts",
        "stt_provider": voice.stt_provider,
        "tts_provider": voice.tts_provider,
        "tts_voice": voice.tts_voice,
    }

    for llm in (
        {"llm_provider": voice.llm_provider, "llm_model": voice.llm_model},
        {"llm_provider": "anthropic", "llm_model": "anthropic/claude-haiku-5-5"},
    ):
        captured.clear()
        await handle_config_update(
            FakeSession(),
            state_with(agent),
            {"updateType": "pipeline", "config": {**unchanged, **llm}},
            None,
            create_agent_fn,
        )
        if llm["llm_provider"] != "anthropic":
            assert "config" not in captured, "nothing changed, nothing to rebuild"

    new = captured["config"].voice
    assert (new.llm_provider, new.llm_model) == ("anthropic", "claude-haiku-5-5")
    assert new.tts_provider == voice.tts_provider


async def test_an_unchanged_stt_does_nothing(create_agent_fn) -> None:
    stt = RecordingSTT()
    agent = FakeAgent(stt=stt)
    state = state_with(agent)

    await _update_stt_if_needed(
        FakeSession(),
        state,
        agent,
        {"stt_provider": agent.kwami_config.voice.stt_provider},
        None,
        create_agent_fn,
    )

    assert stt.updates == []


async def test_an_stt_without_update_options_is_left_alone(create_agent_fn) -> None:
    class Static:
        pass

    agent = FakeAgent(stt=Static())
    state = state_with(agent)

    await _update_stt_if_needed(
        FakeSession(), state, agent, {"stt_language": "fr"}, None, create_agent_fn
    )


async def test_no_stt_at_all_is_tolerated(create_agent_fn) -> None:
    agent = FakeAgent(stt=None)
    state = state_with(agent)

    await _update_stt_if_needed(
        FakeSession(), state, agent, {"stt_language": "fr"}, None, create_agent_fn
    )


async def test_a_charter_update_turns_friday_on() -> None:
    agent = KwamiAgent()

    await update_soul(
        FakeSession(),
        agent,
        {"charter": {"enabled": True, "addressAs": "señor", "formal": True}},
    )

    assert agent.kwami_config.soul.charter.enabled is True
    assert "## Your charter" in agent.instructions
    assert "'señor'" in agent.instructions


async def test_a_profile_only_charter_update_keeps_the_rest() -> None:
    """What the app sends after `remember_about_user` writes to the profile."""
    agent = KwamiAgent()
    await update_soul(FakeSession(), agent, {"charter": {"enabled": True, "addressAs": "señor"}})

    await update_soul(FakeSession(), agent, {"charter": {"userProfile": "Le gusta el té."}})

    charter = agent.kwami_config.soul.charter
    assert charter.address_as == "señor"
    assert charter.user_profile == "Le gusta el té."
    assert "Le gusta el té." in agent.instructions


async def test_a_malformed_charter_is_ignored() -> None:
    agent = KwamiAgent()
    before = agent.instructions

    await update_soul(FakeSession(), agent, {"charter": "on"})

    assert agent.instructions == before


class GeminiTTS(RecordingTTS):
    """Module named as the real plugin's: Gemini calls its voice `voice_name`."""


GeminiTTS.__module__ = "livekit.plugins.google.beta.gemini_tts"


async def test_a_gemini_voice_update_uses_voice_name() -> None:
    tts = GeminiTTS()
    await _update_tts_options(FakeAgent(tts=tts), {}, "Charon", False)
    assert tts.updates == [{"voice_name": "Charon"}]


class ElevenLabsLikeTTS:
    """The direct ElevenLabs plugin: `voice_id`, and no `speed` at all."""

    provider = "elevenlabs"

    def __init__(self) -> None:
        self.updates: list[dict] = []

    def update_options(self, *, voice_id=None, model=None, language=None) -> None:
        self.updates.append({"voice_id": voice_id})


async def test_a_new_elevenlabs_voice_survives_a_speed_it_cannot_take() -> None:
    """The app sends voice and speed together; the speed used to fail the call
    with a TypeError, and the new voice never reached ElevenLabs (seen on
    LiveKit Cloud, 2026-10-22)."""
    tts = ElevenLabsLikeTTS()
    agent = FakeAgent(tts=tts)
    agent.kwami_config.voice.tts_speed = 1.2

    await _update_tts_options(agent, {"tts_speed": 0.9}, "cgSgspJ2msm6clMCkdW9", True)

    assert tts.updates == [{"voice_id": "cgSgspJ2msm6clMCkdW9"}]
    assert agent.kwami_config.voice.tts_voice == "cgSgspJ2msm6clMCkdW9"
    # The plugin never took the speed, so it is not recorded as applied.
    assert agent.kwami_config.voice.tts_speed == 1.2


async def test_options_a_plugin_does_not_take_are_dropped() -> None:
    from src.handlers.config_handler import _supported_options

    def update_options(*, voice=None) -> None: ...

    def anything(**kwargs) -> None: ...

    assert _supported_options(update_options, {"voice": "a", "speed": 1}) == (
        {"voice": "a"},
        {"speed"},
    )
    assert _supported_options(anything, {"speed": 1}) == ({"speed": 1}, set())


def test_an_option_method_without_a_readable_signature_gets_everything() -> None:
    from src.handlers.config_handler import _supported_options

    class Opaque:
        __signature__ = "not a signature"

        def __call__(self, **kwargs: Any) -> None: ...

    assert _supported_options(Opaque(), {"speed": 1}) == ({"speed": 1}, set())


async def test_a_key_changed_in_the_app_is_read_again(monkeypatch) -> None:
    bridge = SimpleNamespace(refresh_user_keys=AsyncMock())
    agent = KwamiAgent()
    monkeypatch.setattr(agent, "_bridge", lambda: bridge)
    message = {"type": "config_update", "updateType": "provider_keys", "config": {}}
    await handle_config_update(FakeSession(), state_with(agent), message, None, None)  # type: ignore[arg-type]
    bridge.refresh_user_keys.assert_awaited_once()


async def test_fine_settings_reach_the_running_voice() -> None:
    tts = RecordingTTS()
    agent = FakeAgent(tts=tts)
    agent.kwami_config.voice.tts_provider = "cartesia"
    agent.kwami_config.voice.tts_voice = "v_ZMPWZvfoRpsC"
    calm = {"cartesia": {"emotion": "calm"}}

    await _update_tts_options(agent, {"tts_tuning": calm}, None, False)
    await _update_tts_options(agent, {"tts_tuning": calm}, None, False)

    assert tts.updates == [{"extra_kwargs": {"speed": 1.0, "emotion": "calm"}}], "once"
    assert agent.kwami_config.voice.tts_tuning == calm


async def test_a_key_changed_with_no_brain_is_nothing_to_do(monkeypatch, caplog) -> None:
    agent = KwamiAgent()
    monkeypatch.setattr(agent, "_bridge", lambda: None)
    message = {"type": "config_update", "updateType": "provider_keys", "config": {}}
    await handle_config_update(FakeSession(), state_with(agent), message, None, None)  # type: ignore[arg-type]
    assert "Error updating" not in caplog.text


async def test_a_new_engine_is_built_at_the_speed_sent_with_it(captured, create_agent_fn) -> None:
    message = {
        "type": "config_update",
        "updateType": "voice",
        "config": {"tts_provider": "deepgram", "tts_speed": 1.3},
    }
    await handle_config_update(
        FakeSession(), state_with(KwamiAgent()), message, None, create_agent_fn
    )
    voice = captured["config"].voice
    assert (voice.tts_provider, voice.tts_speed) == ("deepgram", 1.3)


async def test_a_new_deepgram_voice_is_sent_as_its_model() -> None:
    tts = deepgram.TTS(api_key="test", model="aura-2-thalia-en")
    agent = FakeAgent(tts=tts)
    agent.kwami_config.voice.tts_provider = "deepgram"
    await _update_tts_options(agent, {"tts_voice": "aura-2-celeste-es"}, "aura-2-celeste-es", False)
    assert tts._opts.model == "aura-2-celeste-es"
    assert agent.kwami_config.voice.tts_voice == "aura-2-celeste-es"
