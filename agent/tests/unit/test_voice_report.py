"""What the call really runs on, as the tools and the panel read it.

Asked which models it used, the voice answered from the brain's status, which
names no ear and no voice. These pin the report that replaced that guess.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.agent import KwamiAgent
from src.domain import KwamiConfig, KwamiVoiceConfig
from src.runtime import voice_report as report_module
from src.runtime.voice_report import active_member, describe, voice_report


def _engine(module: str, model: Any = "", **attrs: Any) -> Any:
    """A built engine as the report sees one: its module, model and options."""
    cls = type("Engine", (), {"__module__": module})
    engine = cls()
    if model is not None:
        engine.model = model
    for name, value in attrs.items():
        setattr(engine, name, value)
    return engine


def _chain(attr: str, *members: Any, available: list[bool] | None = None) -> Any:
    flags = available if available is not None else [True] * len(members)
    adapter = SimpleNamespace(**{attr: list(members)})
    adapter._status = [SimpleNamespace(available=flag) for flag in flags]
    return adapter


def _agent(voice: KwamiVoiceConfig, **parts: Any) -> Any:
    return SimpleNamespace(kwami_config=KwamiConfig(voice=voice), **parts)


LIVEKIT_VOICE = _engine(
    "livekit.agents.inference.tts",
    "cartesia/sonic-3.5",
    _opts=SimpleNamespace(voice="v_ZMPWZvfoRpsC"),
)
ELEVENLABS = _engine(
    "livekit.plugins.elevenlabs.tts",
    "eleven_flash_v2_5",
    _opts=SimpleNamespace(voice_id="JBFqnCBsd6RMkjVDRZzb"),
)


def test_the_standard_call_reports_its_ear_brain_and_voice() -> None:
    voice = KwamiVoiceConfig(
        stt_provider="livekit",
        stt_model="meta/muse-voice-transcribe-1.0",
        llm_provider="anthropic",
        llm_model="claude-haiku-5-5",
        tts_provider="cartesia",
        tts_model="sonic-3.5",
        tts_voice="v_ZMPWZvfoRpsC",
    )
    agent = _agent(
        voice,
        stt=_chain(
            "_stt_instances", _engine("livekit.agents.inference.stt", "meta/muse-voice-1.0")
        ),
        llm=_chain(
            "_llm_instances",
            _engine("livekit.plugins.anthropic.llm", "claude-haiku-5-5", provider="x"),
        ),
        tts=_chain("_tts_instances", LIVEKIT_VOICE, ELEVENLABS),
    )

    report = voice_report(agent)

    assert report["type"] == "voice_status"
    assert report["pipeline"] == "standard"
    assert report["hear"] == {
        "provider": "livekit",
        "model": "meta/muse-voice-1.0",
        "backup": False,
        "backups": 0,
    }
    assert report["think"]["provider"] == "anthropic"
    assert report["speak"] == {
        "provider": "livekit",
        "model": "cartesia/sonic-3.5",
        "voice": "v_ZMPWZvfoRpsC",
        "backup": False,
        "backups": 1,
    }
    assert report["chosen"]["speak"] == {
        "provider": "cartesia",
        "model": "sonic-3.5",
        "voice": "v_ZMPWZvfoRpsC",
    }
    assert report["chosen"]["hear"]["provider"] == "livekit"


def test_a_backup_standing_in_is_reported_as_one() -> None:
    tts = _chain("_tts_instances", LIVEKIT_VOICE, ELEVENLABS, available=[False, True])

    speak = describe(tts, "_tts_instances", with_voice=True)

    assert speak["provider"] == "elevenlabs"
    assert speak["voice"] == "JBFqnCBsd6RMkjVDRZzb"
    assert speak["backup"] is True


def test_with_every_member_down_the_first_is_retried() -> None:
    tts = _chain("_tts_instances", LIVEKIT_VOICE, ELEVENLABS, available=[False, False])

    assert active_member(tts, "_tts_instances") == (LIVEKIT_VOICE, 0, 2)


def test_a_chain_without_a_status_per_member_starts_from_the_first() -> None:
    tts = SimpleNamespace(_tts_instances=[LIVEKIT_VOICE, ELEVENLABS], _status=[])

    assert active_member(tts, "_tts_instances") == (LIVEKIT_VOICE, 0, 2)


def test_a_single_engine_is_its_own_chain() -> None:
    assert active_member(ELEVENLABS, "_tts_instances") == (ELEVENLABS, 0, 1)


def test_the_model_comes_from_the_options_when_the_engine_names_none() -> None:
    class Broken:
        __module__ = "src.factories.local_tts"
        provider = "edge"
        _opts = SimpleNamespace(model="edge-neural", voice=SimpleNamespace(id="es-ES-Alvaro"))

        @property
        def model(self) -> str:
            raise RuntimeError("no model")

    stage = describe(Broken(), "_tts_instances", with_voice=True)

    assert stage["provider"] == "edge"
    assert stage["model"] == "edge-neural"
    assert stage["voice"] == "es-ES-Alvaro"


def test_a_voice_with_no_name_and_unknown_hosts_report_plainly() -> None:
    class Odd:
        __module__ = "somewhere"
        provider = "api.groq.com"
        model = None

        @property
        def voice(self) -> str:
            raise RuntimeError("not ready")

    stage = describe(Odd(), "_llm_instances", with_voice=True)

    assert stage == {"provider": "groq", "model": "", "backup": False, "backups": 0, "voice": ""}


def test_the_realtime_call_hears_thinks_and_speaks_on_its_model() -> None:
    voice = KwamiVoiceConfig(
        pipeline_type="realtime",
        realtime_provider="google",
        realtime_model="gemini-3.1-flash-live-preview",
        realtime_voice="Charon",
    )
    report = voice_report(_agent(voice, llm=_engine("livekit.plugins.google", None)))

    assert report["hear"]["model"] == "gemini-3.1-flash-live-preview"
    assert report["speak"]["voice"] == "Charon"
    assert report["chosen"]["think"]["provider"] == "google"


def test_the_hybrid_call_speaks_with_its_voice() -> None:
    voice = KwamiVoiceConfig(
        pipeline_type="hybrid",
        realtime_provider="google",
        realtime_model="gemini-3.1-flash-live-preview",
        tts_provider="cartesia",
        tts_voice="v_ZMPWZvfoRpsC",
    )
    llm = _engine("livekit.plugins.google", "gemini-live")
    with_voice = voice_report(_agent(voice, llm=llm, tts=_chain("_tts_instances", LIVEKIT_VOICE)))
    without = voice_report(_agent(voice, llm=llm, tts=None))

    assert with_voice["think"]["model"] == "gemini-live"
    assert with_voice["speak"]["voice"] == "v_ZMPWZvfoRpsC"
    assert with_voice["chosen"]["speak"]["provider"] == "cartesia"
    assert without["speak"] == {}


def test_a_stage_not_built_is_empty() -> None:
    report = voice_report(_agent(KwamiVoiceConfig(), stt=None, llm=None, tts=None))

    assert report["hear"] == {}
    assert "speak" in report


def test_a_report_never_raises() -> None:
    report = voice_report(SimpleNamespace())

    assert report == {"type": "voice_status"}


# -- the agent tells the app ---------------------------------------------------


def _room() -> MagicMock:
    room = MagicMock()
    room.local_participant.publish_data = AsyncMock()
    return room


@pytest.mark.asyncio
async def test_the_agent_publishes_what_it_runs_on() -> None:
    agent = KwamiAgent(config=KwamiConfig())
    room = _room()
    agent.room = room

    assert await agent.publish_voice_status() is True

    payload = json.loads(room.local_participant.publish_data.call_args.args[0])
    assert payload["type"] == "voice_status"
    assert "chosen" in payload


@pytest.mark.asyncio
async def test_publishing_the_voice_never_raises(monkeypatch) -> None:
    agent = KwamiAgent(config=KwamiConfig())
    agent.room = _room()

    def broken(_agent: Any) -> dict[str, Any]:
        raise RuntimeError("boom")

    monkeypatch.setattr(report_module, "voice_report", broken)

    assert await agent.publish_voice_status() is False


class Chain:
    """A fallback adapter: `on`, its members and whether each is available."""

    def __init__(self, *members: Any, available: list[bool]) -> None:
        self._tts_instances = list(members)
        self._status = [SimpleNamespace(available=flag) for flag in available]
        self.listeners: dict[str, Any] = {}

    def on(self, event: str, callback: Any) -> None:
        self.listeners[event] = callback


async def test_a_backup_switching_in_is_published_and_says_the_account_is_spent(
    monkeypatch,
) -> None:
    agent = KwamiAgent(config=KwamiConfig())
    room = _room()
    agent.room = room
    chosen, backup = Chain(available=[]), ELEVENLABS
    chain = Chain(chosen, backup, available=[True, True])
    monkeypatch.setattr(KwamiAgent, "tts", property(lambda self: chain))
    monkeypatch.setattr(agent, "_superseded", lambda: False)

    agent._watch_backups()
    chosen.listeners["error"](SimpleNamespace(error=RuntimeError("insufficient_quota")))
    chain._status[0].available = False
    chain.listeners["tts_availability_changed"](object())
    await asyncio.gather(*agent._background_tasks)

    payload = json.loads(room.local_participant.publish_data.call_args.args[0])
    assert payload["speak"]["provider"] == "elevenlabs"
    assert payload["speak"]["backup"] is True
    assert payload["speak"]["outOfCredit"] is True

    room.local_participant.publish_data.reset_mock()
    monkeypatch.setattr(agent, "_superseded", lambda: True)
    chain.listeners["tts_availability_changed"](object())
    assert not agent._background_tasks
    room.local_participant.publish_data.assert_not_called()


async def test_reports_are_sent_again_until_the_room_is_up(monkeypatch) -> None:
    agent = KwamiAgent(config=KwamiConfig())
    monkeypatch.setattr(agent, "_superseded", lambda: False)

    assert await agent._publish_reports(attempts=2, delay=0) is False

    room = _room()
    sleeps: list[float] = []

    async def room_connects(seconds: float) -> None:
        sleeps.append(seconds)
        agent.room = room

    monkeypatch.setattr("src.agent.asyncio.sleep", room_connects)
    assert await agent._publish_reports(attempts=3, delay=0.5) is True

    sent = [
        json.loads(c.args[0])["type"] for c in room.local_participant.publish_data.call_args_list
    ]
    assert sleeps == [0.5]
    assert sent == ["tool_inventory", "voice_status"]
