"""The app's voice command mode: spoken answers on/off and push-to-talk.

The point of "answers on screen only" is that no speech is synthesised at all,
so these check the session's audio output is really disabled (livekit-agents
then skips TTS inference), not just that a message was received.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from src.runtime.dispatch import DataMessageRouter
from src.runtime.voice_command import (
    apply_mic,
    apply_push_to_talk,
    apply_speech_output,
    apply_voice_command,
)


class FakeIO:
    def __init__(self) -> None:
        self.audio_enabled = True
        self.calls: list[bool] = []

    def set_audio_enabled(self, enabled: bool) -> None:
        self.audio_enabled = enabled
        self.calls.append(enabled)


class FakeSession:
    def __init__(self) -> None:
        self.output = FakeIO()
        self.input = FakeIO()
        self.calls: list[str] = []
        self.commit_future: asyncio.Future[str] | None = None

    def interrupt(self) -> None:
        self.calls.append("interrupt")

    def clear_user_turn(self) -> None:
        self.calls.append("clear_user_turn")

    def commit_user_turn(self) -> Any:
        self.calls.append("commit_user_turn")
        return self.commit_future


class FakeState:
    def __init__(self) -> None:
        self.spawned: list[str] = []

    def spawn(self, coro: Any, name: str = "") -> None:
        coro.close()
        self.spawned.append(name)

    def run_serialized(self, coro: Any, **_: Any) -> Any:
        return coro


# -- spoken answers -----------------------------------------------------------


def test_speech_off_disables_the_audio_output_so_no_tts_runs() -> None:
    session = FakeSession()
    assert apply_speech_output(session, {"enabled": False}) is False
    assert session.output.audio_enabled is False
    # Whatever was being said stops too.
    assert session.calls == ["interrupt"]


def test_speech_on_enables_it_again_without_interrupting() -> None:
    session = FakeSession()
    session.output.audio_enabled = False
    assert apply_speech_output(session, {"enabled": True}) is True
    assert session.output.audio_enabled is True
    assert session.calls == []


@pytest.mark.parametrize("config", [None, {}, {"enabled": "no"}, {"enabled": 0}, "off"])
def test_a_malformed_speech_update_changes_nothing(config: Any) -> None:
    session = FakeSession()
    assert apply_speech_output(session, config) is None
    assert session.output.calls == []


def test_a_session_without_an_output_is_left_alone() -> None:
    assert apply_speech_output(object(), {"enabled": False}) is None


# -- push-to-talk -------------------------------------------------------------


def test_hold_cuts_jarvis_off_and_opens_the_microphone() -> None:
    session = FakeSession()
    session.input.audio_enabled = False
    assert apply_push_to_talk(session, {"state": "hold"}) == "hold"
    assert session.calls == ["interrupt", "clear_user_turn"]
    assert session.input.audio_enabled is True


def test_release_closes_the_microphone_and_answers_at_once() -> None:
    session = FakeSession()
    assert apply_push_to_talk(session, {"state": "release"}) == "release"
    assert session.input.audio_enabled is False
    assert session.calls == ["commit_user_turn"]


def test_off_opens_the_microphone_for_a_normal_conversation() -> None:
    session = FakeSession()
    session.input.audio_enabled = False
    assert apply_push_to_talk(session, {"state": "off"}) == "off"
    assert session.input.audio_enabled is True


def test_a_failed_commit_is_consumed_not_reported() -> None:
    loop = asyncio.new_event_loop()
    try:
        session = FakeSession()
        session.commit_future = loop.create_future()
        apply_push_to_talk(session, {"state": "release"})
        session.commit_future.set_exception(RuntimeError("empty turn"))
        loop.run_until_complete(asyncio.sleep(0))
        # Retrieved by the done-callback: no "exception was never retrieved".
        assert session.commit_future._log_traceback is False  # type: ignore[attr-defined]
    finally:
        loop.close()


def test_a_commit_that_raises_does_not_escape() -> None:
    session = FakeSession()

    def boom() -> None:
        raise RuntimeError("AgentSession isn't running")

    session.commit_user_turn = boom  # type: ignore[method-assign]
    assert apply_push_to_talk(session, {"state": "release"}) == "release"


def test_a_session_without_an_input_is_left_alone() -> None:
    assert apply_push_to_talk(object(), {"state": "hold"}) is None


def test_a_session_missing_a_turn_method_still_opens_the_microphone() -> None:
    class OlderSession:
        def __init__(self) -> None:
            self.input = FakeIO()

    session = OlderSession()
    session.input.audio_enabled = False
    assert apply_push_to_talk(session, {"state": "hold"}) == "hold"
    assert session.input.audio_enabled is True


@pytest.mark.parametrize("config", [None, {}, {"state": "press"}, ["hold"]])
def test_a_malformed_push_to_talk_update_changes_nothing(config: Any) -> None:
    session = FakeSession()
    assert apply_push_to_talk(session, config) is None
    assert session.input.calls == []


def test_unknown_update_types_are_not_voice_commands() -> None:
    assert apply_voice_command(FakeSession(), "voice", {"enabled": False}) is None


# -- routing ------------------------------------------------------------------


def test_the_router_applies_speech_on_the_session_without_a_rebuild() -> None:
    session, state = FakeSession(), FakeState()
    router = DataMessageRouter(session=session, state=state)
    handled = router.handle(
        {"type": "config_update", "updateType": "speech", "config": {"enabled": False}}
    )
    assert handled == "config_update"
    assert session.output.audio_enabled is False
    assert state.spawned == []


def test_the_router_applies_push_to_talk() -> None:
    session, state = FakeSession(), FakeState()
    router = DataMessageRouter(session=session, state=state)
    router.handle(
        {"type": "config_update", "updateType": "push_to_talk", "config": {"state": "release"}}
    )
    assert session.input.audio_enabled is False
    assert state.spawned == []


def test_other_config_updates_still_go_to_the_config_handler() -> None:
    session, state = FakeSession(), FakeState()
    router = DataMessageRouter(session=session, state=state)
    router.handle({"type": "config_update", "updateType": "voice", "config": {}})
    assert state.spawned == ["handle_config_update"]


# -- the mute button ----------------------------------------------------------


def test_muting_stops_listening_without_cutting_jarvis_off() -> None:
    session = FakeSession()
    assert apply_mic(session, {"muted": True}) is True
    assert session.input.audio_enabled is False
    assert session.calls == ["clear_user_turn"]


def test_unmuting_listens_again() -> None:
    session = FakeSession()
    apply_mic(session, {"muted": True})
    assert apply_mic(session, {"muted": False}) is False
    assert session.input.audio_enabled is True
    assert session.calls == ["clear_user_turn"]


@pytest.mark.parametrize("config", [None, "yes", {}, {"muted": "true"}])
def test_a_malformed_mic_update_changes_nothing(config: Any) -> None:
    session = FakeSession()
    assert apply_mic(session, config) is None
    assert session.input.calls == []


def test_a_session_without_an_input_is_not_muted() -> None:
    assert apply_mic(object(), {"muted": True}) is None


def test_the_router_mutes_and_opens_the_microphone() -> None:
    session, state = FakeSession(), FakeState()
    router = DataMessageRouter(session=session, state=state)
    router.handle({"type": "config_update", "updateType": "mic", "config": {"muted": True}})
    assert session.input.audio_enabled is False
    router.handle({"type": "config_update", "updateType": "mic", "config": {}})
    assert session.input.audio_enabled is False
    router.handle({"type": "config_update", "updateType": "mic", "config": {"muted": False}})
    assert session.input.audio_enabled is True
    assert state.spawned == []
