"""What runtime/voice_command.py relies on in the installed livekit-agents.

"Answers on screen only" works because a disabled audio output makes the
session skip TTS inference; push-to-talk because the input can be detached and
the turn committed by hand. If a release renames any of these, the app's
switches would silently do nothing: fail here instead.
"""

from __future__ import annotations

import inspect

from livekit.agents.voice import AgentSession, agent_activity
from livekit.agents.voice.io import AgentInput, AgentOutput


def test_output_and_input_can_be_switched_off() -> None:
    for io in (AgentOutput, AgentInput):
        assert callable(getattr(io, "set_audio_enabled", None))
        assert isinstance(inspect.getattr_static(io, "audio_enabled"), property)


def test_the_session_can_commit_and_clear_a_turn() -> None:
    assert callable(AgentSession.commit_user_turn)
    assert callable(AgentSession.clear_user_turn)


def test_tts_is_only_run_when_the_audio_output_is_enabled() -> None:
    source = inspect.getsource(agent_activity)
    assert "self._session.output.audio if self._session.output.audio_enabled else None" in source
