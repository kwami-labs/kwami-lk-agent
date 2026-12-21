"""The app's voice controls: spoken answers, push-to-talk and the mute button.

Three `config_update` messages the app sends on the data channel, all applied
to the session itself (not to an agent), so they need no rebuild and survive
agent swaps and pipeline switches:

* ``updateType: "speech"`` -- ``{"enabled": bool}``. Off means answers are only
  shown on screen: the session's audio output is disabled, and livekit-agents
  then skips TTS inference altogether (it streams the text to the transcription
  output only). A realtime model's audio is dropped the same way. Muting the
  audio element in the app alone still paid for and waited on the TTS.
* ``updateType: "push_to_talk"`` -- ``{"state": "hold" | "release" | "off"}``.
  The app's global push-to-talk shortcut: while it is held the microphone is
  heard and whatever Kwami was saying is cut off; on release the microphone is
  closed and the turn is committed, so the answer starts at once instead of
  after the end-of-turn wait. ``"off"`` opens the microphone again for a normal,
  hands-free conversation.
* ``updateType: "mic"`` -- ``{"muted": bool}``. The app's mute button: the user
  talks to someone else in the room while Kwami keeps working. The app stops
  sending the microphone; here the session stops listening too (a half-heard
  turn is dropped), but what Kwami is saying is not cut off and its tasks go
  on: results are still spoken.

All read nothing but the payload: a malformed one is ignored, never raised.
"""

from __future__ import annotations

import contextlib
from typing import Any

from ..utils.logging import get_logger

logger = get_logger("voice_command")

SPEECH_UPDATE = "speech"
PUSH_TO_TALK_UPDATE = "push_to_talk"
MIC_UPDATE = "mic"
VOICE_COMMAND_UPDATES = frozenset({MIC_UPDATE, PUSH_TO_TALK_UPDATE, SPEECH_UPDATE})

PTT_HOLD = "hold"
PTT_RELEASE = "release"
PTT_OFF = "off"
PTT_STATES = frozenset({PTT_HOLD, PTT_RELEASE, PTT_OFF})


def speech_enabled(config: Any) -> bool | None:
    """The `enabled` flag of a speech update, or None when there is none."""
    if not isinstance(config, dict):
        return None
    enabled = config.get("enabled")
    return enabled if isinstance(enabled, bool) else None


def apply_speech_output(session: Any, config: Any) -> bool | None:
    """Turn the session's spoken answers on or off. Returns the new state, or None."""
    enabled = speech_enabled(config)
    if enabled is None:
        logger.warning("speech update carried no usable 'enabled' flag")
        return None
    output = getattr(session, "output", None)
    if output is None or not callable(getattr(output, "set_audio_enabled", None)):
        return None
    if not enabled:
        # What is being said now stops too: "answers on screen only" means now.
        _quietly(session, "interrupt")
    output.set_audio_enabled(enabled)
    logger.info("Spoken answers %s", "on" if enabled else "off (screen only)")
    return enabled


def push_to_talk_state(config: Any) -> str | None:
    if not isinstance(config, dict):
        return None
    state = config.get("state")
    return state if state in PTT_STATES else None


def apply_push_to_talk(session: Any, config: Any) -> str | None:
    """Open or close the microphone for push-to-talk. Returns the state applied, or None."""
    state = push_to_talk_state(config)
    if state is None:
        logger.warning("push_to_talk update carried no usable state")
        return None
    audio_input = getattr(session, "input", None)
    if audio_input is None or not callable(getattr(audio_input, "set_audio_enabled", None)):
        return None
    if state == PTT_HOLD:
        # The user is about to speak: stop talking and forget a half-heard turn.
        _quietly(session, "interrupt")
        _quietly(session, "clear_user_turn")
        audio_input.set_audio_enabled(True)
    elif state == PTT_RELEASE:
        audio_input.set_audio_enabled(False)
        # Answer now, without waiting for the end-of-turn delay.
        _quietly(session, "commit_user_turn")
    else:
        audio_input.set_audio_enabled(True)
    logger.info("Push-to-talk: %s", state)
    return state


def mic_muted(config: Any) -> bool | None:
    """The `muted` flag of a mic update, or None when there is none."""
    if not isinstance(config, dict):
        return None
    muted = config.get("muted")
    return muted if isinstance(muted, bool) else None


def apply_mic(session: Any, config: Any) -> bool | None:
    """Stop or start listening to the user. Returns whether it is muted now, or None."""
    muted = mic_muted(config)
    if muted is None:
        logger.warning("mic update carried no usable 'muted' flag")
        return None
    audio_input = getattr(session, "input", None)
    if audio_input is None or not callable(getattr(audio_input, "set_audio_enabled", None)):
        return None
    if muted:
        # Whatever was half-heard is not a turn. Kwami is not interrupted.
        _quietly(session, "clear_user_turn")
    audio_input.set_audio_enabled(not muted)
    logger.info("Microphone %s", "muted" if muted else "open")
    return muted


def apply_voice_command(session: Any, update_type: Any, config: Any) -> Any:
    """Route one voice-command update. Returns what was applied, or None."""
    if update_type == MIC_UPDATE:
        return apply_mic(session, config)
    if update_type == SPEECH_UPDATE:
        return apply_speech_output(session, config)
    if update_type == PUSH_TO_TALK_UPDATE:
        return apply_push_to_talk(session, config)
    return None


def _quietly(session: Any, method: str) -> None:
    fn = getattr(session, method, None)
    if not callable(fn):
        return
    try:
        result = fn()
    except Exception as e:
        # Nothing to interrupt, no turn to commit.
        logger.debug("%s skipped: %s", method, e)
        return
    # commit_user_turn returns a future: nobody awaits it, so keep its
    # exception (an empty turn, a closed session) from being reported as unretrieved.
    add_done = getattr(result, "add_done_callback", None)
    if callable(add_done):
        add_done(_consume)


def _consume(future: Any) -> None:
    with contextlib.suppress(Exception):  # a cancelled future raises here
        future.exception()
