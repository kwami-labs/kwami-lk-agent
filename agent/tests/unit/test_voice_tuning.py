"""A voice's fine settings: checked, built in, and changed in the middle of a call."""

from __future__ import annotations

import inspect
from typing import Any

import pytest

from src.domain import KwamiVoiceConfig
from src.factories.tts import create_tts, voice_options
from src.factories.voice_tuning import parse_tuning
from src.handlers.realtime import apply_standard_fields

ELEVEN_VOICE = "cgSgspJ2msm6clMCkdW9"


@pytest.mark.parametrize("raw", [None, "calm", [], {"elevenlabs": 3}, {"openai": {"x": 1}}])
def test_anything_else_is_no_settings(raw: Any) -> None:
    assert parse_tuning(raw) == {}


def test_each_value_is_brought_into_its_range_and_the_unknown_left_out() -> None:
    assert parse_tuning(
        {
            "elevenlabs": {"stability": 4, "style": True, "use_speaker_boost": False, "x": 1},
            "cartesia": {"volume": 0, "emotion": "furious"},
        }
    ) == {
        "elevenlabs": {"stability": 1.0, "use_speaker_boost": False},
        "cartesia": {"volume": 0.5},
    }


def test_a_provider_with_nothing_usable_is_left_out() -> None:
    assert parse_tuning({"cartesia": {"emotion": "furious"}}) == {}


def test_a_switch_of_engine_carries_them() -> None:
    voice = KwamiVoiceConfig(pipeline_type="realtime")
    calm = {"cartesia": {"emotion": "calm"}}
    assert apply_standard_fields(voice, {"tts_tuning": calm}) == {"tts_tuning"}
    assert apply_standard_fields(voice, {"tts_tuning": calm}) == set()
    assert voice.tts_tuning == calm


@pytest.fixture
def keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("ELEVEN_API_KEY", "CARTESIA_API_KEY", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"):
        monkeypatch.setenv(name, "test")


@pytest.mark.parametrize(
    ("provider", "voice", "tuning", "seen"),
    [
        ("elevenlabs", ELEVEN_VOICE, {"stability": 0.31, "style": 0.4}, "0.31"),
        ("cartesia", "v_ZMPWZvfoRpsC", {"emotion": "calm", "volume": 1.4}, "calm"),
        ("cartesia", "13ff5deb-2591-42ad-a356-63a04e524411", {"emotion": "calm"}, "calm"),
    ],
)
def test_the_real_engine_is_built_with_them_and_takes_them_live(
    provider: str, voice: str, tuning: dict[str, Any], seen: str, keys: None
) -> None:
    config = KwamiVoiceConfig(tts_provider=provider, tts_model="", tts_voice=voice)
    plain = create_tts(config)
    assert seen not in str(vars(plain)["_opts"])

    config.tts_tuning = {provider: tuning}
    assert seen in str(vars(create_tts(config))["_opts"])

    options = voice_options(config)
    assert options.keys() <= inspect.signature(plain.update_options).parameters.keys()
    plain.update_options(**options)
    assert seen in str(vars(plain)["_opts"])


def test_another_provider_s_settings_stay_out_of_it(keys: None) -> None:
    config = KwamiVoiceConfig(
        tts_provider="cartesia",
        tts_voice="v_ZMPWZvfoRpsC",
        tts_tuning={"elevenlabs": {"stability": 0.3}},
    )
    assert voice_options(config) == {"extra_kwargs": {"speed": 1.0}}


def test_google_takes_the_rate_and_elevenlabs_on_livekit_nothing(env_setting) -> None:
    google = KwamiVoiceConfig(tts_provider="google", tts_speed=1.2)
    assert voice_options(google) == {"speaking_rate": 1.2}

    for name in ("ELEVEN_API_KEY", "ELEVENLABS_API_KEY"):
        env_setting(name, None)
    eleven = KwamiVoiceConfig(tts_provider="elevenlabs", tts_voice=ELEVEN_VOICE, tts_speed=1.2)
    assert voice_options(eleven) == {}
