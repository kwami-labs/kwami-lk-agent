"""Only the audio around speech reaches the paid ear (runtime/stt_gate.py)."""

from __future__ import annotations

from collections.abc import AsyncIterator

import numpy as np
from livekit import rtc

from src.runtime.stt_gate import SttGate, frame_level

RATE = 16000
SAMPLES = 160  # 10 ms


def _frame(level: float) -> rtc.AudioFrame:
    samples = np.full(SAMPLES, int(level * 32767), dtype=np.int16)
    return rtc.AudioFrame(samples.tobytes(), RATE, 1, SAMPLES)


async def _stream(levels: list[float]) -> AsyncIterator[rtc.AudioFrame]:
    for level in levels:
        yield _frame(level)


async def _passed(gate: SttGate, levels: list[float]) -> list[float]:
    return [round(frame_level(f), 2) async for f in gate.filter(_stream(levels))]


def test_level_of_an_empty_frame_is_silence() -> None:
    assert frame_level(rtc.AudioFrame(b"", RATE, 1, 0)) == 0.0


async def test_silence_never_reaches_the_ear() -> None:
    gate = SttGate(lambda: False)

    assert await _passed(gate, [0.001] * 300) == []
    assert gate.sent_seconds == 0.0
    assert round(gate.held_seconds, 2) == 2.0  # 3 s heard, the last 1 s still held


async def test_speech_is_sent_with_the_second_before_it_and_closes_late() -> None:
    gate = SttGate(lambda: False, pre_roll=0.05, hangover=0.03)
    levels = [0.001] * 10 + [0.5] * 3 + [0.001] * 10

    passed = await _passed(gate, levels)

    # 5 frames of lead-in, the 3 loud ones, then 3 frames of hangover.
    assert passed == [0.0] * 5 + [0.5] * 3 + [0.0] * 3
    assert round(gate.sent_seconds, 2) == 0.11


async def test_the_vad_opens_it_for_quiet_speech() -> None:
    speaking = iter([False, True, False, False, False, False])
    gate = SttGate(lambda: next(speaking), pre_roll=0.0, hangover=0.02)

    passed = await _passed(gate, [0.002] * 6)

    assert len(passed) == 3  # the frame the VAD named, then 20 ms of hangover


async def test_a_noisy_room_raises_the_floor() -> None:
    gate = SttGate(lambda: False, pre_roll=0.0, hangover=0.0)

    # A steady hum is not speech, however loud it is.
    assert await _passed(gate, [0.05] * 50) == []
