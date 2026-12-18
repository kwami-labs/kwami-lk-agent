"""Only speech reaches the paid ear.

A streaming STT (Deepgram) bills every second of audio it is sent, silence
included: an open call in which nobody spoke for a minute cost a minute of
listening. The gate holds the audio back while nobody is talking and lets it
through from the moment someone is:

* **Opening.** The session's VAD says the user is speaking, or the frame is
  clearly louder than the room's own noise floor. The second one is a safety
  net: a gate that only trusted the VAD would leave Kwami deaf if the VAD
  ever stopped reporting.
* **Nothing lost.** The last second of held-back audio is sent first, so the
  syllables the VAD needed before it was sure are still heard.
* **Closing late.** It stays open 1.5 s after the last speech, so the STT hears
  the end of the sentence and the silence it needs to finalize the words.

While closed, the STT's socket stays open (the plugin's keepalives are free),
so the next word is heard without reconnecting.
"""

from __future__ import annotations

from collections import deque
from collections.abc import AsyncIterable, AsyncIterator, Callable

import numpy as np
from livekit import rtc

#: Held-back audio sent ahead of the first speech, in seconds.
PRE_ROLL_SECONDS = 1.0
#: How long the gate stays open after the last speech, in seconds.
HANGOVER_SECONDS = 1.5
#: A frame this many times louder than the noise floor counts as speech.
LOUDNESS_RATIO = 3.0
#: Below this level (RMS, full scale = 1) nothing counts as speech.
MIN_LEVEL = 0.01
#: How fast the noise floor follows a quiet room (per frame).
FLOOR_SMOOTHING = 0.05
#: Frame durations add up with float drift: comparisons allow this much.
_EPSILON = 1e-6


def frame_level(frame: rtc.AudioFrame) -> float:
    """The frame's RMS level, full scale = 1."""
    samples = np.frombuffer(bytes(frame.data), dtype=np.int16)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples.astype(np.float32))))) / 32768.0


class SttGate:
    """Passes audio to the STT only around speech."""

    def __init__(
        self,
        speaking: Callable[[], bool],
        *,
        pre_roll: float = PRE_ROLL_SECONDS,
        hangover: float = HANGOVER_SECONDS,
    ) -> None:
        self._speaking = speaking
        self._pre_roll = pre_roll
        self._hangover = hangover
        self._floor: float | None = None
        #: Seconds of audio held back while closed, and sent while open.
        self.held_seconds = 0.0
        self.sent_seconds = 0.0

    def _loud(self, frame: rtc.AudioFrame) -> bool:
        level = frame_level(frame)
        if self._floor is None:
            self._floor = level
        loud = level >= MIN_LEVEL and level > self._floor * LOUDNESS_RATIO
        if not loud:
            self._floor += (level - self._floor) * FLOOR_SMOOTHING
        return loud

    async def filter(self, audio: AsyncIterable[rtc.AudioFrame]) -> AsyncIterator[rtc.AudioFrame]:
        held: deque[rtc.AudioFrame] = deque()
        held_duration = 0.0
        clock = 0.0
        open_until = -1.0
        async for frame in audio:
            clock += frame.duration
            # Both checks run on every frame: the noise floor keeps learning.
            loud = self._loud(frame)
            if self._speaking() or loud:
                open_until = clock + self._hangover
            if clock <= open_until + _EPSILON:
                while held:
                    earlier = held.popleft()
                    self.sent_seconds += earlier.duration
                    yield earlier
                held_duration = 0.0
                self.sent_seconds += frame.duration
                yield frame
                continue
            held.append(frame)
            held_duration += frame.duration
            while held_duration > self._pre_roll + _EPSILON:
                dropped = held.popleft()
                held_duration -= dropped.duration
                self.held_seconds += dropped.duration
