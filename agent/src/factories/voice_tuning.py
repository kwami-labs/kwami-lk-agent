"""The fine settings a provider offers for a voice, checked as they come from the app.

`tts_tuning` keeps one entry per provider, so each keeps its own when the user goes from
one to another: `{"elevenlabs": {"stability": 0.4}, "cartesia": {"emotion": "calm"}}`.
A value out of range would be answered with an error in the middle of a call.
"""

from __future__ import annotations

from typing import Any

#: What each provider takes and between which values (its own documentation). The app
#: has the same table (kwami-app, src/lib/voiceTuning.ts).
TUNING_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "elevenlabs": {"stability": (0.0, 1.0), "similarity_boost": (0.0, 1.0), "style": (0.0, 1.0)},
    "cartesia": {"volume": (0.5, 2.0)},
}

#: Sonic's main emotions, the ones Cartesia says come out most reliably.
CARTESIA_EMOTIONS = frozenset(
    {"neutral", "calm", "content", "excited", "happy", "sad", "angry", "scared"}
)


def parse_tuning(raw: Any) -> dict[str, dict[str, Any]]:
    """Only the settings each provider knows, within their ranges; {} for anything else."""
    tuning: dict[str, dict[str, Any]] = {}
    if not isinstance(raw, dict):
        return tuning
    for provider, ranges in TUNING_RANGES.items():
        given = raw.get(provider)
        if not isinstance(given, dict):
            continue
        clean: dict[str, Any] = {}
        for key, (low, high) in ranges.items():
            value = given.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                clean[key] = round(min(high, max(low, float(value))), 2)
        if provider == "elevenlabs" and isinstance(given.get("use_speaker_boost"), bool):
            clean["use_speaker_boost"] = given["use_speaker_boost"]
        if provider == "cartesia" and given.get("emotion") in CARTESIA_EMOTIONS:
            clean["emotion"] = given["emotion"]
        if clean:
            tuning[provider] = clean
    return tuning
