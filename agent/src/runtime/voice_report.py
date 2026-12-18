"""What a call really runs on: the ear, the brain and the voice, as built.

The app shows what the user chose; this says what the agent put together from
it, and which one of a stage's fallback chain is serving right now. Asked
"which models are you using?", the voice used to answer from the brain's status,
which names no ear and no voice, and filled the gap with a guess. Both the tool
that answers that question and the panel read this instead.

Never raises: a report must not take a call down.
"""

from __future__ import annotations

from typing import Any

from ..domain.pipelines import HYBRID_PIPELINE
from ..utils.logging import get_logger
from ..utils.out_of_credit import is_out_of_credit

logger = get_logger("runtime.voice_report")

#: The data message the app reads (`voice_status`).
VOICE_STATUS_TYPE = "voice_status"

REALTIME_PIPELINE = "realtime"

#: (report key, the agent's attribute, a fallback adapter's list of members).
STAGES: tuple[tuple[str, str, str], ...] = (
    ("hear", "stt", "_stt_instances"),
    ("think", "llm", "_llm_instances"),
    ("speak", "tts", "_tts_instances"),
)

#: Providers as the plugins call themselves -> the names the app and the config use.
_PROVIDER_NAMES = {
    "api.anthropic.com": "anthropic",
    "api.openai.com": "openai",
    "api.groq.com": "groq",
}


def _text(value: Any) -> str:
    """A plain string, or "" for NOT_GIVEN, None and anything else."""
    return value.strip() if isinstance(value, str) else ""


def _members(component: Any, attr: str) -> list[Any]:
    members = getattr(component, attr, None)
    return list(members) if isinstance(members, list | tuple) and members else []


def active_member(component: Any, attr: str) -> tuple[Any, int, int]:
    """The member serving now, its place in the chain and the chain's length.

    A fallback adapter sends each request to its first member still marked
    available; with none available it retries from the first.
    """
    members = _members(component, attr)
    if not members:
        return component, 0, 1
    statuses = getattr(component, "_status", None)
    if isinstance(statuses, list) and len(statuses) == len(members):
        for index, (member, status) in enumerate(zip(members, statuses, strict=True)):
            if getattr(status, "available", True):
                return member, index, len(members)
    return members[0], 0, len(members)


def _provider_of(instance: Any) -> str:
    module = type(instance).__module__
    if module.startswith("livekit.agents.inference"):
        return "livekit"
    if module.startswith("livekit.plugins."):
        return module.split(".")[2]
    provider = _text(getattr(instance, "provider", ""))
    return _PROVIDER_NAMES.get(provider, provider.lower())


def _model_of(instance: Any) -> str:
    try:
        model = _text(getattr(instance, "model", ""))
    except Exception:
        model = ""
    if model:
        return model
    opts = getattr(instance, "_opts", None)
    return _text(getattr(opts, "model", ""))


def _voice_of(instance: Any) -> str:
    opts = getattr(instance, "_opts", None)
    for holder in (opts, instance):
        for name in ("voice", "voice_id", "voice_name"):
            try:
                value = getattr(holder, name, None)
            except Exception:
                value = None
            if isinstance(value, str) and value.strip():
                return value.strip()
            # ElevenLabs keeps a `Voice`, some plugins a dataclass with an id.
            nested = _text(getattr(value, "id", None)) or _text(getattr(value, "name", None))
            if nested:
                return nested
    return ""


def describe(component: Any, attr: str, *, with_voice: bool = False) -> dict[str, Any]:
    """One stage as built: provider, model, voice, and whether a backup is serving."""
    member, index, chain = active_member(component, attr)
    stage: dict[str, Any] = {
        "provider": _provider_of(member),
        "model": _model_of(member),
        "backup": index > 0,
        "backups": chain - 1,
    }
    if with_voice:
        stage["voice"] = _voice_of(member)
    return stage


def _chosen(voice: Any) -> dict[str, dict[str, str]]:
    """What the app asked for, stage by stage."""
    pipeline = getattr(voice, "pipeline_type", "standard")
    realtime = {
        "provider": voice.realtime_provider,
        "model": voice.realtime_model,
        "voice": voice.realtime_voice,
    }
    tts = {"provider": voice.tts_provider, "model": voice.tts_model, "voice": voice.tts_voice}
    if pipeline == REALTIME_PIPELINE:
        return {"hear": realtime, "think": realtime, "speak": realtime}
    if pipeline == HYBRID_PIPELINE:
        return {"hear": realtime, "think": realtime, "speak": tts}
    return {
        "hear": {"provider": voice.stt_provider, "model": voice.stt_model},
        "think": {"provider": voice.llm_provider, "model": voice.llm_model},
        "speak": tts,
    }


def voice_report(agent: Any) -> dict[str, Any]:
    """`{"type": "voice_status", "pipeline", "hear", "think", "speak", "chosen"}`.

    `hear`, `think` and `speak` are what the call runs on now; `chosen` is what the
    app asked for. A stage on a backup says so (`backup: true`).
    """
    report: dict[str, Any] = {"type": VOICE_STATUS_TYPE}
    try:
        voice = agent.kwami_config.voice
        pipeline = getattr(voice, "pipeline_type", "standard")
        report["pipeline"] = pipeline
        report["chosen"] = _chosen(voice)
        llm = getattr(agent, "llm", None)
        if pipeline in (REALTIME_PIPELINE, HYBRID_PIPELINE) and llm is not None:
            live = {
                "provider": voice.realtime_provider,
                "model": _model_of(llm) or voice.realtime_model,
                "backup": False,
                "backups": 0,
            }
            report["hear"] = dict(live)
            report["think"] = dict(live)
            if pipeline == REALTIME_PIPELINE:
                report["speak"] = {**live, "voice": voice.realtime_voice}
            else:
                tts = getattr(agent, "tts", None)
                report["speak"] = describe(tts, "_tts_instances", with_voice=True) if tts else {}
            return report
        for key, attr, members in STAGES:
            component = getattr(agent, attr, None)
            if component is None:
                report[key] = {}
                continue
            report[key] = describe(component, members, with_voice=key == "speak")
            # The chosen one gave way because its account is spent: topping it up
            # is the user's to do, waiting is not.
            if report[key]["backup"] and is_out_of_credit(
                getattr(agent, "stage_errors", {}).get(attr)
            ):
                report[key]["outOfCredit"] = True
    except Exception:
        logger.warning("Could not describe the running voice", exc_info=True)
    return report
