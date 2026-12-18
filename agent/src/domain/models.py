"""Resolving a spoken model name to a provider and a model id.

The settings UI hands the backend exact ids (`openai/gpt-4.1-mini`). Speech
does not: a user says "switch to Claude", "use Gemini Flash", "put me on the
fastest one". Both have to land on the same `(provider, model)` pair, or the
agent will cheerfully announce a switch that `create_llm` then silently
reverses -- its fallback path returns OpenAI for any provider it cannot build,
logging a warning the user never sees.

So this module is deliberately small and total:

* it recognises *families*, not a frozen catalogue, because a model list goes
  stale in weeks and a wrong "I can't do that" is worse than passing a name
  through;
* an unrecognised name is returned unchanged with the current provider, so a
  new model works the day it ships;
* and it never decides whether a provider is *usable* -- that needs credentials
  and installed plugins, so it lives in `factories`, next to the thing that
  would otherwise fall back in silence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: Provider defaults, used when the user names a provider but not a model
#: ("switch to Claude"). Kept to the current flagship-for-voice of each family:
#: these sit in the conversational latency band, which a reasoning model does not.
PROVIDER_DEFAULT_MODEL: dict[str, str] = {
    "openai": "gpt-6-luna",
    "anthropic": "claude-haiku-5-5",
    "google": "gemini-3.5-flash-lite",
    "groq": "openai/gpt-oss-120b",
    "deepseek": "deepseek-flash",
    "mistral": "mistral-large-latest",
    "cerebras": "llama3.1-70b",
    "ollama": "llama3.2",
}

#: What people call each provider out loud. Matched as whole words against the
#: lowercased request, longest alias first.
PROVIDER_ALIASES: dict[str, str] = {
    "openai": "openai",
    "open ai": "openai",
    "gpt": "openai",
    "chatgpt": "openai",
    "o1": "openai",
    "o3": "openai",
    "anthropic": "anthropic",
    "claude": "anthropic",
    "sonnet": "anthropic",
    "haiku": "anthropic",
    "opus": "anthropic",
    "google": "google",
    "gemini": "google",
    "groq": "groq",
    "llama": "groq",
    "deepseek": "deepseek",
    "deep seek": "deepseek",
    "mistral": "mistral",
    "mixtral": "mistral",
    "cerebras": "cerebras",
    "ollama": "ollama",
    "local": "ollama",
}

#: Models their providers withdrew, or are about to, that a kwami may still have saved,
#: each with the one to use instead. Without this a saved one costs the voice its first
#: turn to the failover on every call, and a spoken switch to it reports a change that
#: never happened. From the providers' own tables, read 2026-12-18:
#: developers.openai.com/api/docs/deprecations (GPT-4o and 4.1 stop on 2027-01-14, the
#: first realtime models on 2027-01-20, the transcribers on 2027-02-26),
#: ai.google.dev/gemini-api/docs/deprecations (3.1 TTS stops on 2027-01-30) and
#: platform.claude.com/docs/en/about-claude/model-deprecations. Groq's and DeepSeek's
#: answered 404 on 2026-12-10. A date or "-latest" at the end is not written here.
RETIRED_MODELS: dict[str, dict[str, str]] = {
    "anthropic": {
        # Each to the same tier: whoever chose Sonnet or Opus keeps it.
        "claude-3-haiku": "claude-haiku-5-5",
        "claude-3-5-haiku": "claude-haiku-5-5",
        "claude-3-sonnet": "claude-sonnet-5-5",
        "claude-3-5-sonnet": "claude-sonnet-5-5",
        "claude-3-7-sonnet": "claude-sonnet-5-5",
        "claude-sonnet-4": "claude-sonnet-5-5",
        "claude-sonnet-4-5": "claude-sonnet-5-5",
        "claude-3-opus": "claude-opus-5-5",
        "claude-opus-4": "claude-opus-5-5",
        "claude-opus-4-1": "claude-opus-5-5",
        "claude-opus-4-5": "claude-opus-5-5",
    },
    "deepseek": {"deepseek-chat": "deepseek-flash", "deepseek-reasoner": "deepseek-v4-pro"},
    "google": {
        "gemini-1.5-flash": "gemini-3.5-flash-lite",
        "gemini-1.5-flash-8b": "gemini-3.5-flash-lite",
        "gemini-1.5-pro": "gemini-3.6-flash",
        "gemini-2.0-flash": "gemini-3.5-flash-lite",
        "gemini-2.0-flash-lite": "gemini-3.1-flash-lite",
        # Google answers these two with the model named here already.
        "gemini-2.5-flash": "gemini-3.5-flash-lite",
        "gemini-3.5-flash": "gemini-3.6-flash",
        "gemini-3-pro-preview": "gemini-3.1-pro-preview",
        "gemini-3.1-flash-tts-preview": "gemini-3.8-flash-tts",
    },
    "groq": {
        "llama-3.1-8b-instant": "openai/gpt-oss-20b",
        "llama-3.3-70b-versatile": "openai/gpt-oss-120b",
    },
    "openai": {
        "gpt-3.5-turbo": "gpt-6-luna",
        "gpt-4": "gpt-5.2",
        "gpt-4-turbo": "gpt-5.2",
        "gpt-4.1": "gpt-6-luna",
        "gpt-4.1-mini": "gpt-6-luna",
        "gpt-4.1-nano": "gpt-6-luna",
        "gpt-4o": "gpt-6-luna",
        "gpt-4o-mini": "gpt-6-luna",
        "gpt-5": "gpt-5.2",
        "gpt-5-mini": "gpt-6-luna",
        "gpt-5-nano": "gpt-6-luna",
        "gpt-5-chat": "gpt-6-luna",
        "gpt-5.1-chat": "gpt-6-luna",
        "o1": "gpt-5.2",
        "o3": "gpt-5.2",
        "o3-mini": "gpt-6-luna",
        "o4-mini": "gpt-6-luna",
        "gpt-realtime": "gpt-realtime-2.1",
        "gpt-realtime-2": "gpt-realtime-2.1",
        "gpt-realtime-mini": "gpt-realtime-2.1-mini",
        "gpt-4o-realtime": "gpt-realtime-2.1",
        "gpt-4o-realtime-preview": "gpt-realtime-2.1",
        "gpt-4o-mini-realtime": "gpt-realtime-2.1-mini",
        "gpt-4o-mini-realtime-preview": "gpt-realtime-2.1-mini",
        "whisper-1": "gpt-transcribe",
        "gpt-4o-transcribe": "gpt-transcribe",
        "gpt-4o-mini-transcribe": "gpt-transcribe",
    },
}

#: What a dated or floating id adds to its model: "gpt-4o-2024-08-06",
#: "claude-sonnet-4-20250514", "claude-3-opus-latest".
_SNAPSHOT = re.compile(r"-(\d{4}-\d{2}-\d{2}|\d{8}|latest)$")


def current_model(provider: str, model: str) -> str:
    """`model`, or what replaced it if its provider withdrew it (`RETIRED_MODELS`)."""
    retired = RETIRED_MODELS.get(provider, {})
    return retired.get(model) or retired.get(_SNAPSHOT.sub("", model)) or model


#: Realtime (speech-to-speech) providers and their defaults. A realtime session
#: cannot run an ordinary chat model, so "switch to Claude" while on the
#: realtime pipeline has to be answered, not silently mistranslated.
REALTIME_PROVIDER_DEFAULT_MODEL: dict[str, str] = {
    "openai": "gpt-realtime-2.1",
    "google": "gemini-3.8-live",
}

REALTIME_PROVIDER_ALIASES: dict[str, str] = {
    "openai": "openai",
    "open ai": "openai",
    "gpt": "openai",
    "gpt realtime": "openai",
    "chatgpt": "openai",
    "google": "google",
    "gemini": "google",
    "gemini live": "google",
}


@dataclass(frozen=True)
class ModelChoice:
    """A resolved model request.

    `recognised` refers to the *provider family*, not the exact model id: a
    brand-new model on a known provider is recognised and passed through on
    trust, because refusing it would cap the agent at the models that existed
    when this table was written. False means no family was identified at all
    and the current provider was kept as a guess -- which the caller should
    surface rather than reporting a confident switch.
    """

    provider: str
    model: str
    recognised: bool


def _match_provider(request: str, aliases: dict[str, str]) -> str | None:
    """Longest alias that appears in `request`, or None.

    Longest-first matters: "open ai" must not be decided by the "ai" of another
    alias, and "gemini live" must beat "gemini".
    """
    for alias in sorted(aliases, key=len, reverse=True):
        if alias in request:
            return aliases[alias]
    return None


def _looks_like_a_model_id(request: str) -> bool:
    """True for things that are already ids rather than spoken names.

    Model ids carry a digit and a separator (`gpt-4.1-mini`, `llama3.1-70b`,
    `claude-3-5-sonnet-latest`). A bare "claude" does not, and must fall through
    to the provider default instead of being sent as a model name.
    """
    return any(ch.isdigit() for ch in request) and ("-" in request or "." in request)


def resolve_model(
    request: str,
    current_provider: str,
    *,
    realtime: bool = False,
) -> ModelChoice:
    """Turn what the user said into a `(provider, model)` pair.

    Args:
        request: A provider name, a model id, or both ("Claude Sonnet",
            "anthropic/claude-3-5-haiku-latest", "gpt-4.1-mini").
        current_provider: Used when the request names a model but no provider.
        realtime: Resolve against the speech-to-speech families instead.
    """
    aliases = REALTIME_PROVIDER_ALIASES if realtime else PROVIDER_ALIASES
    defaults = REALTIME_PROVIDER_DEFAULT_MODEL if realtime else PROVIDER_DEFAULT_MODEL

    raw = (request or "").strip()
    normalized = raw.lower()
    if not normalized:
        return ModelChoice(current_provider, "", recognised=False)

    # An explicit "provider/model" is unambiguous; take it at its word.
    if "/" in raw:
        prefix, _, suffix = raw.partition("/")
        provider = aliases.get(prefix.strip().lower(), prefix.strip().lower())
        model = current_model(provider, suffix.strip())
        return ModelChoice(provider, model, recognised=provider in defaults)

    matched = _match_provider(normalized, aliases)

    if matched is None:
        # No family recognised: keep the current provider and pass the name
        # through, so a model released after this table was written still works.
        return ModelChoice(current_provider, raw, recognised=False)

    if _looks_like_a_model_id(normalized):
        return ModelChoice(matched, current_model(matched, raw), recognised=True)

    return ModelChoice(matched, defaults.get(matched, ""), recognised=True)
