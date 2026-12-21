"""One call to one model, with that model's own way of searching the web.

Each runner takes a task and returns a `BrainAnswer`: the text, what it cost,
and where it looked. They never raise for a provider failure -- a model that is
down or out of quota becomes an answer saying so, because the bridge has to
tell the user something either way and a traceback is not it.

Search is per provider, which is the point of having several:

* Claude: Anthropic's server-side ``web_search`` and ``web_fetch``.
* Gemini: grounding with Google Search.
* GPT: the Responses API's ``web_search``.
* Grok: the same API at xAI, which adds ``x_search`` to read X.

The others (Groq, DeepSeek, Mistral, OpenRouter) only think: they take the
OpenAI chat format, at their own address, and have no search of their own.

When the user picked "both" and a Tavily key exists, Claude and GPT also get a
``tavily_search`` tool run here, on our side.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..utils.logging import get_logger
from ..utils.out_of_credit import is_out_of_credit
from .ledger import anthropic_cost, search_cost, token_cost

logger = get_logger("brain.providers")

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
XAI_URL = "https://api.x.ai/v1"
COMPATIBLE_URLS = {
    "openrouter": "https://openrouter.ai/api/v1",
    "groq": "https://api.groq.com/openai/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "mistral": "https://api.mistral.ai/v1",
}
PROVIDER_NAMES = {
    "openai": "OpenAI",
    "xai": "xAI",
    "openrouter": "OpenRouter",
    "groq": "Groq",
    "deepseek": "DeepSeek",
    "mistral": "Mistral",
}
MAX_TOOL_ROUNDS = 8
#: Models that take the dynamic-filtering web tools; the rest get the basic ones.
_DYNAMIC_WEB_TOOLS = (
    "claude-opus-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-sonnet-5",
    "claude-fable",
)
#: Models that accept the server-side refusal fallback in its "default" form.
_FALLBACK_MODELS = ("claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-1", "claude-fable-5-2")

EFFORT_BY_DIFFICULTY = {"simple": "low", "normal": "medium", "hard": "high"}
#: Gemini 3 thinks at its highest level unless told otherwise, also for a lookup.
THINKING_LEVEL_BY_DIFFICULTY = {"simple": "LOW", "normal": "MEDIUM", "hard": "HIGH"}
#: OpenAI's reasoning models, which take `reasoning.effort`; the others refuse it.
_OPENAI_REASONING = ("gpt-5", "gpt-6", "o1", "o3", "o4")


def gemini_thinking(model: str, difficulty: str) -> Any:
    """The thinking level for a Gemini 3 model, or None to leave the model's own."""
    from google.genai import types

    if not model.startswith("gemini-3"):
        return None
    level = THINKING_LEVEL_BY_DIFFICULTY.get(difficulty, "MEDIUM")
    return types.ThinkingConfig(thinking_level=types.ThinkingLevel(level))


def openai_reasoning(provider: str, model: str, difficulty: str) -> Any:
    """The reasoning effort for an OpenAI reasoning model, or omit for the rest."""
    import openai

    if provider != "openai" or not model.startswith(_OPENAI_REASONING):
        return openai.omit
    return {"effort": EFFORT_BY_DIFFICULTY.get(difficulty, "medium")}


@dataclass
class BrainAnswer:
    text: str
    model_id: str
    model: str
    cost_usd: float = 0.0
    searches: int = 0
    sources: list[str] = field(default_factory=list)
    ok: bool = True
    #: The provider said "out of quota" (429): retrying soon only fails again.
    rate_limited: bool = False
    #: The account has no money left: no model on that key answers until it is topped up.
    out_of_credit: bool = False
    #: Answered on the Claude account of the user's PC, not on an API key.
    via_account: bool = False
    #: The provider itself failed -- a bad key, a quota, an outage, no connection --
    #: so another model of the same provider would most likely fail the same way.
    provider_down: bool = False
    #: The prompt carried the user's instructions (set by the bridge, not the provider).
    briefed: bool = False


@dataclass
class BrainRequest:
    task: str
    system: str
    difficulty: str = "normal"
    native_search: bool = True
    tavily_key: str = ""


def _failure(
    model_id: str,
    model: str,
    message: str,
    *,
    provider_down: bool = False,
    rate_limited: bool = False,
    out_of_credit: bool = False,
) -> BrainAnswer:
    return BrainAnswer(
        text=message,
        model_id=model_id,
        model=model,
        ok=False,
        provider_down=provider_down or rate_limited or out_of_credit,
        rate_limited=rate_limited,
        out_of_credit=out_of_credit,
    )


def _spent(model_id: str, model: str, name: str) -> BrainAnswer:
    """The account has no money left, which waiting does not fix: say so."""
    return _failure(model_id, model, f"Tu cuenta de {name} no tiene saldo.", out_of_credit=True)


def _server_side(status: int | None) -> bool:
    """A status that says the provider is unwell, not that the request was wrong."""
    return status is None or status >= 500 or status in (401, 403, 429)


async def _tavily(api_key: str, query: str) -> str:
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                TAVILY_SEARCH_URL,
                json={
                    "query": query,
                    "search_depth": "advanced",
                    "max_results": 6,
                    "include_answer": True,
                },
                headers={"Authorization": f"Bearer {api_key}"},
            )
            response.raise_for_status()
            data = response.json()
    except Exception as e:
        return f"Tavily search failed: {e}"
    results = [
        {"title": r.get("title"), "url": r.get("url"), "content": (r.get("content") or "")[:800]}
        for r in (data.get("results") or [])[:6]
        if isinstance(r, dict)
    ]
    return json.dumps({"answer": data.get("answer"), "results": results}, ensure_ascii=False)


TAVILY_TOOL = {
    "name": "tavily_search",
    "description": (
        "Search the web through Tavily. Use it alongside web_search when you want a "
        "second, independent set of sources."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "What to search for."}},
        "required": ["query"],
        "additionalProperties": False,
    },
}

TAVILY_FUNCTION = {
    "type": "function",
    "name": "tavily_search",
    "description": TAVILY_TOOL["description"],
    "parameters": TAVILY_TOOL["input_schema"],
}


async def run_anthropic(
    api_key: str, model_id: str, model: str, request: BrainRequest
) -> BrainAnswer:
    import anthropic

    tools: list[dict[str, Any]] = []
    if request.native_search:
        if model.startswith(_DYNAMIC_WEB_TOOLS):
            tools += [
                {"type": "web_search_20260209", "name": "web_search", "max_uses": 8},
                {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": 6},
            ]
        else:
            tools += [
                {"type": "web_search_20250305", "name": "web_search", "max_uses": 8},
                {"type": "web_fetch_20250910", "name": "web_fetch", "max_uses": 6},
            ]
    if request.tavily_key:
        tools.append(TAVILY_TOOL)

    params: dict[str, Any] = {
        "model": model,
        "max_tokens": 16000,
        "system": request.system,
        "output_config": {"effort": EFFORT_BY_DIFFICULTY.get(request.difficulty, "medium")},
        # A search round resends the system, the tools and every earlier round. With
        # the marker on the last block, each round reads what the one before wrote
        # at a tenth of the price; a prompt shorter than the model's minimum is
        # simply not cached.
        "cache_control": {"type": "ephemeral"},
    }
    if tools:
        params["tools"] = tools
    use_fallback = model.startswith(_FALLBACK_MODELS)

    client = anthropic.AsyncAnthropic(api_key=api_key, timeout=600.0)
    # The SDK types messages as a TypedDict union; these are built as plain dicts.
    messages: list[Any] = [{"role": "user", "content": request.task}]
    cost = 0.0
    searches = 0
    sources: list[str] = []
    response: Any = None
    try:
        for _ in range(MAX_TOOL_ROUNDS):
            if use_fallback:
                response = await client.beta.messages.create(
                    messages=messages,
                    betas=["server-side-fallback-2026-07-01"],
                    fallbacks="default",
                    **params,
                )
            else:
                response = await client.messages.create(messages=messages, **params)

            usage = response.usage
            cost += anthropic_cost(model, usage)
            server = getattr(usage, "server_tool_use", None)
            round_searches = getattr(server, "web_search_requests", 0) or 0 if server else 0
            searches += round_searches
            cost += search_cost("anthropic", round_searches)
            for block in response.content:
                if block.type == "web_search_tool_result" and isinstance(block.content, list):
                    sources += [r.url for r in block.content if getattr(r, "url", None)]

            if response.stop_reason == "pause_turn":
                # The server-side search loop hit its limit; resend and it resumes.
                messages.append({"role": "assistant", "content": response.content})
                continue
            if response.stop_reason == "tool_use":
                results = []
                for block in response.content:
                    if block.type == "tool_use" and block.name == "tavily_search":
                        query = (
                            block.input.get("query", "") if isinstance(block.input, dict) else ""
                        )
                        searches += 1
                        results.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": await _tavily(request.tavily_key, str(query)),
                            }
                        )
                if not results:
                    break
                messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": results})
                continue
            break
    except anthropic.AuthenticationError:
        return _failure(model_id, model, "La clave de Anthropic no es válida.", provider_down=True)
    except anthropic.RateLimitError as e:
        if is_out_of_credit(e):
            return _spent(model_id, model, "Anthropic")
        # The SDK has already retried it; one more task now only fails again.
        return _failure(
            model_id,
            model,
            "Anthropic está limitando las peticiones ahora mismo.",
            rate_limited=True,
        )
    except anthropic.APIStatusError as e:
        logger.warning("Anthropic %s failed: %s", model, e)
        if is_out_of_credit(e):
            return _spent(model_id, model, "Anthropic")
        return _failure(
            model_id,
            model,
            f"Anthropic devolvió un error {e.status_code}.",
            provider_down=_server_side(e.status_code),
        )
    except anthropic.APIConnectionError:
        return _failure(model_id, model, "No pude conectar con Anthropic.", provider_down=True)

    if response is None:
        return _failure(model_id, model, "Sin respuesta.")
    if response.stop_reason == "refusal":
        return BrainAnswer(
            text="El modelo declinó esta tarea.",
            model_id=model_id,
            model=model,
            cost_usd=cost,
            ok=False,
        )
    # With web search the text arrives split at every citation, mid-sentence.
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    return BrainAnswer(
        text=text or "Sin contenido.",
        model_id=model_id,
        model=getattr(response, "model", model) or model,
        cost_usd=cost,
        searches=searches,
        sources=list(dict.fromkeys(sources))[:12],
    )


async def run_gemini(api_key: str, model_id: str, model: str, request: BrainRequest) -> BrainAnswer:
    from google import genai
    from google.genai import types

    tools: list[Any] | None = (
        [types.Tool(google_search=types.GoogleSearch())] if request.native_search else None
    )
    try:
        client = genai.Client(api_key=api_key)
        response = await client.aio.models.generate_content(
            model=model,
            contents=request.task,
            config=types.GenerateContentConfig(
                system_instruction=request.system,
                tools=tools,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                thinking_config=gemini_thinking(model, request.difficulty),
            ),
        )
    except Exception as e:  # google-genai raises one error family for everything
        logger.warning("Gemini %s failed: %s", model, e)
        code = getattr(e, "code", None)
        if code == 402:
            return _spent(model_id, model, "Google")
        if code == 429:
            return _failure(
                model_id, model, "La cuota de Gemini está agotada ahora mismo.", rate_limited=True
            )
        return _failure(
            model_id,
            model,
            f"Gemini devolvió un error{f' {code}' if code else ''}.",
            provider_down=_server_side(code if isinstance(code, int) else None),
        )

    usage = response.usage_metadata
    tokens_in = (getattr(usage, "prompt_token_count", 0) or 0) + (
        getattr(usage, "tool_use_prompt_token_count", 0) or 0
    )
    tokens_out = (getattr(usage, "candidates_token_count", 0) or 0) + (
        getattr(usage, "thoughts_token_count", 0) or 0
    )
    searches = 0
    sources: list[str] = []
    for candidate in response.candidates or []:
        grounding = getattr(candidate, "grounding_metadata", None)
        if grounding is None:
            continue
        searches += len(grounding.web_search_queries or [])
        for chunk in grounding.grounding_chunks or []:
            web = getattr(chunk, "web", None)
            if web is not None and web.uri:
                sources.append(web.title or web.uri)
    cost = token_cost("google", model, tokens_in, tokens_out) + search_cost("google", searches)
    text = (response.text or "").strip()
    return BrainAnswer(
        text=text or "Sin contenido.",
        model_id=model_id,
        model=model,
        cost_usd=cost,
        searches=searches,
        sources=list(dict.fromkeys(sources))[:12],
        ok=bool(text),
    )


def _openai_down(error: Any) -> bool:
    """Whether an OpenAI-style error is the provider's, not the request's."""
    return _server_side(getattr(error, "status_code", None))


async def run_openai(
    api_key: str,
    model_id: str,
    model: str,
    request: BrainRequest,
    *,
    provider: str = "openai",
    base_url: str | None = None,
    search_tools: tuple[str, ...] = ("web_search",),
) -> BrainAnswer:
    """The Responses API: OpenAI's, or xAI's at its own address with its own tools."""
    import openai

    name = PROVIDER_NAMES[provider]
    tools: list[Any] = []
    if request.native_search:
        tools += [{"type": tool} for tool in search_tools]
    if request.tavily_key:
        tools.append(TAVILY_FUNCTION)
    client = openai.AsyncOpenAI(api_key=api_key, base_url=base_url, timeout=600.0)
    cost = 0.0
    searches = 0
    input_items: list[Any] = [{"role": "user", "content": request.task}]
    response: Any = None
    try:
        for _ in range(MAX_TOOL_ROUNDS):
            response = await client.responses.create(
                model=model,
                instructions=request.system,
                input=input_items,
                tools=tools or openai.omit,
                reasoning=openai_reasoning(provider, model, request.difficulty),
            )
            usage = response.usage
            if usage is not None:
                cost += token_cost(provider, model, usage.input_tokens, usage.output_tokens)
            calls = [item for item in response.output if item.type == "function_call"]
            searches += sum(
                1 for item in response.output if item.type in ("web_search_call", "x_search_call")
            )
            if not calls:
                break
            input_items += list(response.output)
            for call in calls:
                try:
                    query = json.loads(call.arguments).get("query", "")
                except ValueError:
                    query = ""
                searches += 1
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": call.call_id,
                        "output": await _tavily(request.tavily_key, str(query)),
                    }
                )
    except openai.AuthenticationError:
        return _failure(model_id, model, f"La clave de {name} no es válida.", provider_down=True)
    except openai.RateLimitError as e:
        if is_out_of_credit(e):
            return _spent(model_id, model, name)
        return _failure(
            model_id, model, f"{name} está limitando las peticiones ahora mismo.", rate_limited=True
        )
    except openai.APIError as e:
        logger.warning("%s %s failed: %s", name, model, e)
        if is_out_of_credit(e):
            return _spent(model_id, model, name)
        return _failure(
            model_id, model, f"{name} devolvió un error.", provider_down=_openai_down(e)
        )

    cost += search_cost(provider, searches)
    text = (getattr(response, "output_text", "") or "").strip() if response is not None else ""
    return BrainAnswer(
        text=text or "Sin contenido.",
        model_id=model_id,
        model=model,
        cost_usd=cost,
        searches=searches,
        ok=bool(text),
    )


async def run_xai(api_key: str, model_id: str, model: str, request: BrainRequest) -> BrainAnswer:
    """Grok: the only model that can read X, as well as the web."""
    return await run_openai(
        api_key,
        model_id,
        model,
        request,
        provider="xai",
        base_url=XAI_URL,
        search_tools=("web_search", "x_search"),
    )


#: Tavily in the chat-completions format the compatible providers take.
TAVILY_CHAT_FUNCTION: Any = {
    "type": "function",
    "function": {
        "name": "tavily_search",
        "description": TAVILY_TOOL["description"],
        "parameters": TAVILY_TOOL["input_schema"],
    },
}


async def run_compatible(
    provider: str, api_key: str, model_id: str, model: str, request: BrainRequest
) -> BrainAnswer:
    """A provider that takes OpenAI's chat format: no search of its own, Tavily if given.

    With a Tavily key it gets `tavily_search` as a function, run here, so DeepSeek,
    Groq, Mistral or OpenRouter can take a piece that needs current facts instead of
    answering it from memory, sounding just as sure.
    """
    import openai

    name = PROVIDER_NAMES[provider]
    client = openai.AsyncOpenAI(api_key=api_key, base_url=COMPATIBLE_URLS[provider], timeout=600.0)
    messages: list[Any] = [
        {"role": "system", "content": request.system},
        {"role": "user", "content": request.task},
    ]
    tools: Any = [TAVILY_CHAT_FUNCTION] if request.tavily_key else openai.omit
    cost = 0.0
    searches = 0
    response: Any = None
    try:
        for _ in range(MAX_TOOL_ROUNDS):
            response = await client.chat.completions.create(
                model=model, messages=messages, tools=tools
            )
            usage = response.usage
            if usage is not None:
                cost += token_cost(provider, model, usage.prompt_tokens, usage.completion_tokens)
            message = response.choices[0].message if response.choices else None
            calls = list(getattr(message, "tool_calls", None) or [])
            if message is None or not calls or not request.tavily_key:
                break
            messages.append(
                {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments,
                            },
                        }
                        for call in calls
                    ],
                }
            )
            for call in calls:
                try:
                    query = json.loads(call.function.arguments).get("query", "")
                except (ValueError, AttributeError):
                    query = ""
                searches += 1
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": await _tavily(request.tavily_key, str(query)),
                    }
                )
    except openai.AuthenticationError:
        return _failure(model_id, model, f"La clave de {name} no es válida.", provider_down=True)
    except openai.RateLimitError as e:
        if is_out_of_credit(e):
            return _spent(model_id, model, name)
        return _failure(
            model_id, model, f"{name} está limitando las peticiones ahora mismo.", rate_limited=True
        )
    except openai.APIError as e:
        logger.warning("%s %s failed: %s", name, model, e)
        if is_out_of_credit(e):
            return _spent(model_id, model, name)
        return _failure(
            model_id, model, f"{name} devolvió un error.", provider_down=_openai_down(e)
        )
    choices = getattr(response, "choices", None) or []
    text = (choices[0].message.content or "").strip() if choices else ""
    return BrainAnswer(
        text=text or "Sin contenido.",
        model_id=model_id,
        model=model,
        cost_usd=cost,
        searches=searches,
        ok=bool(text),
    )
