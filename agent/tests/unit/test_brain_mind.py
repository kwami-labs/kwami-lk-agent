"""The mind: several jobs per model, a brief for each, and Claude on the user's account."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import respx
from cryptography.fernet import Fernet

from src.adapters.supabase import SupabaseClient
from src.brain import account as account_module
from src.brain import bridge as bridge_module
from src.brain import providers as providers_module
from src.brain.account import account_login, read_login, sign_in
from src.brain.bridge import BrainTask, Bridge
from src.brain.config import BrainConfig, BrainModel, default_brain, parse_brain
from src.brain.executor import ExecutorResult
from src.brain.jobs import BrainJob, JobStore
from src.brain.ledger import Ledger
from src.brain.planner import plan_from_text
from src.brain.providers import BrainAnswer, BrainRequest, run_compatible, run_xai
from src.brain.router import (
    ACCOUNT_MARK,
    director_of,
    model_available,
    pick,
    provider_available,
    role_for,
    should_convene,
    usable,
)
from src.brain.user_keys import load_user_keys, read_user_keys
from src.brain.worker import THINK_SLOTS, Worker
from src.domain import KwamiConfig
from src.domain.prompt import BRIDGE_GUIDANCE, RELAY_GUIDANCE, build_system_prompt
from src.settings import Settings

USER = "11111111-1111-1111-1111-111111111111"
KWAMI = "22222222-2222-2222-2222-222222222222"
OPUS = BrainModel("opus", "anthropic", "claude-opus-5-5", "expert", "Opus")


# -- config ----------------------------------------------------------------------


def test_a_model_holds_several_jobs_and_a_brief() -> None:
    config = parse_brain(
        {
            "director": "grok",
            "relay": "work_only",
            "instructions": "  Sé breve.  ",
            "models": [
                {
                    "id": "grok",
                    "provider": "xai",
                    "model": "grok-4.7",
                    "role": "search",
                    "roles": ["search", "x_search", "expert", "code", 7],
                    "access": "account",
                    "instructions": " Mira X primero. ",
                }
            ],
        }
    )
    grok = config.models[0]
    assert grok.roles == ["search", "x_search", "expert"]  # no provider-less code, no junk
    assert grok.role == "search"
    assert grok.has_role("x_search") and not grok.has_role("fast")
    assert grok.instructions == "Mira X primero."
    assert (config.director, config.relay, config.instructions) == (
        "grok",
        "work_only",
        "Sé breve.",
    )


def test_a_saved_model_with_only_the_old_role_still_loads() -> None:
    model = parse_brain(
        {"models": [{"provider": "openai", "model": "gpt-5.2", "role": "standard"}]}
    ).models[0]
    assert (model.roles, model.access, model.instructions) == (["standard"], "auto", "")


def test_a_job_the_provider_cannot_do_is_replaced_by_one_it_can() -> None:
    model = parse_brain(
        {"models": [{"provider": "groq", "model": "llama", "role": "search"}]}
    ).models[0]
    assert model.roles == ["fast"]


def test_a_model_with_neither_role_nor_roles_is_dropped() -> None:
    assert parse_brain({"models": [{"provider": "groq", "model": "llama"}]}).models == []


def test_a_brief_is_capped() -> None:
    config = parse_brain(
        {
            "instructions": "x" * 5000,
            "models": [
                {"provider": "openai", "model": "m", "role": "fast", "instructions": "y" * 5000}
            ],
        }
    )
    assert len(config.instructions) == len(config.models[0].instructions) == 2000


# -- router ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("access", "keys", "expected"),
    [
        ("auto", {ACCOUNT_MARK: "1"}, True),
        ("auto", {"ANTHROPIC_API_KEY": "k"}, True),
        ("auto", {}, False),
        ("account", {"ANTHROPIC_API_KEY": "k"}, False),
        ("account", {ACCOUNT_MARK: "1"}, True),
        ("api", {ACCOUNT_MARK: "1"}, False),
        ("api", {"ANTHROPIC_API_KEY": "k"}, True),
    ],
)
def test_how_a_claude_model_may_be_reached(access: str, keys: dict, expected: bool) -> None:
    model = BrainModel("c", "anthropic", "m", "fast", access=access)  # type: ignore[arg-type]
    assert model_available(model, keys) is expected


def test_the_account_counts_for_claude_only() -> None:
    assert provider_available("anthropic", {ACCOUNT_MARK: "1"})
    assert not provider_available("openai", {ACCOUNT_MARK: "1"})
    assert model_available(BrainModel("g", "google", "m", "fast"), {"GOOGLE_API_KEY": "k"})


def test_only_a_model_with_the_job_reads_x() -> None:
    config = BrainConfig(
        models=[
            BrainModel("opus", "anthropic", "o", "expert"),
            BrainModel("grok", "xai", "g", "expert", roles=["expert", "x_search"]),
        ]
    )
    keys = {"ANTHROPIC_API_KEY": "a", "XAI_API_KEY": "x"}
    assert role_for("x_search", "hard") == "x_search"
    assert pick(config, keys, "x_search", "normal").id == "grok"  # type: ignore[union-attr]
    assert pick(config, {"ANTHROPIC_API_KEY": "a"}, "x_search", "normal") is None


def test_manual_routing_does_not_send_x_to_the_default_model() -> None:
    config = BrainConfig(
        routing="manual",
        default_model="opus",
        models=[
            BrainModel("opus", "anthropic", "o", "expert"),
            BrainModel("grok", "xai", "g", "x_search"),
        ],
    )
    keys = {"ANTHROPIC_API_KEY": "a", "XAI_API_KEY": "x"}
    assert pick(config, keys, "x_search", "normal").id == "grok"  # type: ignore[union-attr]
    assert pick(config, keys, "question", "normal").id == "opus"  # type: ignore[union-attr]


def test_research_avoids_models_with_no_web() -> None:
    config = BrainConfig(
        models=[
            BrainModel("groq", "groq", "l", "standard"),
            BrainModel("opus", "anthropic", "o", "expert"),
        ]
    )
    keys = {"GROQ_API_KEY": "g", "ANTHROPIC_API_KEY": "a"}
    assert pick(config, keys, "research", "normal").id == "opus"  # type: ignore[union-attr]
    # Rather than nothing, when it is all there is.
    assert pick(config, {"GROQ_API_KEY": "g"}, "research", "normal").id == "groq"  # type: ignore[union-attr]


def test_the_director_is_the_users_choice_when_it_can_run() -> None:
    config = default_brain()
    config.director = "claude-opus"
    keys = {"ANTHROPIC_API_KEY": "a"}
    assert director_of(config, keys).id == "claude-opus"  # type: ignore[union-attr]
    config.director = "claude-sonnet"
    assert director_of(config, keys).id == "claude-sonnet"  # type: ignore[union-attr]
    # Otherwise the expert directs: Opus, not the everyday model.
    # Otherwise the router's pick for normal analysis, which is Opus's now.
    config.director = "claude-code"  # it writes code, it does not plan
    assert director_of(config, keys).id == "claude-opus"  # type: ignore[union-attr]
    config.director = "nobody"
    assert director_of(config, keys).id == "claude-opus"  # type: ignore[union-attr]
    assert director_of(config, {}) is None


def test_plan_from_text_reads_through_a_fence() -> None:
    text = (
        'Plan:\n```json\n{"split": true, "steps": ['
        '{"id": "a", "goal": "uno", "difficulty": "simple", "web": false, "after": []},'
        '{"id": "b", "goal": "dos", "difficulty": "hard", "web": true, "after": ["a"]}]}\n```'
    )
    assert [s.id for s in plan_from_text(text).steps] == ["a", "b"]
    assert plan_from_text("no hay plan").steps == []
    assert plan_from_text("{no es json}").steps == []


# -- the voice's prompt ------------------------------------------------------------


def test_the_voice_passes_everything_on_only_when_asked() -> None:
    soul = KwamiConfig().soul
    relaying = build_system_prompt(soul, relay_all=True)
    assert RELAY_GUIDANCE in relaying
    # Replaced, not added to: the other guidance tells it to answer a capital itself.
    assert BRIDGE_GUIDANCE not in relaying
    assert "only makes the user wait" not in relaying
    assert BRIDGE_GUIDANCE in build_system_prompt(soul)
    # Seen on a real call: with results delivered as one-off instructions, the voice took
    # its own right answers for guesses and apologised for them.
    assert "Never apologise for an earlier answer" in BRIDGE_GUIDANCE
    assert "Never apologise for an earlier answer" in RELAY_GUIDANCE
    # With no delegate_task there is nothing to pass it on with.
    withheld = build_system_prompt(soul, unavailable_tools={"delegate_task"}, relay_all=True)
    assert RELAY_GUIDANCE not in withheld


# -- the bridge --------------------------------------------------------------------


class FakeJobs:
    """Answers a thought the way the PC's worker would."""

    def __init__(self, status: str = "done", result: str = "Pensado.") -> None:
        self.status = status
        self.result = result
        self.enqueued: list[BrainJob] = []
        self.cancelled: list[str] = []
        self.delivered: list[str] = []
        self.online = True
        self.ready = True
        self.accept = True
        #: What the PC says is left of its plan (`plan.py`).
        self.plan: dict[str, Any] | None = None

    async def runner_online(self, user_id: str) -> bool:
        return self.online

    async def account_ready(self, user_id: str) -> bool:
        return self.ready

    async def account_state(self, user_id: str) -> tuple[bool, dict[str, Any] | None]:
        return self.ready, self.plan

    async def enqueue(self, job: BrainJob) -> bool:
        job.id = job.id or "j1"
        self.enqueued.append(job)
        return self.accept

    async def get(self, job_id: str) -> BrainJob | None:
        job = self.enqueued[-1]
        job.status = self.status
        job.result = self.result
        return job

    async def mark_delivered(self, job_id: str) -> bool:
        self.delivered.append(job_id)
        return True

    async def request_cancel(self, job_id: str) -> bool:
        self.cancelled.append(job_id)
        return True


def _bridge(tmp_path: Path, keys: dict[str, str] | None = None, jobs: Any = None) -> Bridge:
    bridge = Bridge(
        keys=keys if keys is not None else {},
        ledger=Ledger(tmp_path),
        settings=Settings(executor_mode="local"),
    )
    bridge.jobs = jobs
    bridge.user_id, bridge.kwami_id = USER, KWAMI
    return bridge


@pytest.fixture(autouse=True)
def fast_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bridge_module, "THINK_POLL_SECONDS", 0.0)
    monkeypatch.setattr(bridge_module, "THINK_POLL_FAST_SECONDS", 0.0)


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> list[BrainRequest]:
    seen: list[BrainRequest] = []

    async def run(key: str, model_id: str, model: str, request: BrainRequest) -> BrainAnswer:
        seen.append(request)
        return BrainAnswer("Por la API.", model_id, model, cost_usd=0.5)

    monkeypatch.setattr(bridge_module, "run_anthropic", run)
    return seen


async def test_claude_thinks_on_the_account_and_costs_nothing(
    tmp_path: Path, api: list[BrainRequest]
) -> None:
    jobs = FakeJobs()
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"}, jobs)
    await bridge._refresh_account(force=True)

    answer = await bridge._ask(OPUS, BrainRequest("¿Y esto?", "Sistema", native_search=False))

    assert answer.text == "Pensado." and answer.via_account and answer.cost_usd == 0
    assert api == []  # the key was not touched
    job = jobs.enqueued[0]
    assert (job.mode, job.model, job.user_id) == ("think", "claude-opus-5-5", USER)
    assert "Sistema" in job.task and "¿Y esto?" in job.task
    assert jobs.delivered == [job.id]
    assert bridge.ledger.month_spend()["usd"] == 0


async def test_research_on_the_account_may_use_the_web(tmp_path: Path) -> None:
    jobs = FakeJobs()
    bridge = _bridge(tmp_path, {}, jobs)
    await bridge._refresh_account(force=True)
    await bridge._ask(OPUS, BrainRequest("Noticias", "S", native_search=True))
    assert jobs.enqueued[0].mode == "research"


async def test_on_auto_a_failed_account_falls_to_the_key(
    tmp_path: Path, api: list[BrainRequest]
) -> None:
    jobs = FakeJobs(status="failed", result="Límite de uso")
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"}, jobs)
    await bridge._refresh_account(force=True)
    answer = await bridge._ask(OPUS, BrainRequest("T", "S"))
    assert answer.text == "Por la API." and not answer.via_account
    assert bridge.ledger.month_spend()["usd"] == pytest.approx(0.5)


async def test_account_only_never_touches_the_key(tmp_path: Path, api: list[BrainRequest]) -> None:
    jobs = FakeJobs(status="failed", result="Límite de uso")
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"}, jobs)
    await bridge._refresh_account(force=True)
    model = BrainModel("o", "anthropic", "m", "expert", access="account")

    answer = await bridge._ask(model, BrainRequest("T", "S"))
    assert answer.text == "Límite de uso" and not answer.ok and api == []

    jobs.online = False
    await bridge._refresh_account(force=True)
    answer = await bridge._ask(model, BrainRequest("T", "S"))
    assert not answer.ok and "no está en marcha" in answer.text and api == []
    assert "solo la cuenta" in answer.text


async def test_api_only_never_touches_the_account(tmp_path: Path, api: list[BrainRequest]) -> None:
    jobs = FakeJobs()
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"}, jobs)
    await bridge._refresh_account(force=True)
    model = BrainModel("o", "anthropic", "m", "expert", access="api")
    answer = await bridge._ask(model, BrainRequest("T", "S"))
    assert answer.text == "Por la API." and jobs.enqueued == []


async def test_a_full_queue_gives_up_and_withdraws_the_thought(
    tmp_path: Path, api: list[BrainRequest], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bridge_module, "THINK_QUEUE_PATIENCE_SECONDS", 0.0)
    jobs = FakeJobs(status="queued")
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"}, jobs)
    await bridge._refresh_account(force=True)
    answer = await bridge._ask(OPUS, BrainRequest("T", "S"))
    assert answer.text == "Por la API." and jobs.cancelled == [jobs.enqueued[0].id]


async def test_a_queue_that_will_not_take_it_goes_to_the_key(
    tmp_path: Path, api: list[BrainRequest]
) -> None:
    jobs = FakeJobs()
    jobs.accept = False  # no migration 024 yet
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"}, jobs)
    await bridge._refresh_account(force=True)
    assert (await bridge._ask(OPUS, BrainRequest("T", "S"))).text == "Por la API."


async def test_a_pc_that_goes_away_mid_thought_is_noticed(
    tmp_path: Path, api: list[BrainRequest], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bridge_module, "THINK_PC_CHECK_SECONDS", 0.0)
    jobs = FakeJobs(status="running")
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"}, jobs)
    await bridge._refresh_account(force=True)
    jobs.online = False
    answer = await asyncio.wait_for(bridge._ask(OPUS, BrainRequest("T", "S")), 2)
    assert answer.text == "Por la API." and jobs.cancelled == [jobs.enqueued[0].id]


async def test_a_cancelled_task_withdraws_its_thought(tmp_path: Path) -> None:
    jobs = FakeJobs(status="running")
    bridge = _bridge(tmp_path, {}, jobs)
    await bridge._refresh_account(force=True)
    running = asyncio.create_task(bridge._ask(OPUS, BrainRequest("T", "S")))
    await asyncio.sleep(0.01)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    await asyncio.sleep(0)
    assert jobs.cancelled


async def test_without_a_login_on_the_pc_there_is_no_account(tmp_path: Path) -> None:
    jobs = FakeJobs()
    jobs.ready = False
    bridge = _bridge(tmp_path, {}, jobs)
    await bridge._refresh_account(force=True)
    assert bridge.pc_online and not bridge.status()["account"]["loggedIn"]
    assert usable(default_brain(), bridge._keys) == []


async def test_a_phone_caller_never_reaches_the_account(tmp_path: Path) -> None:
    jobs = FakeJobs()
    bridge = _bridge(tmp_path, {}, jobs)
    bridge.user_id = ""
    await bridge._refresh_account(force=True)
    assert ACCOUNT_MARK not in bridge._keys


async def test_the_account_check_is_not_repeated_within_its_window(tmp_path: Path) -> None:
    jobs = FakeJobs()
    bridge = _bridge(tmp_path, {}, jobs)
    await bridge._refresh_account()
    jobs.ready = False
    await bridge._refresh_account()
    assert ACCOUNT_MARK in bridge._keys
    await bridge._refresh_account(force=True)
    assert ACCOUNT_MARK not in bridge._keys


async def test_every_worker_gets_the_users_briefs(tmp_path: Path, api: list[BrainRequest]) -> None:
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"})
    bridge.config.instructions = "Siempre en euros."
    model = BrainModel("o", "anthropic", "m", "expert", instructions="Sé escéptico.")
    await bridge._ask(model, BrainRequest("T", "S"))
    assert "Siempre en euros." in api[0].system and "Sé escéptico." in api[0].system
    assert api[0].system.startswith("S")


async def test_grok_and_the_chat_providers_are_reached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    async def xai(key: str, model_id: str, model: str, request: BrainRequest) -> BrainAnswer:
        calls.append(f"xai:{key}")
        return BrainAnswer("x", model_id, model)

    async def chat(
        provider: str, key: str, model_id: str, model: str, request: BrainRequest
    ) -> BrainAnswer:
        calls.append(f"{provider}:{key}")
        return BrainAnswer("y", model_id, model)

    monkeypatch.setattr(bridge_module, "run_xai", xai)
    monkeypatch.setattr(bridge_module, "run_compatible", chat)
    bridge = _bridge(tmp_path, {"XAI_API_KEY": "kx", "GROQ_API_KEY": "kg"})
    await bridge._ask(BrainModel("g", "xai", "m", "x_search"), BrainRequest("T", "S"))
    await bridge._ask(BrainModel("l", "groq", "m", "fast"), BrainRequest("T", "S"))
    assert calls == ["xai:kx", "groq:kg"]


async def test_asking_x_with_no_model_for_it_says_what_is_missing(tmp_path: Path) -> None:
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"})
    started = bridge.start(task="q", title="t", kind="x_search", difficulty="normal")
    assert isinstance(started, str) and "Grok" in started


async def test_a_task_on_x_goes_to_grok_whole_and_with_its_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[BrainRequest] = []

    async def xai(key: str, model_id: str, model: str, request: BrainRequest) -> BrainAnswer:
        seen.append(request)
        return BrainAnswer("En X dicen", model_id, model)

    async def no_plan(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a task on X is not split")

    monkeypatch.setattr(bridge_module, "run_xai", xai)
    monkeypatch.setattr(bridge_module, "plan_task", no_plan)
    bridge = Bridge(
        keys={"ANTHROPIC_API_KEY": "a", "XAI_API_KEY": "x"},
        tavily_key="t",
        ledger=Ledger(tmp_path),
        settings=Settings(executor_mode="local"),
    )
    bridge.config = default_brain()
    bridge.config.search = "tavily"  # it must not take the search away from Grok
    bridge.config.models.append(BrainModel("grok", "xai", "grok-4.7", "x_search"))

    task = bridge.start(
        task="¿Qué se dice?",
        title="X",
        kind="x_search",
        difficulty="hard",
        important=True,
        long_running=True,
        model="opus",
    )
    assert not isinstance(task, str) and task.council is False
    assert task.handle is not None
    await task.handle

    assert task.result == "En X dicen"
    assert seen[0].native_search is True and seen[0].tavily_key == ""


def test_only_a_model_that_reads_x_may_be_named_for_it() -> None:
    config = BrainConfig(
        models=[
            BrainModel("opus", "anthropic", "o", "expert"),
            BrainModel("grok", "xai", "g", "x_search"),
        ]
    )
    keys = {"ANTHROPIC_API_KEY": "a", "XAI_API_KEY": "x"}
    assert pick(config, keys, "x_search", "normal", prefer="opus").id == "grok"  # type: ignore[union-attr]
    assert should_convene(config, "x_search", True, True) is False


def test_a_payload_that_is_not_text_is_dropped_not_raised() -> None:
    config = parse_brain(
        {
            "models": [
                {"provider": ["x"], "model": "m", "role": "fast"},
                {"provider": "openai", "model": "m", "role": ["fast"]},
                {"provider": "openai", "model": "n", "role": {}, "roles": [["fast"], "expert"]},
            ]
        }
    )
    assert [m.model for m in config.models] == ["n"]
    assert config.models[0].roles == ["expert"]


async def test_a_director_that_is_not_claude_plans_in_plain_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def gemini(key: str, model_id: str, model: str, request: BrainRequest) -> BrainAnswer:
        assert "JSON" in request.system and request.native_search is False
        text = '{"split": false, "steps": [{"id": "a", "goal": "g", "difficulty": "hard", "web": false, "after": []}]}'
        return BrainAnswer(text, model_id, model, cost_usd=0.01)

    monkeypatch.setattr(bridge_module, "run_gemini", gemini)
    bridge = _bridge(tmp_path, {"GOOGLE_API_KEY": "g"})
    plan = await bridge._plan(BrainModel("f", "google", "m", "fast"), "tarea")
    assert plan is not None and plan.steps[0].difficulty == "hard" and plan.cost_usd == 0.01


async def test_a_director_that_failed_gives_no_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def gemini(key: str, model_id: str, model: str, request: BrainRequest) -> BrainAnswer:
        return BrainAnswer("mal", model_id, model, ok=False)

    monkeypatch.setattr(bridge_module, "run_gemini", gemini)
    bridge = _bridge(tmp_path, {"GOOGLE_API_KEY": "g"})
    assert await bridge._plan(BrainModel("f", "google", "m", "fast"), "tarea") is None


async def test_a_claude_director_on_the_key_uses_structured_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def plan(key: str, model: str, task: str, system: str = "", **_: Any) -> Any:
        return SimpleNamespace(cost_usd=0.2, steps=[])

    monkeypatch.setattr(bridge_module, "plan_task", plan)
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"})
    await bridge._plan(OPUS, "tarea")
    assert bridge.ledger.month_spend()["usd"] == pytest.approx(0.2)


async def test_a_users_key_reaches_the_brain_not_the_voice(tmp_path: Path) -> None:
    bridge = _bridge(tmp_path, {})
    bridge._keys["ELEVEN_API_KEY"] = "from-a-user"
    assert bridge.voice_providers()["tts"]["elevenlabs"] is False


# -- the worker's thinking line ------------------------------------------------------


class WorkerJobs:
    def __init__(self) -> None:
        self.queue: list[BrainJob] = []
        self.finished: list[tuple[str, str, str, float]] = []
        self.claims: list[bool] = []
        self.cancel = False
        self.thinking_ready = True

    async def claim(self, user: str, runner: str, thinking: bool = False) -> BrainJob | None:
        self.claims.append(thinking)
        return self.queue.pop(0) if self.queue else None

    async def finish(self, job_id: str, status: str, text: str, cost: float, session: str) -> bool:
        self.finished.append((job_id, status, text, cost))
        return True

    async def update_running(self, job_id: str, progress: str) -> bool:
        return True

    async def get(self, job_id: str) -> Any:
        return SimpleNamespace(cancel_requested=self.cancel)


def _thinking_job(mode: str = "think", waited_for: bool = True) -> BrainJob:
    seen = datetime.now(UTC) - timedelta(seconds=0 if waited_for else 600)
    return BrainJob(
        user_id=USER,
        kwami_id=KWAMI,
        title="t",
        task="Piensa",
        id="j",
        mode=mode,
        watcher_seen_at=seen.isoformat(),
    )


def _worker(jobs: WorkerJobs, run: Any, tmp_path: Path) -> Worker:
    return Worker(jobs, None, "api-key", USER, run=run, folder=tmp_path)  # type: ignore[arg-type]


@pytest.mark.parametrize(("mode", "permissions"), [("think", "think"), ("research", "think_web")])
async def test_a_thought_runs_on_the_login_with_no_hands(
    tmp_path: Path, mode: str, permissions: str
) -> None:
    seen: dict[str, Any] = {}

    async def run(api_key: str, model: str, task: str, config: Any, **kwargs: Any) -> Any:
        seen.update(api_key=api_key, config=config)
        return ExecutorResult("Hecho", 9.0, True)

    jobs = WorkerJobs()
    await _worker(jobs, run, tmp_path).think(_thinking_job(mode))
    assert seen["api_key"] == ""  # the PC's login, whatever key the worker holds
    assert seen["config"].permissions == permissions
    assert jobs.finished == [("j", "done", "Hecho", 0.0)]  # the notional cost is not spend


async def test_a_thought_nobody_waits_for_is_not_thought(tmp_path: Path) -> None:
    async def run(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("it must not run")

    jobs = WorkerJobs()
    await _worker(jobs, run, tmp_path).think(_thinking_job(waited_for=False))
    assert jobs.finished == [("j", "cancelled", "Caducada.", 0.0)]


async def test_a_thought_that_crashes_is_recorded_failed(tmp_path: Path) -> None:
    async def run(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("boom")

    jobs = WorkerJobs()
    await _worker(jobs, run, tmp_path).think(_thinking_job())
    assert jobs.finished[0][1] == "failed" and "boom" in jobs.finished[0][2]


async def test_a_thought_can_be_cancelled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.brain.worker.RUNNING_POLL_SECONDS", 0.0)

    async def run(*args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(30)

    jobs = WorkerJobs()
    jobs.cancel = True
    await _worker(jobs, run, tmp_path).think(_thinking_job())
    assert jobs.finished == [("j", "cancelled", "Cancelada.", 0.0)]


async def test_the_thinking_line_takes_only_thoughts_and_only_so_many(tmp_path: Path) -> None:
    release = asyncio.Event()

    async def run(*args: Any, **kwargs: Any) -> Any:
        await release.wait()
        return ExecutorResult("Hecho", 0.0, True)

    jobs = WorkerJobs()
    jobs.queue = [_thinking_job() for _ in range(THINK_SLOTS + 1)]
    worker = _worker(jobs, run, tmp_path)
    for _ in range(THINK_SLOTS):
        assert await worker.think_tick() is True
    assert await worker.think_tick() is False  # full: nothing more is claimed
    assert jobs.claims == [True] * THINK_SLOTS
    release.set()
    await asyncio.gather(*worker._thinking)
    assert len(jobs.finished) == THINK_SLOTS


async def test_before_the_migration_the_thinking_line_claims_nothing(tmp_path: Path) -> None:
    jobs = WorkerJobs()
    jobs.thinking_ready = False
    assert await _worker(jobs, None, tmp_path).think_tick() is False
    assert jobs.claims == []


async def test_the_login_is_checked_now_and_then(tmp_path: Path) -> None:
    calls = 0

    async def check() -> bool:
        nonlocal calls
        calls += 1
        return calls == 1

    worker = Worker(WorkerJobs(), None, "", USER, folder=tmp_path, check_login=check)  # type: ignore[arg-type]
    await worker._note_login()
    await worker._note_login()
    assert calls == 1 and worker.claude_login is True


# -- the job store -----------------------------------------------------------------


@pytest.fixture
def store() -> JobStore:
    return JobStore(SupabaseClient("https://db.test", "secret"))


@respx.mock
async def test_only_a_thought_names_its_mode(store: JobStore) -> None:
    route = respx.post("https://db.test/rest/v1/brain_jobs").mock(return_value=httpx.Response(201))
    await store.enqueue(BrainJob(USER, KWAMI, "t", "x"))
    await store.enqueue(BrainJob(USER, KWAMI, "t", "x", mode="think"))
    bodies = [call.request.content for call in route.calls]
    assert b'"mode"' not in bodies[0] and b'"mode": "think"' in bodies[1].replace(b'":"', b'": "')


@respx.mock
async def test_a_heartbeat_survives_a_database_without_the_login_column(store: JobStore) -> None:
    route = respx.post("https://db.test/rest/v1/brain_runners").mock(
        side_effect=[httpx.Response(400), httpx.Response(400), httpx.Response(201)]
    )
    assert await store.beat(USER, "r", "host", True) is True
    assert store.thinking_ready is False
    assert b"claude_plan" in route.calls[0].request.content
    assert b"claude_plan" not in route.calls[1].request.content
    assert b"claude_login" in route.calls[1].request.content
    assert b"claude_login" not in route.calls[2].request.content


@respx.mock
async def test_the_thinking_claim_asks_for_thoughts(store: JobStore) -> None:
    route = respx.post("https://db.test/rest/v1/rpc/brain_claim_job").mock(
        return_value=httpx.Response(200, json=[{"id": "j", "user_id": USER, "mode": "think"}])
    )
    work = await store.claim(USER, "r")
    await store.claim(USER, "r", thinking=True)
    assert work is not None and work.mode == "think"
    assert b"p_thinking" not in route.calls[0].request.content
    assert b"p_thinking" in route.calls[1].request.content


@respx.mock
async def test_carrying_on_means_the_last_work_not_the_last_thought(store: JobStore) -> None:
    route = respx.get("https://db.test/rest/v1/brain_jobs").mock(
        return_value=httpx.Response(200, json=[{"thread_id": "t9"}])
    )
    assert await store.last_thread(KWAMI) == "t9"
    assert route.calls[0].request.url.params["mode"] == "eq.work"


@respx.mock
async def test_account_ready_needs_a_fresh_login(store: JobStore) -> None:
    route = respx.get("https://db.test/rest/v1/brain_runners").mock(
        side_effect=[httpx.Response(200, json=[{"runner_id": "r"}]), httpx.Response(400)]
    )
    assert await store.account_ready(USER) is True
    assert route.calls[0].request.url.params["claude_login"] == "is.true"
    assert await store.account_ready(USER) is False  # no such column yet


# -- the login ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"loggedIn": true, "authMethod": "claude.ai", "email": "x"}', True),
        ('{"loggedIn": true, "authMethod": "apiKey"}', False),
        ('{"loggedIn": false}', False),
        ("[]", False),
        ("no es json", False),
    ],
)
def test_only_a_claude_account_counts(raw: str, expected: bool) -> None:
    assert read_login(raw) is expected


class FakeProcess:
    def __init__(self, stdout: bytes, hang: bool = False) -> None:
        self.stdout = stdout
        self.hang = hang
        self.killed = False
        self.returncode: int | None = None

    async def communicate(self) -> tuple[bytes, bytes]:
        if self.hang:
            await asyncio.sleep(30)
        self.returncode = 0
        return self.stdout, b""

    def kill(self) -> None:
        self.killed = True

    async def wait(self) -> int:
        return 0


async def test_account_login_asks_the_binary_without_the_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    seen: dict[str, Any] = {}

    async def spawn(*args: Any, **kwargs: Any) -> FakeProcess:
        seen.update(args=args, env=kwargs["env"])
        return FakeProcess(b'{"loggedIn": true, "authMethod": "claude.ai"}')

    monkeypatch.setattr(account_module, "binary", lambda: "claude")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    assert await account_login() is True
    assert seen["args"] == ("claude", "auth", "status")
    assert "ANTHROPIC_API_KEY" not in seen["env"]


async def test_signing_in_is_claude_codes_own(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[Any, ...]] = []

    async def spawn(*args: Any, **kwargs: Any) -> FakeProcess:
        seen.append(args)
        return FakeProcess(b"")

    monkeypatch.setattr(account_module, "binary", lambda: "claude")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    assert await sign_in() == 0
    assert seen == [("claude", "auth", "login")]
    monkeypatch.setattr(account_module, "binary", lambda: None)
    assert await sign_in() == 2


async def test_account_login_with_no_binary_is_no(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(account_module, "binary", lambda: None)
    assert await account_login() is False


async def test_account_login_that_cannot_start_is_no(monkeypatch: pytest.MonkeyPatch) -> None:
    async def spawn(*args: Any, **kwargs: Any) -> Any:
        raise OSError("nope")

    monkeypatch.setattr(account_module, "binary", lambda: "claude")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    assert await account_login() is False


async def test_account_login_that_hangs_is_no(monkeypatch: pytest.MonkeyPatch) -> None:
    process = FakeProcess(b"", hang=True)

    async def spawn(*args: Any, **kwargs: Any) -> FakeProcess:
        return process

    monkeypatch.setattr(account_module, "binary", lambda: "claude")
    monkeypatch.setattr(account_module, "STATUS_TIMEOUT_SECONDS", 0.0)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    assert await account_login() is False and process.killed


def test_the_binary_is_the_one_the_sdk_ships(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import claude_agent_sdk

    bundled = tmp_path / "_bundled"
    bundled.mkdir()
    monkeypatch.setattr(claude_agent_sdk, "__file__", str(tmp_path / "__init__.py"))
    monkeypatch.setattr(account_module.shutil, "which", lambda name: "/on/path/claude")
    assert account_module.binary() == "/on/path/claude"
    (bundled / "claude").write_text("")
    assert account_module.binary() == str(bundled / "claude")


# -- users' keys -------------------------------------------------------------------


class KeyStore:
    def __init__(self, rows: list[dict[str, str]] | None) -> None:
        self.rows = rows

    async def select(self, table: str, params: dict[str, str], *, what: str = "") -> Any:
        assert params["user_id"] == f"eq.{USER}"
        return self.rows


async def test_a_users_keys_are_opened_with_the_secret() -> None:
    secret = Fernet.generate_key().decode()
    box = Fernet(secret.encode())
    rows = [
        {"provider": "xai", "encrypted_key": box.encrypt(b"xai-key").decode()},
        {"provider": "unknown", "encrypted_key": "whatever"},
        {"provider": "local", "encrypted_key": box.encrypt(b"no").decode()},
        {"provider": "openai", "encrypted_key": "not-a-token"},
    ]
    keys = await load_user_keys(KeyStore(rows), USER, secret)  # type: ignore[arg-type]
    assert keys == {"XAI_API_KEY": "xai-key"}


async def test_with_no_secret_or_a_bad_one_no_keys_are_read() -> None:
    assert await load_user_keys(KeyStore(None), USER, "") == {}  # type: ignore[arg-type]
    assert await load_user_keys(KeyStore(None), USER, "short") == {}  # type: ignore[arg-type]
    good = Fernet.generate_key().decode()
    assert await load_user_keys(KeyStore(None), USER, good) == {}  # type: ignore[arg-type]


async def test_knowing_the_user_brings_in_their_keys_and_their_pc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def load(store: Any, user_id: str, secret: str, *_: Any) -> dict[str, str]:
        return {"XAI_API_KEY": f"for-{user_id}"}

    monkeypatch.setattr(bridge_module, "load_user_keys", load)
    jobs = FakeJobs()
    bridge = _bridge(tmp_path, {}, jobs)
    bridge._keys_store = object()  # type: ignore[assignment]
    await bridge._on_user_known()
    assert bridge._keys["XAI_API_KEY"] == f"for-{USER}" and ACCOUNT_MARK in bridge._keys


async def test_someone_who_joins_later_does_not_get_the_first_persons_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def load(store: Any, user_id: str, secret: str, *_: Any) -> dict[str, str]:
        return {"XAI_API_KEY": f"for-{user_id}"}

    monkeypatch.setattr(bridge_module, "load_user_keys", load)
    bridge = _bridge(tmp_path, {"GOOGLE_API_KEY": "ours"}, FakeJobs())
    bridge._keys_store = object()  # type: ignore[assignment]
    await bridge._on_user_known()
    assert bridge._keys["XAI_API_KEY"] == f"for-{USER}"

    bridge.user_id = "22222222-2222-2222-2222-222222222222"
    await bridge._on_user_known()

    assert "XAI_API_KEY" not in bridge._keys
    assert bridge._keys["GOOGLE_API_KEY"] == "ours"
    assert bridge.voice_keys == {}


async def test_keys_that_arrive_after_someone_else_joined_are_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bridge = _bridge(tmp_path, {}, FakeJobs())
    bridge._keys_store = object()  # type: ignore[assignment]

    async def load(store: Any, user_id: str, secret: str, *_: Any) -> dict[str, str]:
        bridge.user_id = "22222222-2222-2222-2222-222222222222"
        return {"XAI_API_KEY": f"for-{user_id}"}

    monkeypatch.setattr(bridge_module, "load_user_keys", load)
    await bridge._on_user_known()

    assert "XAI_API_KEY" not in bridge._keys and bridge.voice_keys == {}


# -- the new providers ---------------------------------------------------------------


class FakeOpenAI:
    def __init__(self, **kwargs: Any) -> None:
        FakeOpenAI.kwargs = kwargs
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat))
        self.responses = SimpleNamespace(create=self._responses)

    kwargs: dict[str, Any] = {}
    sent: dict[str, Any] = {}
    error: Exception | None = None

    async def _chat(self, **kwargs: Any) -> Any:
        FakeOpenAI.sent = kwargs
        if FakeOpenAI.error:
            raise FakeOpenAI.error
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=1000),
            choices=[SimpleNamespace(message=SimpleNamespace(content=" Hola "))],
        )

    async def _responses(self, **kwargs: Any) -> Any:
        FakeOpenAI.sent = kwargs
        return SimpleNamespace(
            usage=SimpleNamespace(input_tokens=1000, output_tokens=1000),
            output=[SimpleNamespace(type="x_search_call")],
            output_text="En X dicen",
        )


@pytest.fixture
def fake_openai(monkeypatch: pytest.MonkeyPatch) -> type[FakeOpenAI]:
    import openai

    monkeypatch.setattr(openai, "AsyncOpenAI", FakeOpenAI)
    FakeOpenAI.error = None
    return FakeOpenAI


async def test_grok_is_called_at_xai_with_x_search(fake_openai: type[FakeOpenAI]) -> None:
    answer = await run_xai("k", "g", "grok-4.7", BrainRequest("T", "S"))
    assert fake_openai.kwargs["base_url"] == providers_module.XAI_URL
    assert {"type": "x_search"} in fake_openai.sent["tools"]
    assert answer.text == "En X dicen" and answer.searches == 1 and answer.cost_usd > 0


async def test_a_chat_provider_is_called_at_its_address(fake_openai: type[FakeOpenAI]) -> None:
    answer = await run_compatible("groq", "k", "l", "llama", BrainRequest("T", "S"))
    assert fake_openai.kwargs["base_url"] == providers_module.COMPATIBLE_URLS["groq"]
    assert fake_openai.sent["messages"][0] == {"role": "system", "content": "S"}
    assert answer.text == "Hola" and answer.cost_usd > 0 and answer.ok


@pytest.mark.parametrize(
    ("error", "expected", "limited"),
    [("AuthenticationError", "no es válida", False), ("RateLimitError", "limitando", True)],
)
async def test_a_chat_provider_that_refuses_says_so(
    fake_openai: type[FakeOpenAI], error: str, expected: str, limited: bool
) -> None:
    import openai

    response = httpx.Response(401, request=httpx.Request("POST", "https://x.test"))
    fake_openai.error = getattr(openai, error)("no", response=response, body=None)
    answer = await run_compatible("mistral", "k", "l", "m", BrainRequest("T", "S"))
    assert expected in answer.text and "Mistral" in answer.text
    assert not answer.ok and answer.rate_limited is limited


@pytest.mark.parametrize(("error", "status"), [("RateLimitError", 429), ("APIStatusError", 402)])
async def test_a_chat_provider_with_no_money_says_so(
    fake_openai: type[FakeOpenAI], error: str, status: int
) -> None:
    import openai

    response = httpx.Response(status, request=httpx.Request("POST", "https://x.test"))
    fake_openai.error = getattr(openai, error)("insufficient_quota", response=response, body=None)
    answer = await run_compatible("mistral", "k", "l", "m", BrainRequest("T", "S"))
    assert answer.out_of_credit and "Mistral no tiene saldo" in answer.text


async def test_a_chat_provider_that_breaks_says_so(fake_openai: type[FakeOpenAI]) -> None:
    import openai

    fake_openai.error = openai.APIError("no", httpx.Request("POST", "https://x.test"), body=None)
    answer = await run_compatible("deepseek", "k", "l", "m", BrainRequest("T", "S"))
    assert "DeepSeek devolvió un error" in answer.text and not answer.ok


async def test_a_chat_provider_with_no_text_is_not_an_answer(
    fake_openai: type[FakeOpenAI], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def empty(self: Any, **kwargs: Any) -> Any:
        return SimpleNamespace(usage=None, choices=[])

    monkeypatch.setattr(FakeOpenAI, "_chat", empty)
    answer = await run_compatible("openrouter", "k", "l", "m", BrainRequest("T", "S"))
    assert not answer.ok and answer.cost_usd == 0


# -- the corners ---------------------------------------------------------------------


def test_without_the_sdk_the_binary_is_the_one_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", None)
    monkeypatch.setattr(account_module.shutil, "which", lambda name: "/on/path/claude")
    assert account_module.binary() == "/on/path/claude"


async def test_a_kwami_that_is_no_uuid_cannot_queue_a_thought(
    tmp_path: Path, api: list[BrainRequest]
) -> None:
    jobs = FakeJobs()
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"}, jobs)
    await bridge._refresh_account(force=True)
    bridge.kwami_id = "not-a-uuid"
    assert (await bridge._ask(OPUS, BrainRequest("T", "S"))).text == "Por la API."
    assert jobs.enqueued == []


async def test_a_blip_reading_the_job_does_not_end_the_wait(tmp_path: Path) -> None:
    jobs = FakeJobs()
    real_get = jobs.get
    calls = 0

    async def get(job_id: str) -> BrainJob | None:
        nonlocal calls
        calls += 1
        return None if calls == 1 else await real_get(job_id)

    jobs.get = get  # type: ignore[method-assign]
    bridge = _bridge(tmp_path, {}, jobs)
    await bridge._refresh_account(force=True)
    assert (await bridge._ask(OPUS, BrainRequest("T", "S"))).text == "Pensado."
    assert calls == 2


async def test_a_thought_that_never_ends_is_given_up_on(
    tmp_path: Path, api: list[BrainRequest], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bridge_module, "THINK_TIMEOUT_SECONDS", 0.0)
    jobs = FakeJobs(status="running")
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"}, jobs)
    await bridge._refresh_account(force=True)
    assert (await bridge._ask(OPUS, BrainRequest("T", "S"))).text == "Por la API."
    assert jobs.cancelled == [jobs.enqueued[0].id]


async def test_the_worker_forgets_a_thought_once_it_ends_and_keeps_going_after_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr("src.brain.worker.THINK_POLL_SECONDS", 0.0)
    monkeypatch.setattr("src.brain.worker.THINK_POLL_FAST_SECONDS", 0.0)

    async def run(*args: Any, **kwargs: Any) -> Any:
        return ExecutorResult("Hecho", 0.0, True)

    jobs = WorkerJobs()
    worker = _worker(jobs, run, tmp_path)
    stop = asyncio.Event()
    calls = 0
    real = worker.think_tick

    async def tick() -> bool:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("down")
        if calls == 2:
            jobs.queue.append(_thinking_job())
        if calls >= 3:
            stop.set()
        return await real()

    worker.think_tick = tick  # type: ignore[method-assign]
    await asyncio.wait_for(worker._think_forever(stop), 2)
    await asyncio.gather(*worker._thinking)
    assert "thinking line's tick failed" in caplog.text
    assert jobs.finished == [("j", "done", "Hecho", 0.0)]
    assert not worker._thinking


async def test_a_thought_that_cannot_be_recorded_is_logged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def run(*args: Any, **kwargs: Any) -> Any:
        return ExecutorResult("Hecho", 0.0, True)

    jobs = WorkerJobs()

    async def finish(*args: Any) -> bool:
        return False

    jobs.finish = finish  # type: ignore[method-assign]
    await _worker(jobs, run, tmp_path).think(_thinking_job())
    assert "could not be recorded" in caplog.text


async def test_a_pc_with_no_login_says_how_to_sign_in(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    async def no() -> bool:
        return False

    worker = Worker(WorkerJobs(), None, "", USER, folder=tmp_path, check_login=no)  # type: ignore[arg-type]
    await worker._note_login()
    assert worker.claude_login is False and "--login" in caplog.text


async def test_the_heartbeat_says_whether_the_pc_is_signed_in(tmp_path: Path) -> None:
    beats: list[tuple[Any, ...]] = []
    stop = asyncio.Event()

    class Beating(WorkerJobs):
        async def beat(self, *args: Any) -> bool:
            beats.append(args)
            stop.set()
            return True

    async def yes() -> bool:
        return True

    worker = Worker(Beating(), None, "", USER, folder=tmp_path, check_login=yes)  # type: ignore[arg-type]
    await asyncio.wait_for(worker._beat_forever(stop), 2)
    assert beats[0][0] == USER and beats[0][3] is True


async def test_a_pc_still_there_keeps_being_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bridge_module, "THINK_PC_CHECK_SECONDS", 0.0)
    jobs = FakeJobs()
    bridge = _bridge(tmp_path, {}, jobs)
    await bridge._refresh_account(force=True)
    assert (await bridge._ask(OPUS, BrainRequest("T", "S"))).text == "Pensado."


async def test_with_no_director_the_task_runs_whole(tmp_path: Path) -> None:
    bridge = _bridge(tmp_path, {})
    bridge.config = BrainConfig(models=[])
    task = BrainTask("t1", "T", "tarea", "analysis", "normal")
    answer = await bridge._staged(task, "")
    assert answer.ok is False


class _History:
    def __init__(self, fails: bool = False) -> None:
        self.messages: list[tuple[str, str]] = []
        self.fails = fails

    def add_message(self, *, role: str, content: str) -> None:
        if self.fails:
            raise RuntimeError("no")
        self.messages.append((role, content))


class _Speaking:
    user_state = "listening"
    agent_state = "listening"

    def __init__(self, agent: Any) -> None:
        self.current_agent = agent
        self.replies: list[str] = []

    def generate_reply(self, *, instructions: str, allow_interruptions: bool = True) -> None:
        self.replies.append(instructions)


async def test_a_delivered_result_stays_in_the_voices_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def now(self: Any) -> bool:
        return True

    monkeypatch.setattr(Bridge, "_wait_for_pause", now)
    history = _History()
    session = _Speaking(SimpleNamespace(_chat_ctx=history))
    bridge = _bridge(tmp_path, {})
    bridge.attach(session, None)
    task = BrainTask("t1", "Capital", "?", "question", "simple", status="done", result="Ulán Bator")
    await bridge._deliver(task)
    assert history.messages[0][0] == "system" and "Ulán Bator" in history.messages[0][1]
    assert task.delivered and session.replies


@pytest.mark.parametrize(
    "agent", [SimpleNamespace(), SimpleNamespace(_chat_ctx=_History(fails=True))]
)
async def test_a_history_that_cannot_keep_it_does_not_stop_the_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent: Any
) -> None:
    async def now(self: Any) -> bool:
        return True

    monkeypatch.setattr(Bridge, "_wait_for_pause", now)
    session = _Speaking(agent)
    bridge = _bridge(tmp_path, {})
    bridge.attach(session, None)
    await bridge._deliver(
        BrainTask("t1", "T", "?", "question", "simple", status="done", result="R")
    )
    assert session.replies


async def test_a_failed_task_is_told_and_kept_as_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Asked "why?" a turn later, the voice must still have the reason (2026-11-16)."""

    async def now(self: Any) -> bool:
        return True

    monkeypatch.setattr(Bridge, "_wait_for_pause", now)
    history = _History()
    session = _Speaking(SimpleNamespace(_chat_ctx=history))
    bridge = _bridge(tmp_path, {})
    bridge.attach(session, None)
    await bridge._deliver(
        BrainTask("t1", "T", "?", "question", "simple", status="failed", result="No pude")
    )
    assert session.replies
    ((role, content),) = history.messages
    assert role == "system" and "failed" in content and "No pude" in content


def test_whose_repositories_is_the_deployments_to_say() -> None:
    from src.brain.selfwork import REPOS
    from src.settings import set_settings

    set_settings(Settings(self_repo_owner="alguien"))
    try:
        assert REPOS["agent"].slug == "alguien/kwami-lk-agent"
        assert REPOS["app"].url == "https://github.com/alguien/kwami-app.git"
    finally:
        set_settings(None)


async def test_with_no_owner_there_is_no_self_improvement(tmp_path: Path) -> None:
    from src.brain.selfwork import SelfWorkError, prepare
    from src.settings import set_settings

    set_settings(Settings(self_repo_owner=""))
    try:
        with pytest.raises(SelfWorkError, match="KWAMI_SELF_REPO_OWNER"):
            await prepare("agent", "t1", tmp_path, tmp_path)
    finally:
        set_settings(None)


async def test_a_login_check_cancelled_leaves_no_process_behind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    process = FakeProcess(b"", hang=True)

    async def spawn(*args: Any, **kwargs: Any) -> FakeProcess:
        return process

    monkeypatch.setattr(account_module, "binary", lambda: "claude")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    running = asyncio.create_task(account_login())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert process.killed


# -- a chat provider that searches through Tavily ------------------------------------


def _chat_reply(content: str = "", calls: list[Any] | None = None) -> SimpleNamespace:
    message = SimpleNamespace(content=content, tool_calls=calls)
    return SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
        choices=[SimpleNamespace(message=message)],
    )


def _search_call(call_id: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=call_id, function=SimpleNamespace(name="tavily_search", arguments=arguments)
    )


@pytest.fixture
def scripted_chat(fake_openai: type[FakeOpenAI], monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    sent: list[dict[str, Any]] = []
    script: list[Any] = []

    async def chat(self: Any, **kwargs: Any) -> Any:
        sent.append({**kwargs, "messages": list(kwargs["messages"])})
        return script.pop(0)

    monkeypatch.setattr(FakeOpenAI, "_chat", chat)
    return [script, sent]


async def test_with_tavily_a_chat_provider_searches_before_it_answers(scripted_chat) -> None:
    import respx

    script, sent = scripted_chat
    script += [
        _chat_reply(
            calls=[_search_call("c1", '{"query": "precio oro"}'), _search_call("c2", "{x")]
        ),
        _chat_reply(" El oro sube. "),
    ]
    with respx.mock:
        route = respx.post(providers_module.TAVILY_SEARCH_URL).mock(
            return_value=httpx.Response(200, json={"answer": "sube", "results": []})
        )
        answer = await run_compatible(
            "deepseek", "k", "d", "deepseek-chat", BrainRequest("T", "S", tavily_key="tv")
        )

    assert answer.ok and answer.text == "El oro sube." and answer.searches == 2
    assert sent[0]["tools"] == [providers_module.TAVILY_CHAT_FUNCTION]
    second = sent[1]["messages"]
    assert second[2]["tool_calls"][0]["id"] == "c1"
    assert [m["tool_call_id"] for m in second[3:]] == ["c1", "c2"]
    assert json.loads(route.calls[0].request.content)["query"] == "precio oro"
    # A call whose arguments cannot be read searches for nothing rather than failing.
    assert json.loads(route.calls[1].request.content)["query"] == ""
    assert answer.cost_usd > 0


async def test_without_tavily_a_chat_provider_gets_no_tools(scripted_chat) -> None:
    import openai

    script, sent = scripted_chat
    # Even a model that asks for a search is not answered: there is no key.
    script += [_chat_reply("de memoria", calls=[_search_call("c1", "{}")])]
    answer = await run_compatible("groq", "k", "l", "llama", BrainRequest("T", "S"))
    assert sent[0]["tools"] is openai.omit
    assert answer.text == "de memoria" and len(sent) == 1


async def test_a_chat_provider_that_keeps_searching_stops_at_the_ceiling(
    scripted_chat, monkeypatch: pytest.MonkeyPatch
) -> None:
    import respx

    monkeypatch.setattr(providers_module, "MAX_TOOL_ROUNDS", 2)
    script, sent = scripted_chat
    script += [_chat_reply(calls=[_search_call(f"c{i}", '{"query": "q"}')]) for i in range(2)]
    with respx.mock:
        respx.post(providers_module.TAVILY_SEARCH_URL).mock(
            return_value=httpx.Response(200, json={})
        )
        answer = await run_compatible(
            "mistral", "k", "m", "mistral-large", BrainRequest("T", "S", tavily_key="tv")
        )
    assert len(sent) == 2 and not answer.ok


def test_fable_and_mythos_are_never_on_the_roster() -> None:
    from src.brain.config import parse_brain

    config = parse_brain(
        {
            "models": [
                {"provider": "anthropic", "model": "claude-fable-5-2", "role": "expert"},
                {"provider": "anthropic", "model": "Claude-Mythos-5-2", "role": "expert"},
                {"provider": "openrouter", "model": "anthropic/claude-fable-5-1", "role": "fast"},
                {"provider": "anthropic", "model": "claude-opus-5-5", "role": "expert"},
            ]
        }
    )
    assert [m.model for m in config.models] == ["claude-opus-5-5"]


# -- the user's instructions reach every model, the director included ---------------


def _briefed(model: BrainModel, instructions: str) -> BrainModel:
    return BrainModel(
        model.id, model.provider, model.model, model.role, model.label, instructions=instructions
    )


async def test_a_claude_director_on_the_key_reads_the_users_instructions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    async def plan(key: str, model: str, task: str, system: str = "", **_: Any) -> Any:
        seen.append(system)
        return SimpleNamespace(cost_usd=0.0, steps=[])

    monkeypatch.setattr(bridge_module, "plan_task", plan)
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"})
    bridge.config.instructions = "Responde siempre en euros."
    director = _briefed(OPUS, "Reparte lo barato a Haiku.")
    task = BrainTask("t1", "T", "tarea", "analysis", "normal")

    await bridge._plan(director, "tarea", task)

    assert "Responde siempre en euros." in seen[0]
    assert "Reparte lo barato a Haiku." in seen[0]
    assert task.briefed == ["Opus"]


async def test_a_director_without_instructions_gets_the_plain_planner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    async def plan(key: str, model: str, task: str, system: str = "", **_: Any) -> Any:
        seen.append(system)
        return SimpleNamespace(cost_usd=0.0, steps=[])

    monkeypatch.setattr(bridge_module, "plan_task", plan)
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"})
    task = BrainTask("t1", "T", "tarea", "analysis", "normal")

    await bridge._plan(OPUS, "tarea", task)

    assert seen[0].startswith(bridge_module.PLANNER_SYSTEM)
    assert "The user's instructions" not in seen[0]
    assert task.briefed == []


async def test_a_model_with_instructions_is_reported_as_briefed(
    tmp_path: Path, api: list[BrainRequest]
) -> None:
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"})
    model = _briefed(OPUS, "Cita siempre la fuente.")

    answer = await bridge._ask(model, BrainRequest("T", "S", native_search=False))

    assert answer.briefed is True
    assert "Cita siempre la fuente." in api[0].system


async def test_a_model_without_instructions_is_not_briefed(
    tmp_path: Path, api: list[BrainRequest]
) -> None:
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"})
    answer = await bridge._ask(OPUS, BrainRequest("T", "S", native_search=False))
    assert answer.briefed is False


async def test_a_failed_call_does_not_count_as_briefed(tmp_path: Path) -> None:
    bridge = _bridge(tmp_path, {})  # no key and no account: the call never leaves
    answer = await bridge._ask(_briefed(OPUS, "Algo."), BrainRequest("T", "S", native_search=False))
    assert answer.ok is False
    assert answer.briefed is False


def test_the_task_status_lists_the_briefed_models() -> None:
    task = BrainTask("t1", "T", "tarea", "analysis", "normal")
    task.briefed.append("Opus")
    assert task.public()["briefed"] == ["Opus"]


async def test_the_director_sees_the_team_and_may_name_a_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, Any]] = []

    async def plan(key: str, model: str, task: str, system: str = "", **kwargs: Any) -> Any:
        seen.append({"system": system, **kwargs})
        return SimpleNamespace(cost_usd=0.0, steps=[])

    monkeypatch.setattr(bridge_module, "plan_task", plan)
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"})
    ids = [m.id for m in bridge._team()]
    assert len(ids) >= 2  # the default roster has several Claude models on one key

    await bridge._plan(OPUS, "tarea")

    assert seen[0]["team"] == ids
    assert "Your team." in seen[0]["system"]


async def test_a_step_runs_on_the_model_the_director_named(tmp_path: Path) -> None:
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"})
    asked: list[str] = []

    async def fake_ask(model: BrainModel, request: BrainRequest) -> BrainAnswer:
        asked.append(model.id)
        return BrainAnswer("hecho", model.id, model.model)

    bridge._ask = fake_ask  # type: ignore[method-assign]
    team = [m.id for m in bridge._team()]
    chosen = team[-1]
    task = BrainTask("t1", "T", "tarea", "analysis", "normal")
    step = bridge_module.PlanStep("a", "parte", "simple", False, model=chosen)

    answer, model = await bridge._run_step(task, step, {})

    assert answer.ok and model is not None and model.id == chosen
    assert asked == [chosen]


# -- the user changes the instructions by voice --------------------------------------


class _Recorder:
    def __init__(self, fail: bool = False) -> None:
        self.sent: list[dict[str, Any]] = []
        self.fail = fail

    async def publish(self, payload: dict[str, Any], *, topic: str | None = None) -> bool:
        if self.fail:
            raise RuntimeError("room gone")
        self.sent.append(payload)
        return True


def _voice_bridge(tmp_path: Path, fail: bool = False) -> tuple[Bridge, _Recorder]:
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"})
    recorder = _Recorder(fail)
    bridge.publisher = recorder  # type: ignore[assignment]
    return bridge, recorder


async def test_a_model_gets_new_instructions_by_voice(tmp_path: Path) -> None:
    bridge, recorder = _voice_bridge(tmp_path)
    opus = next(m for m in bridge.config.models if m.id == "claude-opus")

    said = await bridge.set_instructions("Opus", "  Solo decisiones de dinero.  ")

    assert opus.instructions == "Solo decisiones de dinero."
    assert "saved" in said and "Solo decisiones de dinero." in said
    assert recorder.sent == [
        {
            "type": "brain_instructions",
            "target": "claude-opus",
            "instructions": "Solo decisiones de dinero.",
        }
    ]
    assert bridge.instructions()["models"][opus.label] == "Solo decisiones de dinero."


async def test_appending_keeps_what_was_there(tmp_path: Path) -> None:
    bridge, _ = _voice_bridge(tmp_path)
    bridge.config.instructions = "En euros."

    await bridge.set_instructions("todos", "Con fuentes.", "append")

    assert bridge.config.instructions == "En euros.\nCon fuentes."
    assert bridge.instructions()["brain"] == "En euros.\nCon fuentes."


async def test_appending_to_nothing_is_the_new_text(tmp_path: Path) -> None:
    bridge, _ = _voice_bridge(tmp_path)
    await bridge.set_instructions("brain", "Breve.", "append")
    assert bridge.config.instructions == "Breve."


async def test_clearing_empties_them(tmp_path: Path) -> None:
    bridge, recorder = _voice_bridge(tmp_path)
    bridge.config.instructions = "Algo."

    said = await bridge.set_instructions("brain", "", "clear")

    assert bridge.config.instructions == ""
    assert "cleared" in said
    assert recorder.sent[0] == {"type": "brain_instructions", "target": "brain", "instructions": ""}


async def test_long_instructions_are_cut_and_said_so(tmp_path: Path) -> None:
    bridge, _ = _voice_bridge(tmp_path)
    said = await bridge.set_instructions("brain", "a" * 2500)
    assert len(bridge.config.instructions) == 2000
    assert "cut to the 2000-character limit" in said


@pytest.mark.parametrize(
    ("target", "text", "mode", "reply"),
    [
        ("Opus", "x", "rewrite", "Unknown mode"),
        ("GPT-9", "x", "replace", "No model called"),
        ("Opus", "   ", "replace", "Say what the instructions should be."),
    ],
)
async def test_a_request_that_cannot_be_applied_changes_nothing(
    tmp_path: Path, target: str, text: str, mode: str, reply: str
) -> None:
    bridge, recorder = _voice_bridge(tmp_path)
    said = await bridge.set_instructions(target, text, mode)
    assert reply in said
    assert recorder.sent == []
    assert all(not m.instructions for m in bridge.config.models)


async def test_a_lost_room_still_applies_the_change(tmp_path: Path) -> None:
    bridge, _ = _voice_bridge(tmp_path, fail=True)
    said = await bridge.set_instructions("brain", "Breve.")
    assert bridge.config.instructions == "Breve."
    assert "saved" in said


async def test_without_a_publisher_the_change_still_applies(tmp_path: Path) -> None:
    bridge = _bridge(tmp_path, {"ANTHROPIC_API_KEY": "a"})
    bridge.publisher = None
    await bridge.set_instructions("brain", "Breve.")
    assert bridge.config.instructions == "Breve."


# -- an account with no money, and keys changed mid-call ------------------------------


def test_an_account_with_no_money_rests_what_runs_on_its_key(tmp_path: Path) -> None:
    bridge = _bridge(tmp_path, {})
    spent = BrainModel("haiku-key", "anthropic", "claude-haiku-5-5", "fast", access="api")
    auto = BrainModel("sonnet", "anthropic", "claude-sonnet-5-5", "standard")
    plan = BrainModel("opus-plan", "anthropic", "claude-opus-5-5", "expert", access="account")
    gpt = BrainModel("gpt", "openai", "gpt-5.2", "standard")
    bridge.config.models = [spent, auto, plan, gpt]
    answer = BrainAnswer(
        "Tu cuenta de Anthropic no tiene saldo.", "", "", ok=False, out_of_credit=True
    )

    bridge._keys[ACCOUNT_MARK] = "1"
    bridge._rest_after(spent, answer)
    # With the plan there, "auto" Claude goes on the plan, not the key: it stays.
    assert bridge._resting_ids() == {"haiku-key"}

    bridge._keys.pop(ACCOUNT_MARK)
    bridge._rest_after(spent, answer)
    assert bridge._resting_ids() == {"haiku-key", "sonnet"}


async def test_keys_changed_in_the_app_count_mid_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now: dict[str, Any] = {"keys": {"OPENAI_API_KEY": "o"}}

    async def read(store: Any, user_id: str, secret: str, *_: Any) -> Any:
        return now["keys"]

    monkeypatch.setattr(bridge_module, "read_user_keys", read)
    bridge = _bridge(tmp_path, {"GOOGLE_API_KEY": "ours"})
    bridge._keys_store = object()  # type: ignore[assignment]
    bridge._keys_owner = USER
    bridge._keys.update({"DEEPSEEK_API_KEY": "spent", ACCOUNT_MARK: "1"})
    voice = bridge.voice_keys
    published: list[Any] = []

    async def publish() -> None:
        published.append(1)

    monkeypatch.setattr(bridge, "publish_status", publish)

    assert await bridge.refresh_user_keys() is True
    assert "DEEPSEEK_API_KEY" not in bridge._keys
    assert bridge._keys["OPENAI_API_KEY"] == "o" and bridge._keys["GOOGLE_API_KEY"] == "ours"
    assert bridge._keys[ACCOUNT_MARK] == "1"
    # The voice builds on this very dict: it sees the change too.
    assert bridge.voice_keys is voice and voice == {"OPENAI_API_KEY": "o"}
    assert published == [1]
    # Nothing new: nothing published.
    assert await bridge.refresh_user_keys() is False
    # A read that failed is not "every key removed".
    now["keys"] = None
    assert await bridge.refresh_user_keys() is False
    assert bridge._keys["OPENAI_API_KEY"] == "o"


async def test_keys_are_not_re_read_for_someone_else(tmp_path: Path) -> None:
    bridge = _bridge(tmp_path, {})
    assert await bridge.refresh_user_keys() is False  # no store
    bridge._keys_store = object()  # type: ignore[assignment]
    bridge._keys_owner = "someone else"
    assert await bridge.refresh_user_keys() is False


async def test_keys_that_change_hands_while_read_are_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bridge = _bridge(tmp_path, {})
    bridge._keys_store = object()  # type: ignore[assignment]
    bridge._keys_owner = USER

    async def read(store: Any, user_id: str, secret: str, *_: Any) -> Any:
        bridge.user_id = "22222222-2222-2222-2222-222222222222"
        return {"OPENAI_API_KEY": "o"}

    monkeypatch.setattr(bridge_module, "read_user_keys", read)
    assert await bridge.refresh_user_keys() is False
    assert "OPENAI_API_KEY" not in bridge._keys


async def test_a_failed_read_of_the_keys_is_none() -> None:
    good = Fernet.generate_key().decode()
    assert await read_user_keys(KeyStore(None), USER, good) is None  # type: ignore[arg-type]
    assert await read_user_keys(KeyStore([]), USER, good) == {}  # type: ignore[arg-type]
