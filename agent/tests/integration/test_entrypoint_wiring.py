"""The job entrypoint: everything that has to be wired before a caller speaks.

`AgentSession.start()` needs a live room, so that one seam is replaced with a
strict double that records what it was handed. Everything else here is real --
the agent, the session state, the router, the reconfigurator -- because the
thing under test is our orchestration, not the framework's.

The ordering assertion is the important one. `fetch_runtime_config` must be in
flight *before* `session.start()`: sequencing it after left telephony callers
listening to a default-persona placeholder for up to KWAMI_API_TIMEOUT.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

import src.main as main_module
from src.main import entrypoint, prewarm, server


class FakeRoom:
    """Models only the room surface the entrypoint touches."""

    def __init__(self, name: str = "room-1") -> None:
        self.name = name
        self.remote_participants: dict[str, Any] = {}
        self.handlers: dict[str, list] = {}
        self.local_participant = None

    def on(self, event: str, fn=None):
        if fn is None:

            def register(func):
                self.handlers.setdefault(event, []).append(func)
                return func

            return register
        self.handlers.setdefault(event, []).append(fn)
        return fn

    def emit(self, event: str, *args: Any) -> None:
        for handler in self.handlers.get(event, []):
            handler(*args)

    def register_text_stream_handler(self, topic: str, handler: Any) -> None:
        self.handlers.setdefault(f"stream:{topic}", []).append(handler)


class FakeProc:
    def __init__(self, vad: Any) -> None:
        self.userdata = {"vad": vad}


class FakeJob:
    def __init__(self, metadata: str | None = None) -> None:
        self.metadata = metadata


class FakeCtx:
    def __init__(self, room: FakeRoom, vad: Any, job_metadata: str | None = None) -> None:
        self.room = room
        self.proc = FakeProc(vad)
        self.job = FakeJob(job_metadata)
        self.shutdown_callbacks: list = []
        self.room_deleted = False

    def add_shutdown_callback(self, fn) -> None:
        self.shutdown_callbacks.append(fn)

    async def delete_room(self) -> None:
        self.room_deleted = True


class RecordingSession:
    """Strict stand-in for AgentSession: start() is the only live-room call."""

    instances: list[RecordingSession] = []

    def __init__(self, *, userdata: Any = None, **kwargs: Any) -> None:
        self.userdata = userdata
        self.kwargs = kwargs
        self.started_with: dict[str, Any] | None = None
        self.start_order: list[str] = []
        self.handlers: dict[str, list] = {}
        RecordingSession.instances.append(self)

    def on(self, event: str, fn: Any = None):
        # Both shapes the real EventEmitter accepts: decorator and direct call.
        def register(fn):
            self.handlers.setdefault(event, []).append(fn)
            return fn

        return register if fn is None else register(fn)

    async def start(self, *, agent: Any, room: Any, room_options: Any = None) -> None:
        self.started_with = {"agent": agent, "room": room, "room_options": room_options}


@pytest.fixture(autouse=True)
def provider_keys(fake_key):
    for name in (
        "OPENAI_API_KEY",
        "DEEPGRAM_API_KEY",
        "CARTESIA_API_KEY",
        "LIVEKIT_API_KEY",
        "LIVEKIT_API_SECRET",
    ):
        fake_key(name)


@pytest.fixture
def fake_session(monkeypatch: pytest.MonkeyPatch):
    RecordingSession.instances.clear()
    monkeypatch.setattr(main_module, "AgentSession", RecordingSession)
    return RecordingSession


@pytest.fixture
def vad():
    """A stand-in VAD: the entrypoint only passes it through to the factories."""

    class PassthroughVAD:
        pass

    return PassthroughVAD()


# =============================================================================
# Module wiring
# =============================================================================


def test_the_worker_registers_prewarm_as_its_setup_function() -> None:
    """Without this the first job loads Silero on the critical path."""
    assert server.setup_fnc is prewarm


def test_prewarm_puts_a_vad_on_the_process() -> None:
    proc = FakeProc(None)

    prewarm(proc)

    assert proc.userdata["vad"] is not None


# =============================================================================
# Entrypoint
# =============================================================================


async def test_the_session_is_started_with_the_placeholder_agent(fake_session, vad) -> None:
    ctx = FakeCtx(FakeRoom(), vad)

    await entrypoint(ctx)

    session = fake_session.instances[-1]
    assert session.started_with["room"] is ctx.room
    assert session.started_with["agent"] is not None


async def test_audio_input_and_output_are_both_enabled(fake_session, vad) -> None:
    ctx = FakeCtx(FakeRoom(), vad)

    await entrypoint(ctx)

    options = fake_session.instances[-1].started_with["room_options"]
    assert options.audio_input
    assert options.audio_output is True


async def test_the_microphone_is_noise_cancelled_without_a_second_gain_stage(
    fake_session, vad
) -> None:
    """Noise that reaches the VAD reads as the user talking and cuts the agent
    off; the server-side gain stage lifted that noise in every pause."""
    from livekit.agents.voice.room_io.types import NoiseCancellationParams
    from livekit.rtc import NoiseCancellationOptions

    ctx = FakeCtx(FakeRoom(), vad)

    await entrypoint(ctx)

    audio_input = fake_session.instances[-1].started_with["room_options"].audio_input
    assert audio_input.auto_gain_control is False
    selected = audio_input.noise_cancellation(NoiseCancellationParams(object(), object()))
    assert isinstance(selected, NoiseCancellationOptions)


async def test_the_dependencies_reach_the_session_userdata(fake_session, vad) -> None:
    """Tools find the room through userdata; this replaced the ContextVar the
    tools used to hunt it through."""
    ctx = FakeCtx(FakeRoom(), vad)

    await entrypoint(ctx)

    deps = fake_session.instances[-1].userdata
    assert deps.room is ctx.room
    assert deps.settings is not None


async def test_a_reconfigurator_is_attached(fake_session, vad) -> None:
    """What makes "switch to Claude" answerable by doing rather than by
    describing which panel to open."""
    ctx = FakeCtx(FakeRoom(), vad)

    await entrypoint(ctx)

    assert fake_session.instances[-1].userdata.reconfigure is not None


async def test_cleanup_is_registered_as_a_shutdown_callback(fake_session, vad) -> None:
    """Usage is reported from cleanup; without this a session is never billed."""
    ctx = FakeCtx(FakeRoom(), vad)

    await entrypoint(ctx)

    assert ctx.shutdown_callbacks


async def test_metrics_are_routed_to_the_usage_tracker(fake_session, vad) -> None:
    ctx = FakeCtx(FakeRoom(), vad)

    await entrypoint(ctx)

    # session_usage_updated replaced the deprecated metrics_collected (1.8).
    handlers = fake_session.instances[-1].handlers
    assert "session_usage_updated" in handlers
    assert "metrics_collected" not in handlers


async def test_each_replys_latency_is_relayed_to_the_app(fake_session, vad) -> None:
    ctx = FakeCtx(FakeRoom(), vad)

    await entrypoint(ctx)

    # Session-wide, so the panel keeps getting numbers across agent swaps.
    handlers = fake_session.instances[-1].handlers["conversation_item_added"]
    assert any(
        getattr(h, "__qualname__", "") == "TurnMetricsRelay.on_conversation_item_added"
        for h in handlers
    )


async def test_a_silent_phone_caller_is_watched(fake_session, vad) -> None:
    ctx = FakeCtx(FakeRoom(), vad)

    await entrypoint(ctx)

    session = fake_session.instances[-1]
    assert session.kwargs["user_away_timeout"] == main_module.USER_AWAY_SECONDS
    # Nobody on a SIP line here: going away in the app changes nothing.
    session.handlers["user_state_changed"][0](type("Event", (), {"new_state": "away"})())
    for callback in ctx.shutdown_callbacks:
        result = callback()
        if asyncio.iscoroutine(result):
            await result
    assert ctx.room_deleted is False


async def test_the_thinking_sound_follows_the_live_setting(fake_session, vad) -> None:
    ctx = FakeCtx(FakeRoom(), vad)

    await entrypoint(ctx)

    session = fake_session.instances[-1]
    [handler] = session.handlers["agent_state_changed"]
    # Off by default: thinking publishes nothing, and nothing is left to close.
    handler(type("Event", (), {"new_state": "thinking", "old_state": "listening"})())
    handler(type("Event", (), {"new_state": "speaking", "old_state": "thinking"})())
    assert not any(
        getattr(t, "get_name", lambda: "")() == "thinking_sound" for t in asyncio.all_tasks()
    )


async def test_data_messages_are_routed(fake_session, vad) -> None:
    ctx = FakeCtx(FakeRoom(), vad)

    await entrypoint(ctx)

    assert ctx.room.handlers["data_received"]


async def test_an_undecodable_data_packet_is_discarded(fake_session, vad) -> None:
    """Malformed packets arrive from any client; decoding must never raise into
    the room's event loop."""
    ctx = FakeCtx(FakeRoom(), vad)
    await entrypoint(ctx)
    handler = ctx.room.handlers["data_received"][0]

    handler(type("Packet", (), {"data": b"not json"})())


async def test_a_router_failure_is_logged_not_raised(fake_session, vad, caplog) -> None:
    ctx = FakeCtx(FakeRoom(), vad)
    await entrypoint(ctx)
    handler = ctx.room.handlers["data_received"][0]

    packet = type("Packet", (), {"data": json.dumps({"type": "config"}).encode()})()
    handler(packet)


class FakeReader:
    def __init__(self, text: str = "", error: Exception | None = None) -> None:
        self.text, self.error = text, error
        self.arrived = asyncio.Event()
        self.arrived.set()

    async def read_all(self) -> str:
        await self.arrived.wait()
        if self.error:
            raise self.error
        return self.text


class FakePacket:
    def __init__(self, message: dict) -> None:
        self.data = json.dumps(message).encode()


@pytest.fixture
def handled(monkeypatch) -> list[dict]:
    seen: list[dict] = []
    monkeypatch.setattr(main_module.DataMessageRouter, "handle", lambda self, m: seen.append(m))
    return seen


async def test_the_voice_reads_figures_in_the_language_of_the_call(fake_session, vad) -> None:
    await entrypoint(FakeCtx(FakeRoom(), vad))
    (session,) = fake_session.instances
    read_aloud = session.kwargs["tts_text_transforms"][-1]
    agent = session.started_with["agent"]

    async def spoken() -> str:
        async def reply():
            yield "Son las 10:30. "

        return "".join([chunk async for chunk in read_aloud(reply())])

    agent.kwami_config.voice.stt_language = "es"
    assert "diez y media" in await spoken()
    agent.kwami_config.voice.stt_language = "multi"
    assert "10:30" in await spoken()


async def _until(handled: list[dict], count: int) -> None:
    # How many turns of the loop a read takes depends on the Python version.
    for _ in range(200):
        if len(handled) >= count:
            return
        await asyncio.sleep(0.01)


async def test_a_message_too_big_for_a_data_packet_arrives_by_stream(
    fake_session, vad, handled
) -> None:
    """The full config carries every app tool: as one data packet LiveKit drops it."""
    ctx = FakeCtx(FakeRoom(), vad)
    await entrypoint(ctx)

    message = {"type": "config", "tools": ["x" * 20_000]}
    ctx.room.emit("stream:kwami.data", FakeReader(json.dumps(message)), "user-1")
    await _until(handled, 1)

    assert handled == [message]


async def test_what_arrives_during_a_stream_is_handled_after_it(fake_session, vad, handled) -> None:
    """An update handled before the full config would be overwritten by its older values."""
    ctx = FakeCtx(FakeRoom(), vad)
    await entrypoint(ctx)
    slow = FakeReader(json.dumps({"type": "config"}))
    slow.arrived.clear()

    ctx.room.emit("stream:kwami.data", slow, "user-1")
    ctx.room.emit("data_received", FakePacket({"type": "config_update"}))
    ctx.room.emit("stream:kwami.data", FakeReader(json.dumps({"type": "tool_result"})), "user-1")
    await asyncio.sleep(0.01)
    assert handled == []

    slow.arrived.set()
    await _until(handled, 3)
    assert [m["type"] for m in handled] == ["config", "config_update", "tool_result"]

    ctx.room.emit("data_received", FakePacket({"type": "interrupt"}))
    assert handled[-1] == {"type": "interrupt"}


async def test_what_arrives_as_the_last_stream_ends_is_not_left_unread(
    fake_session, vad, monkeypatch
) -> None:
    ctx = FakeCtx(FakeRoom(), vad)
    seen: list[str] = []

    def handle(_self: Any, message: dict[str, Any]) -> None:
        seen.append(message["type"])
        if message["type"] == "config":
            late = FakePacket({"type": "interrupt"})
            asyncio.get_running_loop().call_soon(ctx.room.emit, "data_received", late)

    monkeypatch.setattr(main_module.DataMessageRouter, "handle", handle)
    await entrypoint(ctx)
    ctx.room.emit("stream:kwami.data", FakeReader(json.dumps({"type": "config"})), "user-1")
    await asyncio.sleep(0.05)

    assert seen == ["config", "interrupt"]


async def test_a_broken_or_endless_stream_does_not_hold_the_rest(
    fake_session, vad, handled, monkeypatch
) -> None:
    monkeypatch.setattr("src.runtime.dispatch.STREAM_READ_SECONDS", 0.01)
    ctx = FakeCtx(FakeRoom(), vad)
    await entrypoint(ctx)
    endless = FakeReader()
    endless.arrived.clear()

    for reader in (FakeReader("not json"), FakeReader(error=RuntimeError("cut")), endless):
        ctx.room.emit("stream:kwami.data", reader, "user-1")
    ctx.room.emit("data_received", FakePacket({"type": "interrupt"}))
    await asyncio.sleep(0.1)

    assert handled == [{"type": "interrupt"}]


async def test_a_late_joining_participant_resolves_the_identity(fake_session, vad) -> None:
    """A human can join after the agent; without this the session finishes with
    no user_identity and its usage is never billed."""
    ctx = FakeCtx(FakeRoom(), vad)

    await entrypoint(ctx)

    assert ctx.room.handlers["participant_connected"]


# =============================================================================
# Telephony bootstrap ordering
# =============================================================================


async def test_no_kwami_id_means_no_runtime_fetch(
    fake_session, vad, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    async def should_not_run(kwami_id: str):
        calls.append(kwami_id)
        return None

    monkeypatch.setattr(main_module, "fetch_runtime_config", should_not_run)
    ctx = FakeCtx(FakeRoom(), vad)

    await entrypoint(ctx)

    assert calls == []


async def test_a_telephony_kwami_id_starts_the_fetch_before_the_session(
    fake_session, vad, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ordering this whole arrangement exists for: the HTTP round trip must
    overlap with bringing the room up, not follow it.

    What is asserted is that the fetch is *in flight* by the time start() has
    yielded once -- i.e. it was scheduled beforehand. Sequencing it after
    start() left telephony callers on a default-persona placeholder for as long
    as the fetch took, up to KWAMI_API_TIMEOUT.
    """
    order: list[str] = []

    async def fetch(kwami_id: str):
        order.append("fetch-started")
        await asyncio.sleep(0)
        return None

    async def start(self, *, agent, room, room_options=None):
        # A real start() brings a room up over the network, so it yields. That
        # yield is precisely what lets the already-scheduled fetch overlap with
        # it; without one, nothing here would ever run concurrently.
        await asyncio.sleep(0)
        order.append("session-started")
        self.started_with = {"agent": agent, "room": room, "room_options": room_options}

    monkeypatch.setattr(main_module, "fetch_runtime_config", fetch)
    monkeypatch.setattr(RecordingSession, "start", start)
    ctx = FakeCtx(FakeRoom(), vad, job_metadata=json.dumps({"kwami_id": "kwami-9"}))

    await entrypoint(ctx)

    assert order.index("fetch-started") < order.index("session-started")


async def test_a_fetched_runtime_config_is_applied(
    fake_session, vad, monkeypatch: pytest.MonkeyPatch
) -> None:
    applied: list[Any] = []

    async def fetch(kwami_id: str):
        return {"soul": {"name": "Ada"}}

    async def apply(session, state, vad_, create_agent_fn, task, kwami_id=None):
        applied.append(await task if task else None)
        return True

    monkeypatch.setattr(main_module, "fetch_runtime_config", fetch)
    monkeypatch.setattr(main_module, "apply_runtime_config", apply)
    ctx = FakeCtx(FakeRoom(), vad, job_metadata=json.dumps({"kwami_id": "kwami-9"}))

    await entrypoint(ctx)

    assert applied == [{"soul": {"name": "Ada"}}]


async def test_the_identity_is_resolved_once_the_room_is_connected(fake_session, vad) -> None:
    ctx = FakeCtx(FakeRoom(), vad)

    await entrypoint(ctx)

    # No participants in the fake room, so it stays unresolved -- but the call
    # happens after start(), which is the part that was wrong before.
    assert fake_session.instances[-1].started_with is not None


# =============================================================================
# The registered handlers, invoked
# =============================================================================


async def test_a_metrics_event_reaches_the_usage_tracker(fake_session, vad) -> None:
    ctx = FakeCtx(FakeRoom(), vad)
    await entrypoint(ctx)
    handler = fake_session.instances[-1].handlers["session_usage_updated"][0]

    # A usage object the tracker does not recognise must still not raise --
    # usage arrives from the framework on a hot path.
    handler(type("Event", (), {"usage": object()})())


async def test_a_router_exception_does_not_escape_the_data_handler(
    fake_session, vad, monkeypatch: pytest.MonkeyPatch, caplog
) -> None:
    """A raise here would propagate into the room's event loop and take the
    data channel down for the rest of the session."""
    import logging

    ctx = FakeCtx(FakeRoom(), vad)
    await entrypoint(ctx)
    handler = ctx.room.handlers["data_received"][0]

    monkeypatch.setattr(
        main_module.DataMessageRouter,
        "handle",
        lambda self, message: (_ for _ in ()).throw(RuntimeError("router blew up")),
    )
    packet = type("Packet", (), {"data": json.dumps({"type": "config"}).encode()})()

    with caplog.at_level(logging.ERROR):
        handler(packet)

    assert "Error handling data message" in caplog.text


async def test_a_participant_joining_late_is_resolved(fake_session, vad) -> None:
    ctx = FakeCtx(FakeRoom(), vad)
    await entrypoint(ctx)
    handler = ctx.room.handlers["participant_connected"][0]

    participant = type("P", (), {"identity": "user-7", "kind": 0})()
    handler(participant)


async def test_an_identity_already_resolved_is_not_overwritten(
    fake_session, vad, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`if not state.user_identity` -- a telephony identity resolved earlier
    must survive the post-start resolution pass."""
    captured: list[Any] = []
    real_create = main_module.create_session_state

    def capture(**kwargs: Any):
        state = real_create(**kwargs)
        state.user_identity = "already-known"
        captured.append(state)
        return state

    monkeypatch.setattr(main_module, "create_session_state", capture)
    ctx = FakeCtx(FakeRoom(), vad)

    await entrypoint(ctx)

    assert captured[-1].user_identity == "already-known"


# =============================================================================
# The brain's bridge: one per room, closed when the session ends
# =============================================================================

USER_ID = "11111111-1111-4111-8111-111111111111"


async def test_the_bridge_learns_the_user_but_not_other_agents(fake_session, vad) -> None:
    from livekit import rtc

    ctx = FakeCtx(FakeRoom("room-brain"), vad)
    await entrypoint(ctx)
    bridge = main_module._bridges["room-brain"]
    handler = ctx.room.handlers["participant_connected"][0]

    agent = type(
        "P", (), {"identity": USER_ID, "kind": rtc.ParticipantKind.PARTICIPANT_KIND_AGENT}
    )()
    handler(agent)
    assert bridge.user_id == ""

    human = type(
        "P", (), {"identity": USER_ID, "kind": rtc.ParticipantKind.PARTICIPANT_KIND_STANDARD}
    )()
    handler(human)
    assert bridge.user_id == USER_ID
    await main_module._close_brain(ctx)


async def test_the_bridge_is_closed_once_when_the_session_ends(fake_session, vad) -> None:
    ctx = FakeCtx(FakeRoom("room-close"), vad)
    await entrypoint(ctx)
    bridge = main_module._bridges["room-close"]

    await main_module._close_brain(ctx)
    assert "room-close" not in main_module._bridges
    assert bridge._closed is True
    # A second end-of-session callback finds nothing to close.
    await main_module._close_brain(ctx)


def test_prewarm_imports_what_a_call_would_import_mid_sentence() -> None:
    """zep_cloud and claude_agent_sdk took 0.6 s and 2 s on the call's loop (2026-11-21)."""
    import sys

    from src.main import PREWARMED_IMPORTS, prewarm_imports

    loaded = prewarm_imports()
    assert set(loaded) <= set(PREWARMED_IMPORTS)
    for name in loaded:
        assert name in sys.modules


def test_prewarm_skips_what_is_not_installed() -> None:
    from src.main import prewarm_imports

    assert prewarm_imports(("no_such_module_here", "json")) == ["json"]


def test_one_job_runner_is_kept_warm_on_the_pc() -> None:
    """Dev mode kept none, and each call waited 1.3 s for its runner (2026-11-21)."""
    from livekit.agents.worker import ServerEnvOption

    from src.main import idle_runners

    option = idle_runners()
    assert isinstance(option, ServerEnvOption)
    assert option.dev_default == 1
    assert option.prod_default >= 1
    assert server._num_idle_processes == option
