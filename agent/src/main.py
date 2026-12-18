"""Kwami Agent - Entry point for LiveKit Cloud agent sessions."""

import asyncio
import importlib
from pathlib import Path
from typing import Any

from .envfile import load_env_file

# Load .env from the root directory (skipped while git-crypt keeps it locked)
load_env_file(Path(__file__).parent.parent.parent / ".env")

from livekit import rtc
from livekit.agents import (
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    cli,
    room_io,
)
from livekit.agents.voice.agent_session import DEFAULT_TTS_TEXT_TRANSFORMS
from livekit.agents.worker import ServerEnvOption

from .adapters.publisher import LiveKitRoomPublisher
from .brain import Bridge
from .brain.cloud import cloud_worker
from .factories.audio import prewarm_resampler
from .factories.tts import session_language
from .factories.vad import prewarm_vad
from .health import heartbeat_path, run_heartbeat, write_heartbeat
from .runtime import (
    AgentDeps,
    DataMessageRouter,
    Reconfigurator,
    apply_runtime_config,
    decode_data_message,
    resolve_identity_on_join,
)
from .runtime.action_feed import ActionFeed
from .runtime.away import USER_AWAY_SECONDS, PhoneAwayWatcher
from .runtime.defaults import placeholder_config
from .runtime.dispatch import DATA_STREAM_TOPIC, read_streamed_message
from .runtime.pipeline import create_agent_from_config
from .runtime.recovery import install_realtime_rescue
from .runtime.sip_call import owner_in_room, owner_on_call
from .runtime.thinking_sound import ThinkingSound
from .runtime.transcript_relay import TranscriptRelay
from .runtime.turn_metrics import TurnMetricsRelay
from .runtime.turn_taking import noise_cancellation_selector, session_turn_handling
from .runtime_bootstrap import fetch_runtime_config, resolve_kwami_id
from .session import create_session_state
from .settings import Settings, get_settings, set_settings
from .telemetry import configure_tracing
from .utils.logging import (
    bind_session_fields,
    configure_logging,
    get_logger,
    session_context,
)
from .utils.room import is_agent_participant, resolve_user_identity
from .utils.spoken import spoken_transform

logger = get_logger()

# Resolve credentials once, here, after load_dotenv has run. Everything
# downstream takes them from Settings rather than reading os.environ itself.
set_settings(Settings.from_env())
# Install the correlation filter (and JSON output when asked for) before the
# first line is written, so startup is correlated too.
configure_logging()
configure_tracing()
logger.info("Settings resolved: %s", get_settings().describe())

# A delegated task still running when the call ends is finished, not dropped
# (brain/bridge.py). on_session_end is where that waits, so it gets the time.
BRAIN_DRAIN_SECONDS = 840.0


def idle_runners() -> ServerEnvOption[int]:
    """Job runners kept warm: one in dev mode, LiveKit's own default in production.

    LiveKit keeps none warm in dev mode, which is how KWAMI runs on the PC: each call
    waited 1.3 s for its runner to start (VAD, resamplers, the imports above) with the
    user already speaking ("no warmed process available for job"). On Windows a runner
    is a thread, so one kept ready costs little.
    """
    default = getattr(AgentServer, "_default_num_idle_processes", None)
    prod = default.prod_default if isinstance(default, ServerEnvOption) else 4
    return ServerEnvOption(dev_default=1, prod_default=prod)


server = AgentServer(
    session_end_timeout=BRAIN_DRAIN_SECONDS + 60.0,
    num_idle_processes=idle_runners(),
)

#: Bridges by room, for `on_session_end`, which only receives the JobContext.
_bridges: dict[str, Bridge] = {}

# Strong reference to the heartbeat task: the loop holds only a weak one, and a
# collected heartbeat would read to the probe as a dead worker.
_heartbeat_task: asyncio.Task | None = None
#: The brain's cloud work thread, when this deployment runs one (KWAMI_CLOUD_WORKER).
_cloud_task: asyncio.Task | None = None


#: Imported on first use deep inside a call, where the import itself stalls the loop
#: that carries the audio: zep_cloud as the config arrives (0.6 s on the PC) and
#: claude_agent_sdk, which pulls in mcp and starlette, on the first navigate_to (2 s);
#: the HTTP/2 transport, which the Anthropic LLM's client loads as the session starts (0.36 s).
PREWARMED_IMPORTS: tuple[str, ...] = (
    "zep_cloud.client",
    "zep_cloud.core.serialization",
    "claude_agent_sdk",
    "httpcore._async.http2",
    "h2.connection",
)


def prewarm_imports(modules: tuple[str, ...] = PREWARMED_IMPORTS) -> list[str]:
    """Import what a call would otherwise import mid-sentence. Returns what loaded.

    A module that is not installed is skipped: each is an optional path, and the
    call that needs it reports its absence as it always did.
    """
    loaded = []
    for name in modules:
        try:
            importlib.import_module(name)
        except Exception as e:  # warm-up only: never take the worker down
            logger.debug("Not prewarmed: %s (%s)", name, e)
        else:
            loaded.append(name)
    return loaded


def prewarm(proc: JobProcess) -> None:
    """Prewarm soxr's FFT cache, the VAD model and slow imports before any session starts."""
    prewarm_resampler()
    proc.userdata["vad"] = prewarm_vad()
    prewarm_imports()


server.setup_fnc = prewarm


@server.on("worker_registered")
def _on_worker_registered(*_args: object) -> None:
    """Start reporting healthy once LiveKit has actually accepted this worker.

    This is the fact the container's health probe could not previously see. It
    answered "ok" whenever its own HTTP thread was alive, so a worker that was
    running but unregistered -- a dropped websocket, an auth loop -- looked
    identical to one taking calls.

    `worker_registered` fires again after a reconnect, so the guard keeps a
    single heartbeat task rather than stacking one per reconnection.
    """
    global _heartbeat_task

    write_heartbeat("registered")
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # The SDK emits this from inside the event loop, so in practice there is
        # always one. Handled rather than assumed: a worker that cannot start
        # its heartbeat should say so and keep serving calls, not raise inside
        # an event handler where the traceback goes nowhere useful.
        logger.warning("worker_registered fired outside the event loop; no heartbeat started")
        return
    _start_cloud_worker(loop)
    if _heartbeat_task is not None and not _heartbeat_task.done():
        return
    _heartbeat_task = loop.create_task(run_heartbeat(), name="health_heartbeat")
    logger.info("Health heartbeat started at %s", heartbeat_path())


def _start_cloud_worker(loop: asyncio.AbstractEventLoop) -> None:
    """Run the brain's cloud work thread beside the calls, once per process.

    It lives in the worker's own process, not in a job: a job ends with its call,
    and this has to keep going while the user's PC is off. A reconnect fires
    `worker_registered` again, so the guard keeps it single.
    """
    global _cloud_task

    if _cloud_task is not None and not _cloud_task.done():
        return
    worker = cloud_worker()
    if worker is None:
        return
    _cloud_task = loop.create_task(worker.run_forever(asyncio.Event()), name="brain_cloud")
    logger.info("Brain cloud work thread started as %s", worker.runner_id)


#: How long to wait for the app's config before asking for it, and how often.
CONFIG_REQUEST_AFTER_SECONDS = 4.0
CONFIG_REQUEST_ATTEMPTS = 3


async def _request_config_if_missing(state, room) -> None:
    """Ask the app to resend its config if it has not arrived.

    Telephony sessions (a kwami_id from the dispatch) get theirs from the API
    instead and never reach this.
    """
    publisher = LiveKitRoomPublisher(room)
    for attempt in range(CONFIG_REQUEST_ATTEMPTS):
        await asyncio.sleep(CONFIG_REQUEST_AFTER_SECONDS)
        if state.config_received:
            return
        logger.warning(
            "No config from the app after %.0fs; asking for it (attempt %d)",
            CONFIG_REQUEST_AFTER_SECONDS * (attempt + 1),
            attempt + 1,
        )
        await publisher.publish({"type": "config_request"})


async def _close_brain(ctx: JobContext) -> None:
    bridge = _bridges.pop(ctx.room.name, None)
    if bridge is not None:
        await bridge.close(timeout=BRAIN_DRAIN_SECONDS)


@server.rtc_session(agent_name=get_settings().agent_name, on_session_end=_close_brain)
async def entrypoint(ctx: JobContext) -> None:
    """Main entry point for Kwami agent sessions.

    Binds the room for the whole job before doing anything else. Every record
    emitted from here on carries it -- ours and the SDK's -- so one session can
    be pulled out of a worker serving many without grepping for a string that
    appeared in three lines out of several hundred.
    """
    with session_context(room=ctx.room.name):
        await _run_session(ctx)


async def _run_session(ctx: JobContext) -> None:
    """The session itself, inside the logging context bound above."""
    logger.info("Kwami session starting")

    # The room is NOT connected yet -- JobContext.room is populated by
    # session.start() below, so participants are resolved after that point.
    user_identity = None

    # Get prewarmed VAD
    vad = ctx.proc.userdata["vad"]

    # Create initial agent with default configuration.
    # Skip greeting -- this is a placeholder agent until the frontend sends
    # the real config via the "config" data message. The configured agent
    # will greet properly with the correct persona, voice, and memory.
    # Without an app (Console, phone) this IS the agent: its voice comes from
    # the KWAMI_DEFAULT_* secrets and the job metadata (runtime/defaults.py).
    config = placeholder_config(job_metadata=getattr(ctx.job, "metadata", None))
    initial_agent = create_agent_from_config(config, vad, skip_greeting=True)

    # Create session and state
    # Dependencies live on the session's userdata, which the framework threads
    # into every tool's RunContext. This is what replaces the ContextVar the
    # tools used to hunt the room through.
    settings = get_settings()
    deps = AgentDeps(settings=settings, room=ctx.room)
    deps.bridge = Bridge(
        keys=settings.provider_keys, tavily_key=settings.tavily_api_key, settings=settings
    )
    _bridges[ctx.room.name] = deps.bridge

    # Turn-taking tuned for Spanish: multilingual end-of-turn detection,
    # learned endpointing and early LLM generation (runtime/turn_taking.py).
    def reply_language() -> str:
        agent = state.current_agent
        return session_language(agent.kwami_config.voice) if agent is not None else ""

    session = AgentSession(
        userdata=deps,
        turn_handling=session_turn_handling(),
        # Hours, figures and links read as a person says them (utils/spoken.py).
        tts_text_transforms=[*DEFAULT_TTS_TEXT_TRANSFORMS, spoken_transform(reply_language)],
        # When the user counts as away; the phone hang-up below acts on it.
        user_away_timeout=USER_AWAY_SECONDS,
    )

    def build_agent(config, vad, memory=None, skip_greeting=False):
        """Build on the keys this user connected, and report those parts as theirs."""
        config.voice.user_keys = deps.bridge.voice_keys
        own_keys = deps.bridge.voice_key_providers
        state.usage_tracker.mark_own_keys(own_keys)
        logger.info("Voice on the user's own keys: %s", sorted(own_keys) or "none")
        return create_agent_from_config(config, vad, memory, skip_greeting=skip_greeting)

    state = create_session_state(
        initial_agent=initial_agent,
        user_identity=user_identity,
        room_name=ctx.room.name,
        vad=vad,
    )
    state.room = ctx.room
    initial_agent.room = ctx.room
    initial_agent.usage_tracker = state.usage_tracker

    # Lets the agent rebuild its own pipeline from inside a tool call, which is
    # what makes "switch to Claude" or "use the Cedar voice" answerable by doing
    # rather than by describing which panel to open.
    deps.reconfigure = Reconfigurator(
        state=state,
        vad=vad,
        create_agent_fn=build_agent,
    )

    # Usage tracking. `metrics_collected` is deprecated from livekit-agents 1.8;
    # this event carries the session's running totals per model instead.
    # A realtime model that dies for good moves the call to the standard
    # pipeline instead of closing it (runtime/recovery.py).
    install_realtime_rescue(session, state, vad, build_agent, LiveKitRoomPublisher(ctx.room))

    @session.on("session_usage_updated")
    def on_usage(event):
        state.usage_tracker.on_session_usage(event.usage)

    # Each reply's latency, per stage, to the app's Metrics panel
    # (runtime/turn_metrics.py). Session-wide: it outlives agent swaps.
    turn_metrics = TurnMetricsRelay(LiveKitRoomPublisher(ctx.room))
    session.on("conversation_item_added", turn_metrics.on_conversation_item_added)

    # Each turn's text to the browser as a `transcript` frame (runtime/transcript_relay.py).
    transcript = TranscriptRelay(LiveKitRoomPublisher(ctx.room))
    session.on("conversation_item_added", transcript.on_conversation_item_added)

    # Each tool call as it starts and ends, for the app's action log (runtime/action_feed.py).
    actions = ActionFeed(LiveKitRoomPublisher(ctx.room))
    session.on("tool_execution_updated", actions.on_tool_execution_updated)

    # Routing lives in runtime.dispatch so each branch is reachable from a test.
    router = DataMessageRouter(
        session=session,
        state=state,
        vad=vad,
        create_agent_fn=build_agent,
        room=ctx.room,
        # So a tool invoked from a data message reaches the same AgentDeps a
        # tool invoked from a model turn does.
        deps=deps,
    )

    state.user_keys_ready = deps.bridge.keys_ready

    def route(message: dict[str, Any]) -> None:
        try:
            router.handle(message)
        except Exception:
            logger.exception("Error handling data message")

    # Messages are handled in the order the app sent them. One too big for a data
    # packet comes as a text stream (DATA_STREAM_TOPIC) and takes a moment to read,
    # so what arrives meanwhile waits: an update handled before the full config
    # would be overwritten by the older values in it.
    inbox: asyncio.Queue[Any] = asyncio.Queue()
    reading: set[asyncio.Task[None]] = set()

    async def drain_inbox() -> None:
        while not inbox.empty():
            item = inbox.get_nowait()
            message = item if isinstance(item, dict) else await read_streamed_message(item)
            if message is not None:
                route(message)
        # Here and not when the task is done: a message between the two was left unread.
        reading.clear()

    def handle_data(data: rtc.DataPacket) -> None:
        message = decode_data_message(data.data)
        if message is None:
            return
        if reading:
            inbox.put_nowait(message)
        else:
            route(message)

    def handle_stream(reader: Any, _sender: str) -> None:
        inbox.put_nowait(reader)
        if not reading:
            task = asyncio.ensure_future(drain_inbox())
            reading.add(task)

    ctx.room.on("data_received", handle_data)
    ctx.room.register_text_stream_handler(DATA_STREAM_TOPIC, handle_stream)

    # Register cleanup for when the session ends
    ctx.add_shutdown_callback(state.cleanup)

    # A caller who goes quiet on the phone is asked once, then the line is
    # freed -- never while the brain is working for them (runtime/away.py).
    away = PhoneAwayWatcher(
        session,
        ctx.room,
        working=lambda: deps.bridge.working,
        end_call=ctx.delete_room,
    )

    @session.on("user_state_changed")
    def on_user_state(event):
        away.on_user_state_changed(event)

    async def _stop_away_watch() -> None:
        away.close()

    ctx.add_shutdown_callback(_stop_away_watch)

    # Telephony sessions get their persona from the Kwami API. Neither the id
    # resolution nor the fetch needs the session, so start the fetch NOW and
    # await it after the room is up: sequencing it after session.start() left
    # callers listening to a default-persona placeholder agent for as long as
    # the HTTP call took, up to KWAMI_API_TIMEOUT (30s by default).
    kwami_id = resolve_kwami_id(ctx)
    runtime_config_task: asyncio.Task | None = None
    if kwami_id:
        bind_session_fields(kwami_id=kwami_id)
        logger.info("Resolved telephony kwami_id: %s", kwami_id)
        runtime_config_task = state.spawn(
            fetch_runtime_config(kwami_id), name="fetch_runtime_config"
        )

    # Start the session
    await session.start(
        agent=initial_agent,
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                # Noise and background voices out before the VAD, the turn
                # detector, the STT or a realtime model hear them; otherwise
                # they read as the user talking and cut the agent off.
                noise_cancellation=noise_cancellation_selector(
                    lambda: (
                        state.current_agent.kwami_config.voice
                        if state.current_agent is not None
                        else None
                    )
                ),
                # The browser already levels the microphone. A second gain
                # stage here lifted the room's noise floor in every pause --
                # exactly the audio that trips the VAD.
                auto_gain_control=False,
            ),
            audio_output=True,
            # The camera or a shared screen, when the app publishes one, goes
            # to a realtime model that can see (Gemini Live): the "Audio +
            # Video" mode. A standard pipeline ignores it.
            video_input=True,
        ),
    )

    deps.bridge.attach(session, LiveKitRoomPublisher(ctx.room))

    # A soft keyboard while the agent thinks, if the user switched it on in the
    # Enhancements panel; read live, so it applies from the next turn.
    thinking_sound = ThinkingSound(
        lambda: bool(
            state.current_agent is not None
            and state.current_agent.kwami_config.voice.thinking_sound
            # Answers shown on screen only (runtime/voice_command.py): no sound either.
            and session.output.audio_enabled
        )
    )
    thinking_sound.attach(ctx.room, session)

    @session.on("agent_state_changed")
    def on_agent_state(event):
        thinking_sound.on_agent_state_changed(event)

    ctx.add_shutdown_callback(thinking_sound.aclose)

    # Now that the room is connected, the participant list is real.
    participant_identity = resolve_user_identity(ctx.room)
    if not state.user_identity:
        state.user_identity = participant_identity
    # The app's token names the participant after the Supabase user. The
    # brain's ledger and file uploads are keyed on it.
    # On a phone line the identity is a SIP one; the owner calling, as the API
    # vouched for it, is the owner, and may ask for what they could from the app.
    deps.bridge.set_user(owner_in_room(ctx.room) or participant_identity or "")
    logger.info(
        "Room connected with %d remote participant(s); user identity: %s",
        len(ctx.room.remote_participants),
        state.user_identity or "<unresolved>",
    )

    @ctx.room.on("participant_connected")
    def on_participant_connected(participant) -> None:
        # A human can join after the agent; without this the session would
        # finish with no user_identity and its usage would never be billed.
        resolve_identity_on_join(state, participant)
        if not is_agent_participant(participant):
            deps.bridge.set_user(owner_on_call(participant) or participant.identity or "")

    await apply_runtime_config(
        session,
        state,
        vad,
        build_agent,
        runtime_config_task,
        kwami_id,
    )

    logger.info("Kwami session started")

    # The app's config can be lost if it was sent before this agent was in the
    # room. Rather than talk as the placeholder, ask for it again.
    if not kwami_id:
        state.spawn(_request_config_if_missing(state, ctx.room), name="config_request")


if __name__ == "__main__":  # pragma: no cover - process entry point
    cli.run_app(server)
