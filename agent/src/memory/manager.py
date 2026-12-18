"""Kwami Memory Manager - Main orchestrator for Zep memory operations.

Handles client lifecycle, message persistence (with proper batching),
context retrieval, and delegates to specialized modules for ontology,
search, and context formatting.

Key improvements over monolithic memory.py:
- Messages include the `name` field for better graph construction
- User + assistant messages are batched in a single add_messages call
- Uses `ignore_roles=["assistant"]` to prevent assistant entity pollution
- Context templates for structured retrieval
- Proper edge source/target constraints (via ontology module)
"""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from ..constants import Timeouts
from ..domain import KwamiMemoryConfig
from .context import (
    ContextBudget,
    LastConversation,
    MemoryContext,
    budget_for,
    get_context,
    load_last_conversation,
    setup_shared_template,
)
from .gate import work_line, worth_extracting
from .ontology import configure_ontology
from .search import (
    get_entities_by_type,
    get_user_name,
    recall,
)
from .utils import get_zep_imports, logger, redacted

if TYPE_CHECKING:
    from zep_cloud.client import AsyncZep


#: Stamped on the Zep user's metadata once the default ontology is applied, so
#: later sessions know not to apply it again. Bump it when the default entity or
#: edge types change, and every graph still on the old defaults is updated on
#: its next session. The value "custom" means the user set their own ontology in
#: the panel, which is never overwritten.
ONTOLOGY_METADATA_KEY = "kwami_ontology"
ONTOLOGY_VERSION = "2026-11-2"
CUSTOM_ONTOLOGY = "custom"

# What this worker process has already done, so a user's second session -- or
# a reconnect -- does not pay for it again. Sets of Zep user ids and template ids.
_ONTOLOGY_SETTLED: set[str] = set()
_TEMPLATES_READY: set[str] = set()

#: Exchanges between refreshes of the memory block while a session runs.
REFRESH_EVERY_EXCHANGES = 3


class KwamiMemory:
    """Memory manager for a single Kwami instance.

    Handles all Zep interactions for persistent memory, including:
    - User and session management
    - Message persistence with batching and name attribution
    - Context retrieval via templates
    - Knowledge graph ontology configuration
    - Entity and fact search
    """

    def __init__(
        self,
        config: KwamiMemoryConfig,
        kwami_id: str,
        kwami_name: str = "Kwami",
        usage_tracker=None,
    ):
        self.config = config
        self.kwami_id = kwami_id
        self.kwami_name = kwami_name
        self._usage_tracker = usage_tracker
        self._client: AsyncZep | None = None
        # Empty until initialize() runs. Not Optional: every Zep call takes a
        # str, and the "not set yet" state is expressed by the public
        # properties below rather than by threading None through 14 call sites.
        self._user_id: str = ""
        self._session_id: str = ""
        self._initialized = False
        self._template_id: str | None = None

        # Message batching: buffer user message to send with assistant response
        self._pending_user_message: tuple[str, str | None] | None = None

        # Cached user name (avoid repeated lookups)
        self._cached_user_name: str | None = None
        # Writes that must not hold up a reply, kept so they are not collected.
        self._background: set[asyncio.Task] = set()

        # Whether this session's thread exists in Zep yet; it is created with
        # the first write, under the lock so two writes cannot both create it.
        self._thread_ready = False
        self._thread_lock = asyncio.Lock()

        # The previous session's ending, read once per session.
        self._last_conversation: LastConversation | None = None
        self._last_conversation_loaded = False
        # Exchanges written to this session's thread, and whether the memory
        # block in the prompt is due to be read again.
        self._exchanges = 0
        self._refresh_due = False

    # ========================================================================
    # Properties
    # ========================================================================

    @property
    def is_enabled(self) -> bool:
        """Check if memory is enabled and configured."""
        return self.config.enabled and bool(self.config.api_key)

    @property
    def is_initialized(self) -> bool:
        """Check if memory has been initialized."""
        return self._initialized

    @property
    def user_id(self) -> str | None:
        """The Zep user ID, or None before initialize() has assigned one."""
        return self._user_id or None

    @property
    def session_id(self) -> str | None:
        """The Zep thread ID, or None before initialize() has assigned one."""
        return self._session_id or None

    @property
    def budget(self) -> ContextBudget:
        """How much memory the retrieval preset puts in the prompt.

        Read from the config each time: a live config update changes the knob.
        """
        return budget_for(self.config.max_context_messages, self.config.include_facts)

    def set_usage_tracker(self, usage_tracker) -> None:
        """Attach the shared session usage tracker."""
        self._usage_tracker = usage_tracker

    def _record_usage(self, model_id: str, units_used: float = 1.0) -> None:
        """Record a billable Zep operation when tracking is enabled."""
        if self._usage_tracker:
            self._usage_tracker.record_external_usage(
                "memory",
                model_id,
                units_used=units_used,
                request_count=1,
            )

    # ========================================================================
    # Initialization
    # ========================================================================

    async def initialize(self) -> bool:
        """Initialize the Zep client and ensure user/session exist.

        Returns:
            True if initialization succeeded, False otherwise.
        """
        if not self.is_enabled:
            logger.warning("Memory is disabled or API key not configured")
            return False

        if not self.config.user_id and self.kwami_id in ("", "default"):
            # "kwami_default" is a graph every id-less session would share.
            logger.warning("Memory needs a per-kwami user id; not initializing")
            return False

        AsyncZep, _, _ = get_zep_imports()
        if AsyncZep is None:
            logger.error("zep_cloud not available, disabling memory")
            return False

        try:
            # Without an explicit timeout the SDK waits 60s per call, on the
            # critical path before the greeting.
            self._client = AsyncZep(
                api_key=self.config.api_key,
                timeout=Timeouts.ZEP_REQUEST,
            )
            self._user_id = self.config.user_id or f"kwami_{self.kwami_id}"

            record = await self._ensure_user_exists(self._client)
            # A name the user gave before is on their Zep record: no graph
            # search is needed to greet them by it.
            first_name = getattr(record, "first_name", None) if record is not None else None
            if isinstance(first_name, str) and first_name.strip():
                self._cached_user_name = first_name.strip()

            # The thread is created with the first message, not here: a session
            # that ends before anything is said (a reconnect, a dropped call)
            # left an empty thread behind -- the live project is full of them --
            # and paid two Zep round trips for it before the greeting.
            self._session_id = (
                self.config.session_id or f"session_{self._user_id}_{uuid.uuid4().hex[:8]}"
            )

            if self.config.configure_ontology:
                await self._ensure_ontology(self._client, record)

            self._template_id = await self._ensure_template(self._client)

            self._initialized = True
            logger.info(
                "Memory initialized for Kwami '%s' (user: %s, session: %s)",
                self.kwami_name,
                self._user_id,
                self._session_id,
            )
            return True

        except Exception as e:
            logger.error("Failed to initialize memory: %s", e)
            self._initialized = False
            return False

    async def _ensure_user_exists(self, client: AsyncZep) -> Any:
        """Create user in Zep if it doesn't exist.

        The Zep "user" represents the HUMAN user, not the AI assistant.

        Returns the existing record, or None when the user was just created (or
        created by a concurrent session) and so has no metadata or name yet.
        """
        try:
            record = await client.user.get(self._user_id)
            logger.debug("User %s already exists", self._user_id)
            return record
        except Exception:
            try:
                await client.user.add(
                    user_id=self._user_id,
                    metadata={
                        "kwami_id": self.kwami_id,
                        "assistant_name": self.kwami_name,
                        "created_at": datetime.now(UTC).isoformat(),
                    },
                )
                self._record_usage("zep/create_user")
                logger.info("Created Zep user: %s", self._user_id)
                return None
            except Exception as e:
                error_msg = str(e).lower()
                if "400" in error_msg and "already exists" in error_msg:
                    logger.info("User %s already exists (race condition)", self._user_id)
                    return None
                logger.error("Failed to create user %s: %s", self._user_id, e)
                raise

    async def _ensure_ontology(self, client: AsyncZep, record: Any) -> None:
        """Apply the default ontology once per version, never over a custom one.

        This ran `set_ontology` on every session start: a Zep round trip before
        the greeting each time, and a replace that silently threw away any
        ontology the user had set for this kwami in the memory panel. Now the
        user's Zep metadata records which defaults were applied, and this worker
        remembers users it has already checked.
        """
        if self._user_id in _ONTOLOGY_SETTLED:
            return
        metadata = dict(getattr(record, "metadata", None) or {}) if record is not None else {}
        if metadata.get(ONTOLOGY_METADATA_KEY) in (ONTOLOGY_VERSION, CUSTOM_ONTOLOGY):
            _ONTOLOGY_SETTLED.add(self._user_id)
            return
        if not await configure_ontology(client, self._user_id):
            return
        metadata[ONTOLOGY_METADATA_KEY] = ONTOLOGY_VERSION
        try:
            await client.user.update(user_id=self._user_id, metadata=metadata)
        except Exception as e:
            # Applied but not stamped: the next session applies it again, which
            # is the old behaviour, not a failure.
            logger.warning("Could not record the ontology version for %s: %s", self._user_id, e)
            return
        _ONTOLOGY_SETTLED.add(self._user_id)

    async def _ensure_template(self, client: AsyncZep) -> str | None:
        """The context template of the current budget, set up once per worker.

        One template per budget, shared by every user, rather than an identical
        one per user id.
        """
        template_id = self.budget.template_id
        if template_id in _TEMPLATES_READY:
            return template_id
        ready = await setup_shared_template(client, self.budget)
        if ready:
            _TEMPLATES_READY.add(ready)
        return ready

    async def _ensure_thread(self) -> bool:
        """Make sure this session's thread exists before writing to it."""
        client = self._client
        if client is None:
            return False
        # Every exit returns inside the block: Python 3.11 attributes the
        # with-statement's own exit to its first line, so a fall-through arc
        # out of it is reported as never taken.
        async with self._thread_lock:
            if self._thread_ready:
                return True
            try:
                await self._ensure_session_exists(client)
            except Exception:
                return False
            self._thread_ready = True
            return True

    async def _ensure_session_exists(self, client: AsyncZep) -> None:
        """Create thread (session) in Zep if it doesn't exist."""
        try:
            await client.thread.get(thread_id=self._session_id)
            logger.debug("Thread %s already exists", self._session_id)
        except Exception:
            try:
                await client.thread.create(
                    thread_id=self._session_id,
                    user_id=self._user_id,
                )
                self._record_usage("zep/create_thread")
                logger.info("Created Zep thread: %s", self._session_id)
            except Exception as e:
                logger.error("Failed to create thread %s: %s", self._session_id, e)
                raise

    # ========================================================================
    # Message Handling
    # ========================================================================

    async def buffer_user_message(self, content: str, name: str | None = None) -> None:
        """Buffer a user message to be sent with the next assistant response.

        This implements Zep's recommended pattern of sending both user and
        assistant messages together in a single add_messages call, which
        produces significantly better graph construction.

        If there's already a buffered message (e.g., user spoke twice without
        agent response), the previous message is flushed first.

        Args:
            content: The user's message content.
            name: The user's real name (improves graph construction).
        """
        if not self._initialized or not self._client:
            return

        if not content or not content.strip():
            return

        # Flush any existing buffered message first
        if self._pending_user_message:
            await self._flush_pending_message()

        self._pending_user_message = (content.strip(), name)
        logger.debug("Buffered user message: %s", redacted(content))

    async def add_exchange(
        self,
        assistant_content: str,
        assistant_name: str | None = None,
        tools: Sequence[str] = (),
    ) -> None:
        """Send buffered user message + assistant response as a batch.

        This is the PRIMARY method for adding messages to memory.
        It implements Zep's recommended pattern:
        1. Sends both messages in a single API call
        2. Includes the `name` field for better entity extraction
        3. Uses `ignore_roles=["assistant"]` so assistant messages provide
           context but don't create graph entities

        A user turn that holds nothing lasting -- noise the assistant did not
        understand, or an errand it ran a tool for -- is ignored too: it stays in
        the thread for the history and the next session, out of the graph (see
        `gate.worth_extracting`).

        Args:
            assistant_content: The assistant's response content.
            assistant_name: The assistant's display name.
            tools: Names of the tools the response called.
        """
        if not self._initialized or not self._client:
            return

        _, ZepMessage, _ = get_zep_imports()
        if ZepMessage is None:
            return

        messages = []
        user_name = self._cached_user_name or "User"
        assistant_name = assistant_name or self.kwami_name
        now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        ignore_roles = ["assistant"]

        # Add buffered user message
        if self._pending_user_message:
            content, name = self._pending_user_message
            if not worth_extracting(content, assistant_content, tools):
                ignore_roles = ["user", "assistant"]
            messages.append(
                ZepMessage(
                    role="user",
                    content=content,
                    name=name or user_name,
                    created_at=now,
                )
            )
            self._pending_user_message = None

        # Add assistant message
        if assistant_content and assistant_content.strip():
            messages.append(
                ZepMessage(
                    role="assistant",
                    content=assistant_content.strip(),
                    name=assistant_name,
                    created_at=now,
                )
            )

        if not messages:
            return
        if not await self._ensure_thread():
            logger.error("No thread to store %s messages in; they are lost", len(messages))
            return

        try:
            await self._client.thread.add_messages(
                thread_id=self._session_id,
                messages=messages,
                ignore_roles=ignore_roles,
            )
            self._record_usage("zep/add_messages")
            self._exchanges += 1
            # The first exchange moves recall from the last session onto this
            # one; after that, every few exchanges as the talk moves on.
            if self._exchanges == 1 or self._exchanges % REFRESH_EVERY_EXCHANGES == 0:
                self._refresh_due = True
            logger.debug(
                "Added %s messages to memory (user: %s, assistant: %s)",
                len(messages),
                user_name,
                assistant_name,
            )
        except Exception as e:
            import traceback

            logger.error(
                f"Failed to add messages to memory: {type(e).__name__}: {e}\n"
                f"Messages count: {len(messages)}\n"
                f"Traceback: {traceback.format_exc()}"
            )

    async def add_message(self, role: str, content: str, name: str | None = None) -> None:
        """Add a single message to memory.

        For best results, prefer buffer_user_message() + add_exchange()
        for conversation turns. This method is for standalone messages
        (e.g., system messages, facts).

        Args:
            role: Message role - 'user', 'assistant', or 'system'.
            content: Message content.
            name: Speaker's name (important for graph construction).
        """
        if not self._initialized or not self._client:
            return

        if not content or not content.strip():
            return

        try:
            _, ZepMessage, _ = get_zep_imports()
            if ZepMessage is None:
                return

            role = role.lower().strip()
            if role not in ("user", "assistant", "system"):
                logger.warning("Unknown role '%s', defaulting to 'user'", role)
                role = "user"

            # Determine the name for the message
            if not name:
                if role == "user":
                    name = self._cached_user_name or "User"
                elif role == "assistant":
                    name = self.kwami_name
                else:
                    name = "System"

            now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            message = ZepMessage(
                role=role,
                content=content.strip(),
                name=name,
                created_at=now,
            )

            # Use ignore_roles for assistant messages
            ignore_roles = ["assistant"] if role != "system" else None

            if not await self._ensure_thread():
                logger.error("No thread to store a %s message in", role)
                return
            await self._client.thread.add_messages(
                thread_id=self._session_id,
                messages=[message],
                ignore_roles=ignore_roles,
            )
            self._record_usage("zep/add_messages")

            logger.debug("Added %s message to memory: %s", role, redacted(content))

        except Exception as e:
            import traceback

            logger.error(
                f"Failed to add message to memory: {type(e).__name__}: {e}\n"
                f"Role: {role}, Content length: {len(content)}\n"
                f"Traceback: {traceback.format_exc()}"
            )

    async def _flush_pending_message(self) -> None:
        """Flush a buffered user message without an assistant response.

        Called when a new user message arrives before the previous one
        was paired with an assistant response.
        """
        if not self._pending_user_message:
            return

        content, name = self._pending_user_message
        self._pending_user_message = None

        # Reached from close(), which can run after a failed initialize() -- so
        # unlike the other write paths this one cannot assume a client exists.
        client = self._client
        if client is None:
            return

        _, ZepMessage, _ = get_zep_imports()
        if ZepMessage is None:
            return

        try:
            user_name = name or self._cached_user_name or "User"
            now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            message = ZepMessage(
                role="user",
                content=content,
                name=user_name,
                created_at=now,
            )
            if not await self._ensure_thread():
                logger.warning("No thread to flush a pending message into")
                return
            await client.thread.add_messages(
                thread_id=self._session_id,
                messages=[message],
            )
            self._record_usage("zep/add_messages")
            logger.debug("Flushed pending user message: %s", redacted(content))
        except Exception as e:
            logger.warning("Failed to flush pending message: %s", e)

    async def add_fact(self, fact: str) -> None:
        """Write a fact about the user straight into their graph.

        This used to be a system message in the conversation thread ("Important
        information learned: ..."), so every remembered fact also became a line
        of the transcript -- in the middle of the conversation history the
        panel shows. `graph.add` hands the text to the same extraction without
        touching the thread.

        Args:
            fact: The fact to add (e.g., "User's name is Alex").
        """
        if not self._initialized or not self._client:
            return
        if not fact or not fact.strip():
            return
        await self._client.graph.add(
            user_id=self._user_id,
            type="text",
            data=fact.strip(),
            source_description=f"Asked to remember by {self.kwami_name}",
        )
        self._record_usage("zep/add_fact")
        logger.debug("Added fact to the graph: %s", redacted(fact))

    async def add_work_done(
        self, title: str, result: str, finished_at: str = "", language: str = ""
    ) -> None:
        """Keep one line in the graph for a job the assistant finished for the user.

        The result reaches the user in the assistant's own voice, and assistant
        turns are kept out of extraction, so finished work left no memory at
        all: asked a day later what the report said, the assistant had nothing.
        One compact line per job -- what, when, the key result -- instead.
        Never raises: the journal is a side effect of work already delivered.
        """
        if not self._initialized or not self._client or not title.strip():
            return
        line = work_line(
            assistant=self.kwami_name,
            user=self._cached_user_name,
            date=(finished_at or datetime.now(UTC).isoformat())[:10],
            title=title,
            result=result,
            language=language,
        )
        try:
            await self._client.graph.add(
                user_id=self._user_id,
                type="text",
                data=line,
                source_description=f"Work journal of {self.kwami_name}",
            )
        except Exception as e:
            logger.warning("Could not add finished work to memory: %s", e)
            return
        self._record_usage("zep/add_fact")
        logger.debug("Added finished work to the graph: %s", redacted(line))

    # ========================================================================
    # Context Retrieval
    # ========================================================================

    def take_refresh_due(self) -> bool:
        """Whether the prompt's memory block should be read again; clears it."""
        due, self._refresh_due = self._refresh_due, False
        return due

    async def last_conversation(self) -> LastConversation | None:
        """The end of the most recent earlier session, read once per session."""
        if not self._last_conversation_loaded and self._client is not None:
            self._last_conversation = await load_last_conversation(
                self._client,
                self._user_id,
                self._session_id,
                self.config.max_context_messages,
            )
            self._last_conversation_loaded = True
        return self._last_conversation

    async def get_context(self) -> MemoryContext:
        """Get memory context for LLM injection.

        Until this session has an exchange of its own, its thread is empty, and
        Zep's context for an empty thread has nothing to be relevant to. So the
        context is asked relative to the last session that had one, and that
        session's ending comes along -- what the user and the kwami were in the
        middle of when they last spoke.

        Returns:
            MemoryContext with summary, facts, entities, and recent messages.
        """
        if not self._initialized or not self._client:
            return MemoryContext()

        try:
            budget = self.budget
            template_id = await self._ensure_template(self._client)
            last = await self.last_conversation()
            on_last = last is not None and self._exchanges == 0
            context = await get_context(
                client=self._client,
                user_id=self._user_id,
                session_id=last.thread_id if on_last and last else self._session_id,
                template_id=template_id,
                kwami_name=self.kwami_name,
                max_messages=self.config.max_context_messages,
                min_relevance=self.config.min_fact_relevance,
                include_facts=self.config.include_facts,
                budget=budget,
                recent_messages=last.messages if on_last and last else None,
            )
            if last is not None:
                context.last_conversation = last.messages
                context.last_conversation_at = last.ended_at
            # Same rule as graph search: get_context swallows its own errors
            # and returns an empty context, so bill only on a real result.
            if context.has_content():
                self._record_usage("zep/get_context")
            return context
        except Exception as e:
            logger.error("Failed to get memory context: %s", e)
            return MemoryContext()

    # ========================================================================
    # Search
    # ========================================================================

    async def search(self, query: str, limit: int = 5) -> list[dict]:
        """Search memory for relevant context.

        Args:
            query: Search query.
            limit: Maximum number of results.

        Returns:
            List of search results with content and score.
        """
        if not self._initialized or not self._client:
            return []
        results = await recall(self._client, self._user_id, query, limit)
        # Bill only when the call produced something. The search helper swallows
        # its own exceptions and returns [], so an unconditional record here
        # charged the user for calls that never reached Zep.
        if results:
            self._record_usage("zep/graph_search")
        return results

    async def get_entities_by_type(
        self,
        entity_type: str,
        limit: int = 20,
    ) -> list[dict]:
        """Get all entities of a specific type.

        Args:
            entity_type: The entity type name.
            limit: Maximum number of results.

        Returns:
            List of entities of the specified type.
        """
        if not self._initialized or not self._client:
            return []
        return await get_entities_by_type(self._client, self._user_id, entity_type, limit)

    async def get_user_name(self) -> str | None:
        """Get the user's name from the knowledge graph.

        Caches the result after the first successful lookup.

        Returns:
            The user's name if found, None otherwise.
        """
        if self._cached_user_name:
            return self._cached_user_name

        if not self._initialized or not self._client:
            return None

        try:
            name = await get_user_name(self._client, self._user_id, self.kwami_name)
            self._record_usage("zep/get_user_name")
            if name:
                self._cached_user_name = name
                self._in_background(self._store_user_name(name))
            return name
        except Exception as e:
            logger.debug("Could not get user name: %s", e)
            return None

    def set_user_name(self, name: str) -> None:
        """Manually set the cached user name.

        Useful when the user introduces themselves in conversation. The name is
        also written to the user's Zep record, in the background.

        Args:
            name: The user's name.
        """
        self._cached_user_name = name
        if self._initialized and self._client is not None:
            self._in_background(self._store_user_name(name))

    async def _store_user_name(self, name: str) -> None:
        """Keep the name on the user's Zep record.

        Zep names the user's own node in the graph after the record's first
        name, so this ties "the user" and the name they go by into one entity
        instead of two -- and the next session reads it with the record it
        already fetches, instead of searching the graph for it.
        """
        client = self._client
        if client is None:
            return
        try:
            await client.user.update(user_id=self._user_id, first_name=name)
        except Exception as e:
            logger.debug("Could not store the user's name on their Zep record: %s", e)

    def _in_background(self, coro: Any) -> None:
        try:
            task = asyncio.get_running_loop().create_task(coro)
        except RuntimeError:
            coro.close()
            return
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    # ========================================================================
    # Session Management
    # ========================================================================

    async def _aclose_client(self) -> None:
        """Release the Zep client's underlying HTTP connection pool."""
        client = self._client
        if client is None:
            return
        for closer in ("aclose", "close"):
            fn = getattr(client, closer, None)
            if callable(fn):
                result = fn()
                if hasattr(result, "__await__"):
                    await result
                return
        httpx_client = getattr(getattr(client, "_client_wrapper", None), "httpx_client", None)
        if httpx_client is not None and hasattr(httpx_client, "aclose"):
            await httpx_client.aclose()

    async def close(self) -> None:
        """Close the Zep client connection.

        Flushes any pending messages before closing.
        """
        # Flush any pending user message
        if self._pending_user_message:
            with contextlib.suppress(Exception):
                await self._flush_pending_message()

        if self._client:
            # AsyncZep exposes neither close() nor aclose(); the pool lives on
            # the wrapped httpx client. The old `await self._client.close()`
            # raised AttributeError into a bare `except: pass`, so every agent
            # reconfiguration leaked a connection pool.
            try:
                await self._aclose_client()
            except Exception as e:
                logger.warning("Failed to close Zep client cleanly: %s", e)
            self._client = None
        self._initialized = False
        logger.debug("Memory client closed")


async def create_memory(
    config: KwamiMemoryConfig,
    kwami_id: str,
    kwami_name: str = "Kwami",
    usage_tracker=None,
) -> KwamiMemory | None:
    """Factory function to create and initialize a KwamiMemory instance.

    Args:
        config: Memory configuration.
        kwami_id: Unique identifier for the Kwami.
        kwami_name: Display name for the Kwami.

    Returns:
        Initialized KwamiMemory instance, or None if initialization fails.
    """
    memory = KwamiMemory(config, kwami_id, kwami_name, usage_tracker=usage_tracker)

    if not memory.is_enabled:
        logger.info("Memory disabled for Kwami '%s'", kwami_name)
        return None

    if await memory.initialize():
        return memory

    return None
