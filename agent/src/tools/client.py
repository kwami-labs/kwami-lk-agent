"""Client-side tool management for Kwami agent."""

import asyncio
import json
import uuid
from typing import TYPE_CHECKING, Any

from livekit import rtc
from livekit.agents import RunContext, function_tool
from livekit.agents.voice.agent import find_function_tools

from ..runtime.container import room_from_context
from ..utils.logging import get_logger
from ..utils.validation import normalize_parameters, validate_tool_definition

if TYPE_CHECKING:
    from ..agent import KwamiAgent

logger = get_logger("client_tools")


# A client tool result goes verbatim into the LLM context. At 4000 a page of mail or a
# Notion document arrived in half.
MAX_CLIENT_TOOL_RESULT_CHARS = 8000

#: How long the app has to run a client tool and answer.
CLIENT_TOOL_TIMEOUT_SECONDS = 30.0

#: The RPC method an app registers to run client tools.
CLIENT_TOOL_RPC_METHOD = "kwami.client_tool"
#: The participant attribute an app sets, to this value, once that method is
#: registered. Without it, tool calls go over the data channel as before, so an
#: older app never waits on an RPC it does not know.
CLIENT_TOOL_RPC_ATTRIBUTE = "kwami.client_tools"
CLIENT_TOOL_RPC_VALUE = "rpc"

#: RPC failures that mean "this call cannot go by RPC", not "the tool failed".
RPC_FALLBACK_CODES = frozenset(
    {
        rtc.RpcError.ErrorCode.UNSUPPORTED_METHOD,
        rtc.RpcError.ErrorCode.UNSUPPORTED_SERVER,
        rtc.RpcError.ErrorCode.UNSUPPORTED_VERSION,
        rtc.RpcError.ErrorCode.REQUEST_PAYLOAD_TOO_LARGE,
    }
)


def rpc_destination(room: Any) -> str | None:
    """The identity of the app that takes client tools by RPC, if one is in the room."""
    participants = getattr(room, "remote_participants", None) or {}
    for participant in participants.values():
        attributes = getattr(participant, "attributes", None) or {}
        if attributes.get(CLIENT_TOOL_RPC_ATTRIBUTE) == CLIENT_TOOL_RPC_VALUE:
            return getattr(participant, "identity", None) or None
    return None


def _cap(text: str) -> str:
    """Bound a client-supplied string before it reaches the LLM."""
    if len(text) <= MAX_CLIENT_TOOL_RESULT_CHARS:
        return text
    dropped = len(text) - MAX_CLIENT_TOOL_RESULT_CHARS
    return f"{text[:MAX_CLIENT_TOOL_RESULT_CHARS]}\n... [truncated, {dropped} more characters]"


class ClientToolManager:
    """Manages dynamic tools that are executed on the client side.

    This class handles:
    - Registration of client-defined tools
    - Forwarding tool calls to the client via data channel
    - Handling tool results from the client
    """

    def __init__(self, kwami_agent: "KwamiAgent | None"):
        """Initialize the client tool manager.

        Args:
            kwami_agent: The KwamiAgent instance (needed to access the room for sending data)
        """
        self.agent = kwami_agent
        self.pending_calls: dict[str, asyncio.Future] = {}
        self.registered_tools: list[dict[str, Any]] = []
        self._tools: list[Any] = []

    def register_client_tools(self, tool_definitions: list[Any] | None) -> None:
        """Register tools defined in configuration for the LLM.

        Args:
            tool_definitions: List of tool definition dictionaries.
        """
        if not tool_definitions:
            return

        # A name the model already has -- one of the agent's own tools, or a client
        # tool sent twice (a webhook and an MCP tool both called `weather`) -- makes
        # the framework raise "duplicate function name" while building the agent, so
        # the config is never applied and the session keeps its placeholder. The
        # first one wins; the rest are skipped with a warning.
        taken = self._builtin_names() | {
            entry.get("function", entry).get("name") for entry in self.registered_tools
        }
        for tool_def in tool_definitions:
            # Validate tool definition
            if not isinstance(tool_def, dict) or not validate_tool_definition(tool_def):
                continue

            # Handle different formats
            func_def = tool_def.get("function", tool_def)
            tool_name = func_def.get("name")
            if tool_name in taken:
                logger.warning(
                    "Client tool %r skipped: the model already has a tool of that name",
                    tool_name,
                )
                continue
            taken.add(tool_name)
            description = func_def.get("description", "")
            parameters = func_def.get("parameters", {})

            logger.info("Registering client tool: %s", tool_name)

            # Create the tool using function_tool with raw_schema
            tool = self._create_client_tool(tool_name, description, parameters)
            self._tools.append(tool)
            self.registered_tools.append(tool_def)

    def _builtin_names(self) -> set[str]:
        """The names of the agent's own function tools, which a client tool cannot take."""
        if self.agent is None:
            return set()
        try:
            tools = find_function_tools(type(self.agent))
        except Exception:  # an agent stand-in in a test, or a framework change
            return set()
        return {tool.info.name for tool in tools}

    def _create_client_tool(
        self,
        tool_name: str,
        description: str,
        parameters: dict,
    ) -> Any:
        """Create a function tool that forwards calls to the client.

        Args:
            tool_name: The name of the tool.
            description: Tool description for the LLM.
            parameters: JSON schema for tool parameters.

        Returns:
            A function_tool decorated handler.
        """
        # Build the raw schema for the tool
        raw_schema = {
            "type": "function",
            "name": tool_name,
            "description": description,
            "parameters": normalize_parameters(parameters),
        }

        # Create the handler function that will be called when the tool is invoked
        async def tool_handler(raw_arguments: dict, context: RunContext) -> str:
            tool_call_id = str(uuid.uuid4())
            logger.info(
                "Calling client tool '%s' (id: %s) args: %s", tool_name, tool_call_id, raw_arguments
            )

            room = (
                room_from_context(None, getattr(self.agent, "room", None))
                or (getattr(context, "room", None) if context else None)
                or getattr(self.agent, "room", None)
            )

            # Check room connection
            if not room:
                logger.error(
                    "Cannot call client tool: No room connection "
                    "(current_room=%s, context_room=%s, agent_room=%s)",
                    room_from_context(None, getattr(self.agent, "room", None)) is not None,
                    getattr(context, "room", None) is not None if context else False,
                    getattr(self.agent, "room", None) is not None,
                )
                return "Error: Agent not connected to room"

            caller = rpc_destination(room)
            if caller is not None:
                answer = await self._call_over_rpc(
                    room, caller, tool_name, tool_call_id, raw_arguments
                )
                if answer is not None:
                    return answer
            return await self._call_over_data_channel(room, tool_name, tool_call_id, raw_arguments)

        # Create the function tool using the raw_schema approach
        return function_tool(tool_handler, raw_schema=raw_schema)

    async def _call_over_rpc(
        self,
        room: Any,
        caller: str,
        tool_name: str,
        tool_call_id: str,
        raw_arguments: dict,
    ) -> str | None:
        """Ask the app to run the tool as an RPC; None means "use the data channel".

        An RPC is a request with its own answer, error and deadline, delivered to
        one participant: what the `tool_call`/`tool_result` pair rebuilt by hand
        with a dict of futures, broadcast to the whole room.
        """
        payload = json.dumps(
            {"toolCallId": tool_call_id, "name": tool_name, "arguments": raw_arguments}
        )
        try:
            response = await room.local_participant.perform_rpc(
                destination_identity=caller,
                method=CLIENT_TOOL_RPC_METHOD,
                payload=payload,
                response_timeout=CLIENT_TOOL_TIMEOUT_SECONDS,
            )
        except rtc.RpcError as e:
            if e.code in RPC_FALLBACK_CODES:
                # An app that advertised RPC but cannot take this call (an older
                # build mid-reload, a payload over the RPC limit): the data
                # channel still reaches it.
                logger.info(
                    "Client tool '%s' over RPC refused (%s); using the data channel",
                    tool_name,
                    e.code,
                )
                return None
            if e.code == rtc.RpcError.ErrorCode.RESPONSE_TIMEOUT:
                logger.warning("Tool call timed out: %s (%s)", tool_name, tool_call_id)
                return "Error: Tool execution timed out"
            return _cap(f"Error from client: {e.message}")
        except Exception as e:
            logger.exception("Error executing client tool over RPC")
            return f"Error executing tool: {e!s}"
        return _cap(response or "")

    async def _call_over_data_channel(
        self,
        room: Any,
        tool_name: str,
        tool_call_id: str,
        raw_arguments: dict,
    ) -> str:
        """The original protocol: `tool_call` out, `tool_result` back by id."""
        result_future: asyncio.Future = asyncio.Future()
        self.pending_calls[tool_call_id] = result_future

        payload = {
            "type": "tool_call",
            "toolCallId": tool_call_id,
            "function": {
                "name": tool_name,
                "arguments": json.dumps(raw_arguments),
            },
        }

        try:
            data = json.dumps(payload).encode("utf-8")
            await room.local_participant.publish_data(data, reliable=True)

            try:
                result = await asyncio.wait_for(result_future, timeout=CLIENT_TOOL_TIMEOUT_SECONDS)
                return result
            except TimeoutError:
                logger.warning("Tool call timed out: %s (%s)", tool_name, tool_call_id)
                return "Error: Tool execution timed out"

        except Exception as e:
            logger.exception("Error executing client tool")
            return f"Error executing tool: {e!s}"
        finally:
            self.pending_calls.pop(tool_call_id, None)

    def handle_tool_result(
        self,
        tool_call_id: str,
        result: str | None,
        error: str | None = None,
    ) -> None:
        """Handle incoming tool result from client.

        Args:
            tool_call_id: The ID of the tool call.
            result: The result string from the client.
            error: Optional error message.
        """
        if tool_call_id not in self.pending_calls:
            logger.warning("Received result for unknown tool call: %s", tool_call_id)
            return

        future = self.pending_calls[tool_call_id]
        if future.done():
            logger.warning("Tool call already completed: %s", tool_call_id)
            return

        # Everything here lands straight in the LLM context. The frontend is
        # not a trusted size bound, so cap both branches rather than letting a
        # buggy or hostile client blow the prompt budget -- or the bill.
        if error:
            future.set_result(_cap(f"Error from client: {error}"))
        else:
            future.set_result(_cap(result or ""))

    def create_client_tools(self) -> list[Any]:
        """Return the list of registered client tools.

        Returns:
            List of function_tool instances.
        """
        return self._tools

    @property
    def tool_count(self) -> int:
        """Get the number of registered client tools."""
        return len(self._tools)
