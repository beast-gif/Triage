"""One long-lived MCP client session, shared by the whole FastAPI process.

The faculty desk never talks to the timetable MCP server directly. It goes
through McpBridge here, and this module owns the awkward parts:

  * one connection for the whole process, not one per request
  * a lock, because an MCP session is a single request/response channel
  * reconnect once if the session has gone stale (server restarted, etc.)
  * unwrapping the MCP result into a plain dict the rest of the desk can use

Two exceptions come out of here, and nothing else:

  McpUnavailable  the server could not be reached at all
  ToolFailed      the server was reached but the tool itself returned an error

McpBridge is shared per URL: McpBridge() anywhere in the process hands back
the same object, so there is exactly one session and one lock no matter how
many places construct it.

Settings (environment variables):
    MCP_URL              default http://127.0.0.1:8000/mcp
    MCP_TIMEOUT          seconds to wait for one tool call, default 20
    MCP_CONNECT_TIMEOUT  seconds to wait for the handshake, default 15

Start the MCP server first, from the tt_mcp folder:
    python -m app.server --http
"""
from __future__ import annotations

import asyncio
import importlib
import inspect
import json
import logging
import os
from contextlib import AsyncExitStack
from typing import Any

from mcp import ClientSession

log = logging.getLogger("desk.mcp")


# --------------------------------------------------------------- SDK import
# The streamable-HTTP client factory has been spelled differently across mcp
# SDK releases (streamablehttp_client in the 1.1x line, streamable_http_client
# later), so resolve it by name rather than importing one fixed spelling.

def _resolve_streamable_client():
    try:
        mod = importlib.import_module("mcp.client.streamable_http")
    except ImportError as exc:  # no streamable HTTP in this SDK at all
        raise ImportError(
            "The installed `mcp` package has no streamable-HTTP client. "
            'Upgrade this venv:  pip install -U "mcp>=1.27"'
        ) from exc

    for attr in (
        "streamable_http_client",
        "streamablehttp_client",
        "streamablehttp",
        "http_client",
        "client",
    ):
        fn = getattr(mod, attr, None)
        if callable(fn):
            return fn

    names = [
        n for n in dir(mod)
        if not n.startswith("_")
        and callable(getattr(mod, n))
        and "client" in n.lower()
    ]
    if len(names) == 1:
        return getattr(mod, names[0])

    raise ImportError(
        "Could not find the streamable-HTTP client in mcp.client.streamable_http. "
        f"Candidates found: {names or 'none'}. "
        'Upgrade this venv:  pip install -U "mcp>=1.27"'
    )


_client_factory = None


def _streamable_client():
    """The SDK's client factory, resolved on FIRST USE rather than on import.

    This used to run at module scope. That made an SDK problem fatal to the
    WHOLE application: app.py does `import desk` at module level, so an old or
    missing `mcp` package raised ImportError before FastAPI ever started, and
    /chat, /health, the events board and the knowledge base all went down
    reporting an error about streamable HTTP.

    Resolving here keeps the failure where it belongs — the faculty desk
    reports itself unreachable, and nothing else notices.
    """
    global _client_factory
    if _client_factory is None:
        try:
            _client_factory = _resolve_streamable_client()
        except ImportError as exc:
            # Converted so warm() handles it like any other connect failure
            # and /desk/health shows the message instead of raising.
            raise McpUnavailable(str(exc)) from exc
    return _client_factory


def __getattr__(name: str):
    """Keep `mcp_bridge.streamable_http_client` working, lazily.

    PEP 562 module __getattr__. Anything that imported either spelling before
    still gets a callable; it is just resolved at access time now.
    """
    if name in ("streamable_http_client", "streamablehttp_client"):
        return _streamable_client()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# --------------------------------------------------------------- settings

MCP_URL = os.getenv("MCP_URL", "http://127.0.0.1:8000/mcp")
TOOL_TIMEOUT = float(os.getenv("MCP_TIMEOUT", "20"))
CONNECT_TIMEOUT = float(os.getenv("MCP_CONNECT_TIMEOUT", "15"))

# Health must not hang. A list_tools() round trip is sub-second on a live
# session, so anything slower is a session worth reporting as sick.
PING_TIMEOUT = float(os.getenv("MCP_PING_TIMEOUT", "5"))


# --------------------------------------------------------------- exceptions

class McpUnavailable(RuntimeError):
    """The MCP server could not be reached. Nothing was attempted."""


class ToolFailed(RuntimeError):
    """The tool ran and returned an error, e.g. a day it could not parse."""


# --------------------------------------------------------------- diagnostics

def _leaf_errors(exc: BaseException) -> list[BaseException]:
    """Flatten ExceptionGroup / TaskGroup wrappers down to the real errors.

    anyio runs the transport in a task group, so a refused connection arrives
    as "unhandled errors in a TaskGroup (1 sub-exception)" with the useful
    part nested inside. This digs it out.
    """
    nested = getattr(exc, "exceptions", None)
    if isinstance(nested, (list, tuple)) and nested:
        out: list[BaseException] = []
        for sub in nested:
            out.extend(_leaf_errors(sub))
        return out
    return [exc]


def _describe(exc: BaseException) -> str:
    """A one-line, actually-informative description of a failure."""
    parts: list[str] = []
    for leaf in _leaf_errors(exc):
        text = str(leaf).strip()
        parts.append(f"{type(leaf).__name__}: {text}" if text else type(leaf).__name__)

    seen: list[str] = []
    for part in parts:
        if part not in seen:
            seen.append(part)
    return " | ".join(seen) or f"{type(exc).__name__}: {exc}"


def _hint_for(detail: str) -> str:
    """A next step, guessed from the error text."""
    low = detail.lower()
    if any(m in low for m in ("refused", "cannot connect", "connect call failed", "10061")):
        return ("Nothing is listening. Start the MCP server from the tt_mcp folder:  "
                "python -m app.server --http")
    if "404" in low or "not found" in low:
        return ("The server is up but that path is wrong. FastMCP serves streamable HTTP "
                "at /mcp — check MCP_URL.")
    if "307" in low or "redirect" in low:
        return "Try MCP_URL with a trailing slash, e.g. http://127.0.0.1:8000/mcp/"
    if "406" in low or "媒体" in low or "media type" in low or "accept" in low:
        return ("The server rejected the Accept header, which usually means it is running "
                "in SSE mode. Start it with --http for streamable HTTP.")
    if "timeout" in low or "timed out" in low:
        return ("The server accepted the connection but never completed the handshake. "
                "Check the MCP server's own console for an error.")
    if "name or service" in low or "getaddrinfo" in low:
        return "The host in MCP_URL could not be resolved. Use 127.0.0.1 for a local server."
    return ("Start the MCP server from the tt_mcp folder (python -m app.server --http) "
            "and check its console output.")


# --------------------------------------------------------------- unwrapping

def _payload_of(result: Any) -> dict:
    """Turn an MCP CallToolResult into the dict the tool meant to return.

    Modern servers set ``structuredContent``. Older ones only send a text
    block holding JSON, so fall back to parsing that. If it is not JSON at
    all, hand back the text under a "text" key so the caller still has
    something to show.
    """
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        # FastMCP wraps a bare (non-dict) return value as {"result": ...}.
        if set(structured.keys()) == {"result"} and isinstance(structured["result"], dict):
            return structured["result"]
        return structured

    texts: list[str] = []
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            texts.append(text)

    joined = "\n".join(texts).strip()
    if not joined:
        return {}

    try:
        parsed = json.loads(joined)
    except (ValueError, TypeError):
        return {"text": joined}

    if isinstance(parsed, dict):
        return parsed
    return {"result": parsed}


def _error_text(result: Any) -> str:
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        if isinstance(text, str) and text.strip():
            return text.strip()
    return "The timetable tool returned an error with no message."


def _streams_of(yielded: Any) -> tuple[Any, Any]:
    """Pull (read, write) out of whatever the client factory yielded.

    Recent SDKs yield a TransportStreams dataclass, older ones a 2- or
    3-tuple, so look for named fields first and fall back to indexing.
    """
    for read_name, write_name in (
        ("read_stream", "write_stream"),
        ("read", "write"),
        ("receive_stream", "send_stream"),
        ("receive", "send"),
    ):
        read = getattr(yielded, read_name, None)
        write = getattr(yielded, write_name, None)
        if read is not None and write is not None:
            return read, write

    try:
        return yielded[0], yielded[1]
    except (TypeError, IndexError, KeyError) as exc:
        raise McpUnavailable(
            "The mcp SDK's streamable-HTTP client yielded something this bridge "
            f"does not recognise ({type(yielded).__name__}). "
            'Try:  pip install -U "mcp>=1.27"'
        ) from exc


def _is_connection_problem(exc: BaseException) -> bool:
    """Worth reconnecting for, as opposed to a genuine tool error."""
    if isinstance(exc, (ToolFailed, McpUnavailable)):
        return False
    for leaf in _leaf_errors(exc):
        if isinstance(leaf, (ConnectionError, OSError, asyncio.TimeoutError, EOFError)):
            return True
    text = _describe(exc).lower() + " " + type(exc).__name__.lower()
    return any(
        marker in text
        for marker in (
            "closed", "disconnect", "broken", "reset", "eof", "taskgroup",
            "not initialized", "session", "stream", "timeout", "refused",
        )
    )


# --------------------------------------------------------------- the bridge

_instances: dict[str, "McpBridge"] = {}


class McpBridge:
    """The one MCP session. Shared per URL, so constructing it is cheap."""

    def __new__(cls, url: str | None = None) -> "McpBridge":
        key = url or MCP_URL
        existing = _instances.get(key)
        if existing is not None:
            return existing
        instance = super().__new__(cls)
        instance._initialised = False
        _instances[key] = instance
        return instance

    def __init__(self, url: str | None = None) -> None:
        if self._initialised:          # already set up by an earlier caller
            return
        self.url = url or MCP_URL
        self._session: ClientSession | None = None
        self._stack: AsyncExitStack | None = None
        self._lock = asyncio.Lock()
        self._tools: list[str] = []
        self._last_error: str | None = None
        self._initialised = True

    def __repr__(self) -> str:
        state = "connected" if self.connected else "not connected"
        return f"<McpBridge {self.url} {state}>"

    # -- state -----------------------------------------------------------

    @property
    def connected(self) -> bool:
        return self._session is not None

    @property
    def tools(self) -> list[str]:
        return list(self._tools)

    @property
    def last_error(self) -> str | None:
        return self._last_error

    # -- connection ------------------------------------------------------

    def _candidate_urls(self) -> list[str]:
        """The configured URL, then the other trailing-slash spelling.

        FastMCP mounts streamable HTTP at /mcp and 307-redirects between the
        two spellings; some SDK/httpx combinations do not follow that on a
        POST, which surfaces as a TaskGroup error rather than anything useful.
        """
        first = self.url
        other = first.rstrip("/") if first.endswith("/") else first + "/"
        return [first] if first == other else [first, other]

    async def _enter_client(self, stack: AsyncExitStack, url: str) -> Any:
        """Open the transport, tolerating positional or keyword url."""
        try:
            factory = _streamable_client()
            return await stack.enter_async_context(factory(url))
        except TypeError as exc:
            message = str(exc)
            if "url" not in message and "positional" not in message and "argument" not in message:
                raise
            factory = _streamable_client()
            params = inspect.signature(factory).parameters
            for name in ("url", "endpoint", "base_url"):
                if name in params:
                    return await stack.enter_async_context(
                        factory(**{name: url})
                    )
            raise

    async def _try_url(self, url: str) -> tuple[AsyncExitStack, ClientSession, list[str]]:
        stack = AsyncExitStack()
        try:
            yielded = await asyncio.wait_for(
                self._enter_client(stack, url), timeout=CONNECT_TIMEOUT
            )
            read, write = _streams_of(yielded)

            session = await stack.enter_async_context(ClientSession(read, write))
            await asyncio.wait_for(session.initialize(), timeout=CONNECT_TIMEOUT)

            listed = await asyncio.wait_for(session.list_tools(), timeout=CONNECT_TIMEOUT)
            tools = [t.name for t in getattr(listed, "tools", []) or []]
        except BaseException:
            try:
                await stack.aclose()
            except BaseException as close_exc:
                log.debug("ignoring error while unwinding a failed connect: %r", close_exc)
            raise
        return stack, session, tools

    async def _open(self) -> None:
        """Open a fresh session. Caller holds the lock."""
        failures: list[tuple[str, BaseException]] = []

        for candidate in self._candidate_urls():
            try:
                stack, session, tools = await self._try_url(candidate)
            except BaseException as exc:
                failures.append((candidate, exc))
                log.debug("MCP connect to %s failed: %s", candidate, _describe(exc))
                continue

            self._stack = stack
            self._session = session
            self._tools = tools
            self._last_error = None
            if candidate != self.url:
                log.info("MCP: %s did not work, using %s instead", self.url, candidate)
                self.url = candidate
            log.info("MCP connected to %s, tools: %s", self.url, ", ".join(tools) or "none")
            return

        self._session = None
        self._stack = None
        self._tools = []

        detail = "; ".join(f"{url} -> {_describe(exc)}" for url, exc in failures)
        message = f"Could not reach the timetable server. {detail}. {_hint_for(detail)}"
        self._last_error = message
        raise McpUnavailable(message)

    async def _close(self) -> None:
        """Drop the session. Caller holds the lock."""
        stack, self._stack = self._stack, None
        self._session = None
        self._tools = []
        if stack is not None:
            try:
                await stack.aclose()
            except BaseException as exc:  # a dead connection often complains on close
                log.debug("ignoring error while closing MCP session: %r", exc)

    # -- public ----------------------------------------------------------

    async def warm(self) -> bool:
        """Connect at startup so the first student does not pay for it.

        Never raises: the desk should still boot with the MCP server down.
        """
        async with self._lock:
            if self._session is not None:
                return True
            try:
                await self._open()
                return True
            except McpUnavailable as exc:
                log.warning("MCP not available: %s", exc)
                return False

    async def close(self) -> None:
        async with self._lock:
            await self._close()

    async def call_tool(self, name: str, args: dict | None = None) -> dict:
        """Call one MCP tool and get a plain dict back."""
        args = args or {}
        async with self._lock:
            if self._session is None:
                await self._open()

            try:
                return await self._call_once(name, args)
            except (ToolFailed, McpUnavailable):
                raise
            except BaseException as exc:
                if not _is_connection_problem(exc):
                    raise McpUnavailable(
                        f"The timetable tool {name!r} failed unexpectedly "
                        f"({_describe(exc)})."
                    ) from exc

                log.info("MCP session looked stale on %s (%s), reconnecting once",
                         name, _describe(exc))
                await self._close()
                await self._open()          # raises McpUnavailable if the server is down
                try:
                    return await self._call_once(name, args)
                except (ToolFailed, McpUnavailable):
                    raise
                except BaseException as exc2:
                    raise McpUnavailable(
                        f"The timetable tool {name!r} failed after reconnecting "
                        f"({_describe(exc2)})."
                    ) from exc2

    async def _call_once(self, name: str, args: dict) -> dict:
        assert self._session is not None
        result = await asyncio.wait_for(
            self._session.call_tool(name, args),
            timeout=TOOL_TIMEOUT,
        )
        if getattr(result, "isError", False):
            raise ToolFailed(_error_text(result))
        return _payload_of(result)

    async def _ping(self) -> bool:
        """Is the open session actually answering?

        `connected` only means a ClientSession object exists. It stays True
        for a session whose TCP connection died ten minutes ago, so health
        built on it alone reports "connected" right up until a student's
        question discovers otherwise.

        Deliberately does NOT close a failed session. Closing from this task
        is the cross-task AsyncExitStack problem; call_tool's reconnect path
        handles it where it can. Health reports, it does not repair.
        """
        async with self._lock:
            if self._session is None:
                return False
            try:
                await asyncio.wait_for(
                    self._session.list_tools(), timeout=PING_TIMEOUT
                )
                return True
            except BaseException as exc:
                self._last_error = (
                    f"The session is open but not responding ({_describe(exc)}). "
                    "The server was probably restarted."
                )
                log.info("MCP ping failed: %s", self._last_error)
                return False

    async def health(self) -> dict:
        """What /desk/health reports."""
        if not self.connected:
            await self.warm()

        alive = await self._ping() if self.connected else False

        payload = {
            "url": self.url,
            # Three states, not two. "stale" is a session that exists and does
            # not answer — which looked identical to "connected" before, and
            # is the one worth knowing about.
            "mcp": "connected" if alive else ("stale" if self.connected else "unreachable"),
            "tools": self.tools,
        }
        if not alive and self._last_error:
            payload["error"] = self._last_error
        return payload

    # Aliases, so callers can use whichever spelling reads better.
    call = call_tool
    connect = warm
    warm_bridge = warm
    close_bridge = close
    aclose = close


# --------------------------------------------------------------- module API

bridge = McpBridge()


async def call_tool(name: str, args: dict | None = None) -> dict:
    """Call one MCP tool on the shared session."""
    return await bridge.call_tool(name, args)


async def warm_bridge() -> bool:
    """Called from the FastAPI lifespan on startup. Never raises."""
    return await bridge.warm()


async def close_bridge() -> None:
    """Called from the FastAPI lifespan on shutdown."""
    await bridge.close()


async def health() -> dict:
    return await bridge.health()


warm = warm_bridge
close = close_bridge

__all__ = [
    "MCP_URL",
    "McpBridge",
    "McpUnavailable",
    "ToolFailed",
    "bridge",
    "call_tool",
    "close_bridge",
    "health",
    "warm_bridge",
]