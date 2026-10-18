"""
The desk's HTTP surface, as a router on the main app.

    GET  /desk/health      is the MCP server reachable?
    POST /desk/chat        a question -> messages to render

WHY A PREFIX
------------
The RAG chatbot already owns /chat, and the two cannot share it: that
one returns a single answer with sources and a confidence band, this
one returns a list of renderable messages. Same word, different
contract, so they get different paths.

WHY NOT A SEPARATE SERVICE
--------------------------
It was one, briefly. Two FastAPI processes for one feature is a second
thing to start, a second port to remember and a second set of CORS
origins to keep in step, and none of that bought anything: the desk
shares no state with the RAG pipeline either way.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter
from pydantic import BaseModel, Field

from . import messages as M
from .intent import route
from .mcp_bridge import McpBridge, McpUnavailable, ToolFailed

log = logging.getLogger("desk")

MAX_QUERY_CHARS = 300

router = APIRouter(prefix="/desk", tags=["faculty desk"])

# One session for the process, opened lazily and rebuilt if the MCP
# server restarts underneath it.
bridge = McpBridge()


async def warm_bridge() -> None:
    """Connect at startup so a bad MCP_URL shows up in the boot log.

    Deliberately not fatal: /desk/chat reconnects on demand, and the
    rest of the app has no reason to refuse to start because a
    timetable server is down.
    """
    try:
        await bridge.call("get_today", {})
        log.info("desk: MCP server reachable")
    except Exception as exc:
        log.warning("desk: MCP server not reachable yet (%s)", exc)


async def close_bridge() -> None:
    await bridge.close()


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=MAX_QUERY_CHARS)
    conversation_id: str | None = Field(default=None, max_length=64)


@router.get("/health")
async def health() -> dict:
    try:
        today = await bridge.call("get_today", {})
        return {"status": "ok", "mcp": "connected", "today": today}
    except Exception as exc:
        return {"status": "degraded", "mcp": "unreachable", "detail": str(exc)}


@router.post("/chat")
async def chat(request: ChatRequest) -> dict:
    """One question in, a list of messages out.

    Always 200, even for failures. A student who mistypes a name should
    get a sentence asking them to confirm it, not an error toast — and
    the UI already knows how to render a sentence.
    """
    tool, args = route(request.query)

    if tool == "help":
        content = (
            M.NO_NAME_TEXT if args.get("reason") == "no_name" else M.HELP_TEXT
        )
        return {"messages": [M.text(content)]}

    try:
        payload = await bridge.call(tool, args)
    except ToolFailed as exc:
        # The MCP server already phrases these for a reader.
        return {"messages": [M.text(str(exc))]}
    except McpUnavailable:
        return {
            "messages": [
                M.text(
                    "I can't reach the timetable right now. Try again in a "
                    "moment."
                )
            ]
        }

    # A bare word needed resolving before it meant anything.
    if tool == "find_faculty":
        if M.is_name_problem(payload) or not payload.get("matches"):
            return {"messages": [M.name_problem_message(payload)]}

        resolved = payload["matches"][0]["name"]
        try:
            timetable = await bridge.call(
                "get_timetable", {"faculty_name": resolved}
            )
        except (ToolFailed, McpUnavailable) as exc:
            return {"messages": [M.text(str(exc))]}
        return {"messages": M.from_tool("get_timetable", timetable)}

    return {"messages": M.from_tool(tool, payload)}
