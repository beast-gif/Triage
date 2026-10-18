"""
Faculty desk: timetable, faculty availability, and (later) appointments.

Mounted on the main app rather than run as its own service — see
router.py for the two lines app.py needs.

    from desk import router as desk_router, warm_bridge, close_bridge

Everything in here talks to the timetable MCP server (tt_mcp). Nothing
in here touches the RAG pipeline, the vector store or the models.
"""

# routes.py, not router.py: exporting a name `router` from a module
# called `router` makes `desk.router` mean two different things
# depending on how it was imported, which is exactly the kind of
# confusion that costs an hour.
from .routes import close_bridge, router, warm_bridge

__all__ = ["router", "warm_bridge", "close_bridge"]
