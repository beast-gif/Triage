"""
desk_booking.py — forwards /desk/appointments/* to the tt_mcp booking service.

The booking routes live in tt_mcp (next to the timetable they check against).
The frontend talks only to Triage, so Triage passes these requests through
unchanged and returns tt_mcp's answer as-is: same status code, same body.

    frontend  ->  Triage :7860  /desk/appointments/...
                     |
                     v  (this file)
              tt_mcp :8000  /appointments/...

Setting:
    BOOKING_URL   where tt_mcp runs. Default http://127.0.0.1:8000

Standard library only (urllib in a worker thread), so nothing new to install.
"""
import asyncio
import os
import urllib.error
import urllib.parse
import urllib.request

from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse

BOOKING_URL = os.getenv("BOOKING_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT_SECONDS = 30

router = APIRouter(prefix="/desk", tags=["faculty desk: booking"])


def _forward(method: str, url: str, body: bytes | None) -> tuple[int, bytes, str]:
    req = urllib.request.Request(
        url,
        data=body if method != "GET" else None,
        method=method,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as res:
            return res.status, res.read(), res.headers.get("Content-Type", "application/json")
    except urllib.error.HTTPError as err:
        # 404 / 409 / 410 / 422 / 429 carry a readable {"detail": ...}: pass them on.
        return err.code, err.read(), err.headers.get("Content-Type", "application/json")


@router.api_route("/appointments", methods=["POST"])
@router.api_route("/appointments/{rest:path}", methods=["GET", "POST"])
async def forward_booking(request: Request, rest: str = "") -> Response:
    path = "/appointments" + (f"/{rest}" if rest else "")
    query = urllib.parse.urlencode(list(request.query_params.multi_items()))
    url = f"{BOOKING_URL}{path}" + (f"?{query}" if query else "")
    body = await request.body()

    try:
        status, content, content_type = await asyncio.to_thread(
            _forward, request.method, url, body or None
        )
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return JSONResponse(
            {"detail": "Booking is unavailable right now. Try again in a minute."},
            status_code=503,
        )
    return Response(content=content, status_code=status, media_type=content_type)