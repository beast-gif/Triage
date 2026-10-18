"""
Events board — storage, admin API and public feed.

Mount this on the existing FastAPI app (see README_events.md). It owns
its own SQLite file and an uploads directory, so nothing here touches
the conversation store.

Design notes
------------
Passwords use hashlib.scrypt and tokens use hmac, both standard library,
so this adds no dependency beyond python-multipart (which FastAPI needs
to accept file uploads at all).

Tokens are stateless and signed: "<base64 payload>.<signature>", where
the payload carries the username and an expiry. There is no session
table to keep, and changing ADMIN_SECRET invalidates every token at once
— which is the lever to pull if one ever leaks.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time
from datetime import date
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
# Reading the raw form yields Starlette's UploadFile. FastAPI's own class
# subclasses it, so checking against FastAPI's would miss every real upload.
from starlette.datastructures import UploadFile as FormUploadFile

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

DB_PATH = Path(os.getenv("EVENTS_DB", "events.db"))
UPLOAD_DIR = Path(os.getenv("EVENTS_UPLOADS", "uploads/events"))

# A missing secret means tokens would be forgeable, so we refuse to use a
# hard-coded default. Generating one per boot is safe: it only means
# admins are logged out when the server restarts.
SECRET = os.getenv("ADMIN_SECRET") or secrets.token_hex(32)

TOKEN_TTL_SECONDS = 60 * 60 * 12          # 12 hours
MAX_POSTER_BYTES = 4 * 1024 * 1024        # 4 MB
ALLOWED_POSTER_TYPES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}

router = APIRouter()
bearer = HTTPBearer(auto_error=False)


# --------------------------------------------------------------------------
# Database
# --------------------------------------------------------------------------

def connect() -> sqlite3.Connection:
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    return db


def init_db() -> None:
    """Create the tables and the uploads directory. Safe to call repeatedly."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    with connect() as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS admin_users (
                username      TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                salt          TEXT NOT NULL,
                created_at    TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS events (
                id          TEXT PRIMARY KEY,
                title       TEXT NOT NULL,
                tag         TEXT,
                event_date  TEXT,
                ends_on     TEXT,
                venue       TEXT,
                start_time  TEXT,
                ends_time   TEXT,
                url         TEXT,
                poster      TEXT,
                published   INTEGER NOT NULL DEFAULT 1,
                created_by  TEXT,
                created_at  TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE INDEX IF NOT EXISTS events_by_date
                ON events (event_date);
            """
        )

        # Migration for databases created before times existed. ALTER TABLE
        # ADD COLUMN cannot be made idempotent in SQLite, so check first
        # rather than swallowing the error — a swallowed error here would
        # hide a genuinely broken schema.
        existing = {
            row["name"]
            for row in db.execute("PRAGMA table_info(events)").fetchall()
        }
        for column in ("start_time", "ends_time"):
            if column not in existing:
                db.execute(f"ALTER TABLE events ADD COLUMN {column} TEXT")


# --------------------------------------------------------------------------
# Passwords and tokens
# --------------------------------------------------------------------------

def hash_password(password: str, salt: bytes) -> str:
    # n=2**14 keeps a login around 100ms on modest hardware: slow enough to
    # make guessing expensive, fast enough that nobody notices.
    derived = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32
    )
    return derived.hex()


def create_user(username: str, password: str) -> None:
    """Add an admin. Used by create_admin.py and the /admin/users endpoint."""
    username = username.strip().lower()
    if not username:
        raise ValueError("Username cannot be empty.")
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")

    salt = secrets.token_bytes(16)
    with connect() as db:
        db.execute(
            "INSERT INTO admin_users (username, password_hash, salt) VALUES (?, ?, ?)",
            (username, hash_password(password, salt), salt.hex()),
        )


def verify_user(username: str, password: str) -> bool:
    with connect() as db:
        row = db.execute(
            "SELECT password_hash, salt FROM admin_users WHERE username = ?",
            (username.strip().lower(),),
        ).fetchone()

    if row is None:
        # Hash anyway, so a missing user takes the same time as a wrong
        # password and the response can't be used to enumerate accounts.
        hash_password(password, b"0" * 16)
        return False

    expected = row["password_hash"]
    actual = hash_password(password, bytes.fromhex(row["salt"]))
    return hmac.compare_digest(expected, actual)


def issue_token(username: str) -> str:
    payload = json.dumps(
        {"sub": username, "exp": int(time.time()) + TOKEN_TTL_SECONDS}
    ).encode("utf-8")
    body = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    signature = hmac.new(SECRET.encode(), body.encode(), hashlib.sha256).hexdigest()
    return f"{body}.{signature}"


def read_token(token: str) -> Optional[str]:
    try:
        body, signature = token.split(".", 1)
    except ValueError:
        return None

    expected = hmac.new(SECRET.encode(), body.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, signature):
        return None

    try:
        padding = "=" * (-len(body) % 4)
        payload = json.loads(base64.urlsafe_b64decode(body + padding))
    except Exception:
        return None

    if payload.get("exp", 0) < time.time():
        return None
    return payload.get("sub")


def current_admin(
    creds: Optional[HTTPAuthorizationCredentials] = Depends(bearer),
) -> str:
    if creds is None or not creds.credentials:
        raise HTTPException(status_code=401, detail="Sign in to continue.")
    username = read_token(creds.credentials)
    if username is None:
        raise HTTPException(status_code=401, detail="Your session has expired.")
    return username


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TIME_RE = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


def clean_date(value: Optional[str], field: str) -> Optional[str]:
    value = (value or "").strip()
    if not value:
        return None
    if not DATE_RE.match(value):
        raise HTTPException(status_code=400, detail=f"{field} must be YYYY-MM-DD.")
    return value


def clean_time(value: Optional[str], field: str) -> Optional[str]:
    """24-hour HH:MM, which is what <input type="time"> submits."""
    value = (value or "").strip()
    if not value:
        return None
    if not TIME_RE.match(value):
        raise HTTPException(status_code=400, detail=f"{field} must be HH:MM.")
    return value


def clean_url(value: Optional[str]) -> Optional[str]:
    value = (value or "").strip()
    if not value:
        return None
    if not value.startswith(("http://", "https://")):
        raise HTTPException(
            status_code=400, detail="Link must start with http:// or https://"
        )
    return value


async def save_poster(poster: UploadFile) -> str:
    """Store an uploaded poster and return its public path."""
    suffix = ALLOWED_POSTER_TYPES.get(poster.content_type or "")
    if suffix is None:
        raise HTTPException(
            status_code=400, detail="Poster must be a JPG, PNG or WebP image."
        )

    data = await poster.read()
    if len(data) > MAX_POSTER_BYTES:
        raise HTTPException(status_code=400, detail="Poster must be under 4 MB.")
    if not data:
        raise HTTPException(status_code=400, detail="That file is empty.")

    # Random name: the original filename is attacker-controlled and is not
    # worth sanitising when it carries no information we need.
    name = f"{secrets.token_hex(12)}{suffix}"
    (UPLOAD_DIR / name).write_bytes(data)
    return f"/events/posters/{name}"


def delete_poster(path: Optional[str]) -> None:
    if not path or not path.startswith("/events/posters/"):
        return
    target = UPLOAD_DIR / Path(path).name
    try:
        target.unlink(missing_ok=True)
    except OSError:
        # A poster left behind is untidy; a 500 on delete is worse.
        pass


def row_to_event(row: sqlite3.Row, *, admin: bool = False) -> dict:
    event = {
        "id": row["id"],
        "title": row["title"],
        "tag": row["tag"],
        "date": row["event_date"],
        "endsOn": row["ends_on"],
        "venue": row["venue"],
        "startTime": row["start_time"],
        "endTime": row["ends_time"],
        "url": row["url"],
        "poster": row["poster"],
    }
    if admin:
        event.update(
            {
                "published": bool(row["published"]),
                "createdBy": row["created_by"],
                "createdAt": row["created_at"],
            }
        )
    return event


# --------------------------------------------------------------------------
# Public feed — what the student-facing site reads
# --------------------------------------------------------------------------

@router.get("/events")
def public_events() -> list[dict]:
    """Published events that haven't finished, soonest first.

    Filtering here rather than in the browser means an unpublished or
    finished poster is never sent to a student's device at all.
    """
    today = date.today().isoformat()
    with connect() as db:
        rows = db.execute(
            """
            SELECT * FROM events
             WHERE published = 1
               AND COALESCE(NULLIF(ends_on, ''), NULLIF(event_date, ''), ?) >= ?
             ORDER BY COALESCE(NULLIF(event_date, ''), '9999-12-31') ASC
            """,
            (today, today),
        ).fetchall()

    return [row_to_event(row) for row in rows]


@router.get("/events/posters/{name}")
def poster_file(name: str):
    """Serve an uploaded poster."""
    # Path(name).name strips any ../ before it reaches the filesystem.
    target = UPLOAD_DIR / Path(name).name
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Poster not found.")
    return FileResponse(target)


# --------------------------------------------------------------------------
# Admin API
# --------------------------------------------------------------------------

@router.post("/admin/login")
def login(username: str = Form(...), password: str = Form(...)) -> dict:
    if not verify_user(username, password):
        raise HTTPException(status_code=401, detail="Wrong username or password.")
    return {
        "token": issue_token(username.strip().lower()),
        "username": username.strip().lower(),
        "expiresIn": TOKEN_TTL_SECONDS,
    }


@router.get("/admin/me")
def me(admin: str = Depends(current_admin)) -> dict:
    return {"username": admin}


@router.post("/admin/users", status_code=201)
def add_user(
    username: str = Form(...),
    password: str = Form(...),
    admin: str = Depends(current_admin),
) -> dict:
    """Any signed-in admin can add another. There is no role hierarchy —
    the people with access are assumed to trust each other."""
    try:
        create_user(username, password)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err
    except sqlite3.IntegrityError as err:
        raise HTTPException(status_code=409, detail="That username is taken.") from err
    return {"username": username.strip().lower(), "createdBy": admin}


@router.get("/admin/events")
def list_events(admin: str = Depends(current_admin)) -> list[dict]:
    """Everything, including unpublished and finished events."""
    with connect() as db:
        rows = db.execute(
            """
            SELECT * FROM events
             ORDER BY COALESCE(NULLIF(event_date, ''), '9999-12-31') ASC,
                      created_at DESC
            """
        ).fetchall()
    return [row_to_event(row, admin=True) for row in rows]


@router.post("/admin/events", status_code=201)
async def add_event(
    title: str = Form(...),
    tag: str = Form(""),
    date_: str = Form("", alias="date"),
    endsOn: str = Form(""),
    venue: str = Form(""),
    startTime: str = Form(""),
    endTime: str = Form(""),
    url: str = Form(""),
    published: bool = Form(True),
    poster: Optional[UploadFile] = File(None),
    admin: str = Depends(current_admin),
) -> dict:
    title = title.strip()
    if not title:
        raise HTTPException(status_code=400, detail="Give the event a title.")

    event_date = clean_date(date_, "Date")
    ends_on = clean_date(endsOn, "End date")
    if event_date and ends_on and ends_on < event_date:
        raise HTTPException(status_code=400, detail="End date is before the start.")

    start_time = clean_time(startTime, "Start time")
    end_time = clean_time(endTime, "End time")

    poster_path = await save_poster(poster) if poster is not None else None

    event_id = secrets.token_hex(8)
    with connect() as db:
        db.execute(
            """
            INSERT INTO events
                (id, title, tag, event_date, ends_on, venue, start_time,
                 ends_time, url, poster, published, created_by)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event_id,
                title,
                tag.strip() or None,
                event_date,
                ends_on,
                venue.strip() or None,
                start_time,
                end_time,
                clean_url(url),
                poster_path,
                int(published),
                admin,
            ),
        )
        row = db.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()

    return row_to_event(row, admin=True)


@router.patch("/admin/events/{event_id}")
async def edit_event(
    event_id: str,
    request: Request,
    admin: str = Depends(current_admin),
) -> dict:
    """Update only the fields that were actually sent.

    The form is read straight off the request rather than through Form()
    parameters, because FastAPI turns an empty form value into None —
    which is then indistinguishable from "not sent at all". With Form()
    declarations, `venue=""` (meaning "clear the venue") silently did
    nothing. Reading the raw form means a key being PRESENT is what
    decides, and its value can legitimately be empty.
    """
    form = await request.form()

    with connect() as db:
        row = db.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="No such event.")

        updates: dict = {}

        if "title" in form:
            title = str(form["title"]).strip()
            if not title:
                raise HTTPException(status_code=400, detail="Title cannot be empty.")
            updates["title"] = title

        if "tag" in form:
            updates["tag"] = str(form["tag"]).strip() or None
        if "venue" in form:
            updates["venue"] = str(form["venue"]).strip() or None
        if "date" in form:
            updates["event_date"] = clean_date(str(form["date"]), "Date")
        if "endsOn" in form:
            updates["ends_on"] = clean_date(str(form["endsOn"]), "End date")
        if "startTime" in form:
            updates["start_time"] = clean_time(str(form["startTime"]), "Start time")
        if "endTime" in form:
            updates["ends_time"] = clean_time(str(form["endTime"]), "End time")
        if "url" in form:
            updates["url"] = clean_url(str(form["url"]))

        if "published" in form:
            # Checkboxes and JS clients send strings, not booleans.
            updates["published"] = int(
                str(form["published"]).strip().lower() in {"true", "1", "on", "yes"}
            )

        poster = form.get("poster")
        if isinstance(poster, FormUploadFile):
            updates["poster"] = await save_poster(poster)
            delete_poster(row["poster"])

        if updates:
            assignments = ", ".join(f"{key} = ?" for key in updates)
            db.execute(
                f"UPDATE events SET {assignments} WHERE id = ?",
                (*updates.values(), event_id),
            )

        row = db.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()

    return row_to_event(row, admin=True)


@router.delete("/admin/events/{event_id}", status_code=204)
def remove_event(event_id: str, admin: str = Depends(current_admin)) -> None:
    with connect() as db:
        row = db.execute(
            "SELECT poster FROM events WHERE id = ?", (event_id,)
        ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="No such event.")
        db.execute("DELETE FROM events WHERE id = ?", (event_id,))

    delete_poster(row["poster"])