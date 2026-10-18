"""
Tool results -> the message types the chat renders.

The MCP tools were designed for an LLM to read, and the UI's message
types were designed for a student to look at. They line up closely
enough that most of this is renaming, which is the point: the mapping
stays thin, and anything the UI needs that a tool doesn't return is
computed here rather than invented in the browser.

One rule runs through all of it: the BACKEND decides what is bookable.
`bookable` and `alternatives` are the only things that put a Book
button on screen, so nothing here sets them from a status by hand.
"""

from __future__ import annotations

from typing import Any

# find_faculty / the availability tools return these instead of a result
# when a name doesn't resolve to exactly one person.
NAME_PROBLEMS = {"did_you_mean", "ambiguous", "faculty_not_found", "not_found"}

HELP_TEXT = (
    "I can help with **class timetables** and **faculty availability**.\n\n"
    "Try:\n"
    "- *timetable Tuesday*\n"
    "- *is Bhavana ma'am free Monday at 11?*\n"
    "- *when is Ganapathi sir free on Thursday?*"
)

NO_NAME_TEXT = (
    "Whose availability would you like to check? Give me a name — "
    "*is Bhavana ma'am free Monday at 11?*"
)


def text(content: str) -> dict:
    return {"type": "text", "content": content}


def is_name_problem(payload: dict) -> bool:
    return payload.get("status") in NAME_PROBLEMS


def name_problem_message(payload: dict) -> dict:
    """Turn an unresolved name into a question the student can answer."""
    matches = payload.get("matches") or []
    query = payload.get("query") or "that name"

    if not matches:
        return text(
            f"I couldn't find **{query}** among the faculty teaching this "
            "class. Check the spelling, or try their full name."
        )

    if len(matches) == 1:
        return text(f"Did you mean **{matches[0]}**?")

    listed = "\n".join(f"- {name}" for name in matches)
    return text(f"Which one did you mean?\n\n{listed}")


def timetable_message(payload: dict) -> dict:
    """get_timetable -> type: timetable."""
    entries = payload.get("entries") or []

    # A day with nothing on it comes back with a note and no entries.
    # Saying so in prose beats an empty card.
    if not entries:
        note = payload.get("note") or "Nothing scheduled."
        day = payload.get("day") or "that day"
        return text(f"**{day}** — {note}")

    return {
        "type": "timetable",
        "day": payload.get("day") or "whole week",
        "faculty": payload.get("faculty"),
        "section": payload.get("section") or {},
        "entries": entries,
    }


def availability_message(payload: dict) -> dict:
    """check_faculty_availability -> type: availability_result."""
    return {
        "type": "availability_result",
        "faculty": payload.get("faculty"),
        "faculty_id": payload.get("faculty_id"),
        "date": payload.get("date"),
        "day": payload.get("day"),
        "time": payload.get("time"),
        "duration_min": payload.get("duration_min", 15),
        "status": payload.get("status", "maybe"),
        "reason": payload.get("reason") or "",
        # Trusted as sent. The tool sets this true only for free and
        # maybe; re-deriving it here would be a second source of truth.
        "bookable": bool(payload.get("bookable")),
        "alternatives": payload.get("alternatives") or [],
    }


def free_slots_message(payload: dict) -> list[dict]:
    """get_free_slots -> a sentence plus a bookable availability card.

    There is no "list of windows" message type, and adding one would
    mean a second card that also needs booking actions. Instead the
    first window becomes the card's slot and the rest become its
    alternatives — which is exactly how the student will use them.
    """
    faculty = payload.get("faculty")
    day = payload.get("day")
    date = payload.get("date")
    slots = payload.get("free_slots") or []

    if not slots:
        return [
            text(
                f"**{faculty}** has no free time on {day}. "
                "Try another day."
            )
        ]

    first, *rest = slots
    return [
        text(
            f"**{faculty}** is free {len(slots)} "
            f"{'time' if len(slots) == 1 else 'times'} on {day}."
        ),
        {
            "type": "availability_result",
            "faculty": faculty,
            "faculty_id": payload.get("faculty_id"),
            "date": date,
            "day": day,
            "time": first["start"],
            "duration_min": 15,
            "status": "free",
            "reason": f"Free from {first['start']} to {first['end']}",
            # These windows come from the server's own free-slot
            # calculation, so they are bookable by definition.
            "bookable": True,
            "alternatives": rest,
        },
    ]


def from_tool(tool: str, payload: dict[str, Any]) -> list[dict]:
    """Everything a single tool call should put on screen."""
    if is_name_problem(payload):
        return [name_problem_message(payload)]

    if tool == "get_timetable":
        return [timetable_message(payload)]

    if tool == "check_faculty_availability":
        return [availability_message(payload)]

    if tool == "get_free_slots":
        return free_slots_message(payload)

    if tool == "get_today":
        return [
            text(
                f"Today is **{payload.get('day')}, {payload.get('date')}**, "
                f"{payload.get('time')} IST."
            )
        ]

    # A tool we don't have a card for. Better to say so than to render
    # a blank bubble.
    return [text("I got an answer I don't know how to show yet.")]
