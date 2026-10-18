"""
Turn a student's sentence into one tool call.

WHY NOT AN LLM
--------------
This router is deterministic: no API key, no latency, no cost, and the
same input always picks the same tool. It can afford to be crude
because the MCP server does the hard parsing — it already understands
"Bhavana ma'am", "tomorrow", "2pm" and small typos. All that is needed
here is to decide WHICH tool, and to hand it the three fragments.

Swapping in an LLM later means replacing `route()` and nothing else.
That is worth doing when questions stop looking like these; it is not
worth doing while they do.

WHAT IT DECIDES
---------------
    timetable       classes, rooms, what someone teaches
    availability    is X free at a specific time
    free_slots      when is X free on a day (no time given)
"""

from __future__ import annotations

import re

WEEKDAYS = (
    "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday",
)

# Intent words. Availability wins over timetable when both appear:
# "is she free during the DSP class" is a question about her, not the class.
AVAILABILITY_WORDS = (
    "free", "available", "availability", "busy", "meet", "meeting",
    "appointment", "catch", "slot", "office hour", "office hours",
)
TIMETABLE_WORDS = (
    "timetable", "time table", "schedule", "class", "classes", "lecture",
    "lab", "period", "what's on", "whats on", "teach", "teaches",
    "teaching", "room",
)

# "10:00", "2pm", "2 pm", "14:30", "10.40". A bare number is only a time
# when something nearby says so — see `_find_time`.
TIME_RE = re.compile(
    r"\b(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?\b", re.I
)
ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")

# Words to strip before whatever is left is treated as a name.
NOISE = {
    "is", "are", "was", "will", "be", "the", "a", "an", "on", "at", "in",
    "for", "to", "of", "with", "do", "does", "did", "can", "could", "i",
    "me", "my", "we", "us", "you", "please", "pls", "tell", "show", "me",
    "what", "whats", "what's", "when", "where", "who", "which", "how",
    "about", "any", "some", "there", "this", "that", "next", "coming",
    "today", "tomorrow", "yesterday", "morning", "afternoon", "evening",
    "between", "around", "near", "by", "after", "before", "and", "or",
    "am", "pm", "hrs", "hours", "hour", "min", "mins", "minutes",
    "timetable", "time", "table", "schedule", "class", "classes",
    "lecture", "lectures", "lab", "labs", "period", "room", "rooms",
    "free", "available", "availability", "busy", "meet", "meeting",
    "appointment", "slot", "slots", "office", "teach", "teaches",
    "teaching", "sem", "semester", "week", "whole",
}


def route(query: str) -> tuple[str, dict]:
    """(tool name, arguments) for one student sentence.

    Returns ("help", {}) when there is nothing to act on, so the caller
    can answer rather than guessing a tool.
    """
    text = (query or "").strip()
    if not text:
        return "help", {}

    low = text.lower()

    day = _find_day(low)
    time = _find_time(low)
    name = _find_name(text, day, time)

    wants_availability = any(word in low for word in AVAILABILITY_WORDS)
    wants_timetable = any(word in low for word in TIMETABLE_WORDS)

    # A bare hour counts as a time once a person and a day are present:
    # "tuesday 12 deepthi" is how students actually type, and there is
    # nothing else a lone 12 could mean in that sentence.
    if not time and name and day and not wants_timetable:
        time = _bare_hour(low)

    # A time plus a person is an availability question even with no
    # keyword: "bhavana monday 11" is how people actually type.
    if name and time and not wants_timetable:
        wants_availability = True

    if wants_availability and name:
        if time:
            return "check_faculty_availability", {
                "faculty_name": name,
                "day": day or "today",
                "time": time,
            }
        # "When is X free on Monday?" — a day's worth of windows.
        return "get_free_slots", {
            "faculty_name": name,
            "day": day or "today",
        }

    if wants_availability and not name:
        return "help", {"reason": "no_name"}

    if wants_timetable or day:
        args = {}
        if day:
            args["day"] = day
        if name:
            args["faculty_name"] = name
        return "get_timetable", args

    if name:
        # Just a bare phrase. It might be a name, or it might be
        # "hello". Rather than guess, ask the server: its fuzzy lookup
        # is the only thing here that knows who exists.
        return "find_faculty", {"name": name}

    return "help", {}


def _bare_hour(low: str) -> str | None:
    """A lone 7-20 that can only be a clock hour in context."""
    for match in TIME_RE.finditer(low):
        hour, minutes, suffix = match.groups()
        if minutes or suffix:
            continue
        value = int(hour)
        if 7 <= value <= 20:
            return f"{value}:00"
    return None


def _find_day(low: str) -> str | None:
    iso = ISO_DATE_RE.search(low)
    if iso:
        return iso.group(1)
    if "day after tomorrow" in low:
        # The MCP server doesn't parse this; a date would need today's
        # date, which only it knows. Treat as tomorrow's neighbour by
        # leaving it to the server as plain "tomorrow" is wrong — so
        # return None and let the student be asked.
        return None
    if "tomorrow" in low:
        return "tomorrow"
    if "today" in low or "now" in low:
        return "today"
    for day in WEEKDAYS:
        if day in low:
            return day.capitalize()
    return None


def _find_time(low: str) -> str | None:
    """The clock time, if the sentence contains one.

    A bare number is ambiguous — "semester 7" and "11" are not the same
    kind of thing — so a number only counts when it has minutes, an
    am/pm marker, or a word like "at" in front of it.
    """
    for match in TIME_RE.finditer(low):
        hour, minutes, suffix = match.groups()

        # Skip anything that is plainly part of a date.
        if ISO_DATE_RE.search(low) and match.start() >= low.find("-") - 4:
            span = low[max(0, match.start() - 1): match.end() + 1]
            if "-" in span:
                continue

        if int(hour) > 23:
            continue

        qualified = bool(minutes or suffix)
        if not qualified:
            before = low[max(0, match.start() - 4): match.start()]
            qualified = "at " in before or "@" in before
        if not qualified:
            continue

        if suffix:
            return f"{hour}{':' + minutes if minutes else ''}{suffix.replace('.', '')}"
        return f"{hour}:{minutes}" if minutes else f"{hour}:00"

    return None


def _find_name(text: str, day: str | None, time: str | None) -> str | None:
    """Whatever is left once the question words are taken out.

    Deliberately permissive: honorifics stay ("Bhavana ma'am"), because
    the MCP server's fuzzy lookup handles them and a student who writes
    "ma'am" means it.
    """
    cleaned = ISO_DATE_RE.sub(" ", text)
    cleaned = TIME_RE.sub(" ", cleaned)

    words = []
    for raw in re.split(r"[\s,?.!]+", cleaned):
        word = raw.strip()
        if not word:
            continue
        if word.lower().strip("'") in NOISE:
            continue
        if word.lower() in WEEKDAYS:
            continue
        words.append(word)

    name = " ".join(words).strip()
    # One stray letter is noise, not a name.
    return name if len(name) > 1 else None
