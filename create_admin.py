"""
create_admin.py — make the first events-board administrator.

    python create_admin.py
    python create_admin.py --username amrith

WHY THIS EXISTS
---------------
events_admin.py can add admins over HTTP, but POST /admin/users depends on
current_admin — you must already be signed in to create an account. That is
the right rule and it leaves a chicken-and-egg problem for the very first one,
which this solves from the machine that owns the database.

The password is read with getpass, so it is never echoed and never lands in
your shell history. Passing it as an argument is deliberately not supported:
anything on a command line is visible in the process list and saved to
.bash_history or PSReadLine.
"""

import argparse
import getpass
import sqlite3
import sys

import events_admin


def existing_admins() -> list[str]:
    with events_admin.connect() as db:
        rows = db.execute(
            "SELECT username FROM admin_users ORDER BY created_at"
        ).fetchall()
    return [r["username"] for r in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description="Create an events-board admin.")
    parser.add_argument("--username", help="prompted for if omitted")
    args = parser.parse_args()

    # Creates events.db and the uploads directory if this runs before the
    # server has ever started. Idempotent.
    events_admin.init_db()

    print(f"database: {events_admin.DB_PATH.resolve()}")
    current = existing_admins()
    print(f"existing admins: {', '.join(current) if current else 'none'}\n")

    username = args.username or input("username: ")
    username = username.strip().lower()
    if not username:
        print("Username cannot be empty.")
        return 1

    if username in current:
        print(f"'{username}' already exists. Delete the row first to replace it.")
        return 1

    password = getpass.getpass("password (min 8 chars): ")
    if password != getpass.getpass("repeat password: "):
        print("Passwords do not match.")
        return 1

    try:
        events_admin.create_user(username, password)
    except ValueError as err:
        print(err)
        return 1
    except sqlite3.IntegrityError:
        print(f"'{username}' already exists.")
        return 1

    print(f"\ncreated '{username}'.")

    # The one thing that will confuse them later if nobody says it.
    import os
    if not os.getenv("ADMIN_SECRET"):
        print(
            "\nWARNING: ADMIN_SECRET is not set, so events_admin.py generates a\n"
            "random signing key at every boot. The account you just made is\n"
            "permanent, but everyone is signed out whenever the server restarts\n"
            "— including on every --reload. Put a fixed value in .env:\n"
        )
        import secrets
        print(f"    ADMIN_SECRET={secrets.token_hex(32)}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())