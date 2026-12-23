import json
import sqlite3
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path
from typing import Iterator

from app.auth.database import get_database_path


DEMO_PROFILES = (
    ("demo-employee", "EMP-1001", "Meera Iyer", "team-aurora", None),
    ("demo-manager", "EMP-2001", "Aarav Shah", "team-aurora", "team-aurora"),
    ("demo-hr", "EMP-3001", "Nisha Rao", "people-operations", None),
)

DEMO_BALANCES = (
    ("EMP-1001", 15, 3),
    ("EMP-2001", 20, 4),
    ("EMP-3001", 18, 2),
)


@contextmanager
def _connection() -> Iterator[sqlite3.Connection]:
    path: Path = get_database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_tool_database() -> None:
    with _connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS employee_profiles (
                user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                employee_id TEXT NOT NULL UNIQUE,
                display_name TEXT NOT NULL,
                team_id TEXT NOT NULL,
                managed_team_id TEXT
            );
            CREATE TABLE IF NOT EXISTS leave_balances (
                employee_id TEXT PRIMARY KEY
                    REFERENCES employee_profiles(employee_id) ON DELETE CASCADE,
                annual_days INTEGER NOT NULL CHECK (annual_days >= 0),
                used_days INTEGER NOT NULL CHECK (used_days >= 0)
            );
            CREATE TABLE IF NOT EXISTS leave_requests (
                id TEXT PRIMARY KEY,
                employee_id TEXT NOT NULL
                    REFERENCES employee_profiles(employee_id) ON DELETE CASCADE,
                dates_json TEXT NOT NULL,
                reason TEXT NOT NULL,
                status TEXT NOT NULL CHECK (status IN ('pending', 'approved', 'rejected')),
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS team_calendar (
                id INTEGER PRIMARY KEY,
                team_id TEXT NOT NULL,
                event_date TEXT NOT NULL,
                title TEXT NOT NULL,
                UNIQUE (team_id, event_date, title)
            );
            """
        )

        connection.executemany(
            """
            INSERT OR IGNORE INTO employee_profiles
                (user_id, employee_id, display_name, team_id, managed_team_id)
            VALUES (?, ?, ?, ?, ?)
            """,
            DEMO_PROFILES,
        )
        connection.executemany(
            """
            INSERT OR IGNORE INTO leave_balances (employee_id, annual_days, used_days)
            VALUES (?, ?, ?)
            """,
            DEMO_BALANCES,
        )
        today = date.today()
        connection.executemany(
            """
            INSERT OR IGNORE INTO team_calendar (team_id, event_date, title)
            VALUES (?, ?, ?)
            """,
            (
                (
                    "team-aurora",
                    (today + timedelta(days=offset)).isoformat(),
                    title,
                )
                for offset, title in (
                    (2, "Team planning"),
                    (7, "Project check-in"),
                )
            ),
        )


def get_employee_profile(user_id: str) -> sqlite3.Row | None:
    with _connection() as connection:
        return connection.execute(
            "SELECT * FROM employee_profiles WHERE user_id = ?",
            (user_id,),
        ).fetchone()


def get_employee_profile_by_employee_id(employee_id: str) -> sqlite3.Row | None:
    with _connection() as connection:
        return connection.execute(
            "SELECT * FROM employee_profiles WHERE employee_id = ?",
            (employee_id,),
        ).fetchone()


def get_leave_balance(employee_id: str) -> sqlite3.Row | None:
    with _connection() as connection:
        return connection.execute(
            """
            SELECT employee_profiles.employee_id, display_name, team_id,
                   annual_days, used_days, annual_days - used_days AS remaining_days
            FROM employee_profiles
            JOIN leave_balances USING (employee_id)
            WHERE employee_profiles.employee_id = ?
            """,
            (employee_id,),
        ).fetchone()


def create_leave_request(
    request_id: str,
    employee_id: str,
    dates: list[str],
    reason: str,
    created_at: str,
) -> None:
    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO leave_requests
                (id, employee_id, dates_json, reason, status, created_at)
            VALUES (?, ?, ?, ?, 'pending', ?)
            """,
            (request_id, employee_id, json.dumps(dates), reason, created_at),
        )


def get_team_calendar(team_id: str, today: str) -> list[sqlite3.Row]:
    with _connection() as connection:
        return connection.execute(
            """
            SELECT event_date, title FROM team_calendar
            WHERE team_id = ? AND event_date >= ?
            ORDER BY event_date
            """,
            (team_id, today),
        ).fetchall()


def get_forbidden_output_markers(user_id: str, role: str) -> list[str]:
    if role == "hr":
        return []
    with _connection() as connection:
        profiles = connection.execute(
            """
            SELECT user_id, employee_id, display_name, team_id
            FROM employee_profiles
            """
        ).fetchall()
        actor = connection.execute(
            "SELECT managed_team_id FROM employee_profiles WHERE user_id = ?",
            (user_id,),
        ).fetchone()

    managed_team_id = actor["managed_team_id"] if actor is not None else None
    forbidden: list[str] = []
    for profile in profiles:
        is_self = profile["user_id"] == user_id
        is_managed_team = (
            role == "manager"
            and managed_team_id is not None
            and profile["team_id"] == managed_team_id
        )
        if not is_self and not is_managed_team:
            forbidden.extend((profile["employee_id"], profile["display_name"]))
    return forbidden
