import logging
import sqlite3
from datetime import datetime, timezone

from app.auth.database import get_database_path


_logger = logging.getLogger(__name__)


def initialize_security_database() -> None:
    path = get_database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path, timeout=10) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS guardrail_events (
                id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                category TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def log_guardrail_event(user_id: str, category: str) -> None:
    path = get_database_path()
    with sqlite3.connect(path, timeout=10) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            """
            INSERT INTO guardrail_events (user_id, category, created_at)
            VALUES (?, ?, ?)
            """,
            (
                user_id,
                category,
                datetime.now(timezone.utc).isoformat(),
            ),
        )


def record_guardrail_event(user_id: str, category: str) -> None:
    try:
        log_guardrail_event(user_id, category)
    except sqlite3.Error:
        _logger.exception(
            "Could not persist guardrail event for user_id=%s category=%s",
            user_id,
            category,
        )
