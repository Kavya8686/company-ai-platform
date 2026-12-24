import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from app.observability.context import RequestObservation


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_observability_database_path() -> Path:
    configured_path = os.getenv("OBSERVABILITY_DATABASE_PATH", "").strip()
    if not configured_path:
        return PROJECT_ROOT / "data" / "observability.sqlite3"

    path = Path(configured_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


@contextmanager
def _connection() -> Iterator[sqlite3.Connection]:
    path = get_observability_database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_observability_database() -> None:
    with _connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS request_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT NOT NULL,
                method TEXT NOT NULL,
                path TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                latency_ms REAL NOT NULL,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                estimated_cost_usd REAL,
                model TEXT,
                assistant_route TEXT,
                cache_status TEXT NOT NULL,
                guardrail_block TEXT,
                error_code TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_request_events_created_at "
            "ON request_events(created_at)"
        )


def record_request_event(
    observation: RequestObservation,
    method: str,
    path: str,
    status_code: int,
    latency_ms: float,
) -> None:
    initialize_observability_database()
    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO request_events (
                request_id, method, path, status_code, latency_ms,
                input_tokens, output_tokens, estimated_cost_usd, model,
                assistant_route, cache_status, guardrail_block, error_code,
                created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                observation.request_id,
                method,
                path,
                status_code,
                latency_ms,
                observation.input_tokens,
                observation.output_tokens,
                observation.estimated_cost_usd,
                observation.model,
                observation.assistant_route,
                observation.cache_status,
                observation.guardrail_block,
                observation.error_code,
                datetime.now(timezone.utc).isoformat(),
            ),
        )


def get_request_event(request_id: str) -> tuple[object, ...] | None:
    initialize_observability_database()
    with _connection() as connection:
        return connection.execute(
            """
            SELECT request_id, method, path, status_code, latency_ms,
                   input_tokens, output_tokens, estimated_cost_usd, model,
                   assistant_route, cache_status, guardrail_block, error_code
            FROM request_events
            WHERE request_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (request_id,),
        ).fetchone()
