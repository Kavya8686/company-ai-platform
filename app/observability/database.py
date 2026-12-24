import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from app.observability.context import RequestObservation


PROJECT_ROOT = Path(__file__).resolve().parents[2]
_INITIALIZED_DATABASES: set[Path] = set()
_INITIALIZATION_LOCK = threading.Lock()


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


def ensure_observability_database() -> None:
    path = get_observability_database_path().resolve()
    with _INITIALIZATION_LOCK:
        if path in _INITIALIZED_DATABASES:
            return
        initialize_observability_database()
        _INITIALIZED_DATABASES.add(path)


def record_request_event(
    observation: RequestObservation,
    method: str,
    path: str,
    status_code: int,
    latency_ms: float,
) -> None:
    ensure_observability_database()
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
    ensure_observability_database()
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


def get_metrics_snapshot() -> dict[str, object]:
    ensure_observability_database()
    with _connection() as connection:
        connection.row_factory = sqlite3.Row
        totals = connection.execute(
            """
            SELECT COUNT(*) AS requests,
                   SUM(CASE WHEN status_code >= 400 THEN 1 ELSE 0 END) AS errors,
                   AVG(latency_ms) AS latency_ms_avg,
                   SUM(input_tokens) AS input_tokens,
                   SUM(output_tokens) AS output_tokens,
                   SUM(estimated_cost_usd) AS estimated_cost_usd,
                   COUNT(estimated_cost_usd) AS cost_estimates,
                   AVG(estimated_cost_usd) AS estimated_cost_usd_avg
            FROM request_events
            """
        ).fetchone()
        cache_counts = {
            row["cache_status"]: row["count"]
            for row in connection.execute(
                "SELECT cache_status, COUNT(*) AS count FROM request_events "
                "GROUP BY cache_status"
            )
        }
        route_counts = {
            row["assistant_route"]: row["count"]
            for row in connection.execute(
                """
                SELECT assistant_route, COUNT(*) AS count FROM request_events
                WHERE assistant_route IS NOT NULL
                GROUP BY assistant_route
                """
            )
        }
        model_counts = {
            row["model"]: row["count"]
            for row in connection.execute(
                """
                SELECT model, COUNT(*) AS count FROM request_events
                WHERE model IS NOT NULL
                GROUP BY model
                """
            )
        }
        guardrail_counts = {
            row["guardrail_block"]: row["count"]
            for row in connection.execute(
                """
                SELECT guardrail_block, COUNT(*) AS count FROM request_events
                WHERE guardrail_block IS NOT NULL
                GROUP BY guardrail_block
                """
            )
        }

    request_count = totals["requests"] or 0
    cost_estimate_count = totals["cost_estimates"] or 0
    input_tokens = totals["input_tokens"] or 0
    output_tokens = totals["output_tokens"] or 0
    total_cost = totals["estimated_cost_usd"]
    return {
        "totals": {
            "requests": request_count,
            "errors": totals["errors"] or 0,
            "latency_ms_avg": totals["latency_ms_avg"],
            "input_tokens": input_tokens,
            "input_tokens_avg": input_tokens / request_count if request_count else 0,
            "output_tokens": output_tokens,
            "output_tokens_avg": output_tokens / request_count if request_count else 0,
            "estimated_cost_usd": total_cost,
            "estimated_cost_usd_avg": totals["estimated_cost_usd_avg"],
            "cost_estimates": cost_estimate_count,
        },
        "cache": {
            "hit": cache_counts.get("hit", 0),
            "miss": cache_counts.get("miss", 0),
            "not_applicable": cache_counts.get("not_applicable", 0),
        },
        "routes": route_counts,
        "models": model_counts,
        "guardrail_blocks": {
            "total": sum(guardrail_counts.values()),
            "by_category": guardrail_counts,
        },
    }
