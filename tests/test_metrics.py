from fastapi.testclient import TestClient

from app.auth.database import User
from app.auth.dependencies import get_current_user
from app.main import app
from app.observability.context import RequestObservation
from app.observability.database import record_request_event


def _record_event(
    request_id: str,
    status_code: int,
    latency_ms: float,
    cache_status: str,
    route: str | None,
    guardrail_block: str | None = None,
) -> None:
    record_request_event(
        RequestObservation(
            request_id=request_id,
            assistant_route=route,
            input_tokens=10,
            output_tokens=20,
            estimated_cost_usd=0.05,
            model="test-model",
            cache_status=cache_status,
            guardrail_block=guardrail_block,
            error_code="http_502" if status_code >= 400 else None,
        ),
        "POST",
        "/chat",
        status_code,
        latency_ms,
    )


def test_hr_metrics_include_averages_totals_and_breakdowns() -> None:
    app.dependency_overrides[get_current_user] = lambda: User(
        id="demo-hr",
        username="hr",
        password_hash="",
        role="hr",
    )
    _record_event("successful-request", 200, 100, "miss", "rag")
    _record_event(
        "blocked-request",
        403,
        50,
        "hit",
        "guardrail_refusal",
        "prompt_injection",
    )

    try:
        response = TestClient(app).get("/metrics")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    metrics = response.json()
    assert metrics["totals"]["requests"] == 2
    assert metrics["totals"]["errors"] == 1
    assert metrics["totals"]["latency_ms_avg"] == 75
    assert metrics["totals"]["input_tokens"] == 20
    assert metrics["totals"]["output_tokens"] == 40
    assert metrics["totals"]["estimated_cost_usd"] == 0.1
    assert metrics["cache"] == {"hit": 1, "miss": 1, "not_applicable": 0}
    assert metrics["routes"] == {"guardrail_refusal": 1, "rag": 1}
    assert metrics["models"] == {"test-model": 2}
    assert metrics["guardrail_blocks"] == {
        "total": 1,
        "by_category": {"prompt_injection": 1},
    }


def test_metrics_are_forbidden_to_non_hr_users() -> None:
    app.dependency_overrides[get_current_user] = lambda: User(
        id="demo-employee",
        username="employee",
        password_hash="",
        role="employee",
    )
    try:
        response = TestClient(app).get("/metrics")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 403
