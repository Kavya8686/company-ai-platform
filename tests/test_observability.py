import json
import logging

from fastapi.testclient import TestClient

from app.main import app
from app.observability.database import get_request_event


def test_request_middleware_returns_and_persists_request_id(
    tmp_path,
    monkeypatch,
    caplog,
) -> None:
    monkeypatch.setenv(
        "OBSERVABILITY_DATABASE_PATH",
        str(tmp_path / "observability.sqlite3"),
    )
    with caplog.at_level(logging.INFO, logger="app.request"):
        response = TestClient(app).get(
            "/health",
            headers={"X-Request-ID": "test-request-123"},
        )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "test-request-123"
    event = get_request_event("test-request-123")
    assert event is not None
    assert event[:4] == ("test-request-123", "GET", "/health", 200)
    assert event[10] == "not_applicable"

    log_entry = next(
        json.loads(record.message)
        for record in caplog.records
        if record.name == "app.request"
    )
    assert log_entry["request_id"] == "test-request-123"
    assert log_entry["status_code"] == 200


def test_invalid_supplied_request_id_is_replaced(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(
        "OBSERVABILITY_DATABASE_PATH",
        str(tmp_path / "observability.sqlite3"),
    )
    response = TestClient(app).get(
        "/health",
        headers={"X-Request-ID": "bad\r\nforged: yes"},
    )

    generated_request_id = response.headers["X-Request-ID"]
    assert generated_request_id != "bad\r\nforged: yes"
    assert get_request_event(generated_request_id) is not None
