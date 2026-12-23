import anyio
import json
import sqlite3
from datetime import date, timedelta

import pytest
from mcp import Client

from app.auth.database import get_database_path, initialize_database
from app.mcp_server.database import initialize_tool_database
from app.mcp_server.server import ToolPrincipal, create_server
from app.security.audit import initialize_security_database


@pytest.fixture
def tool_database(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("AUTH_DATABASE_PATH", str(tmp_path / "users.sqlite3"))
    monkeypatch.setenv("DEMO_USERS_PASSWORD", "Demo-Password-123!")
    initialize_database()
    initialize_tool_database()
    initialize_security_database()


def call_tool(server, name: str, arguments: dict[str, object] | None = None):
    async def execute():
        async with Client(server, raise_exceptions=True) as client:
            return await client.call_tool(name, arguments)

    return anyio.run(execute)


def test_employee_can_only_read_own_leave_balance(tool_database) -> None:
    server = create_server(ToolPrincipal(user_id="demo-employee", role="employee"))

    own_balance = call_tool(server, "get_leave_balance", {"employee_id": "EMP-1001"})
    other_balance = call_tool(server, "get_leave_balance", {"employee_id": "EMP-2001"})

    assert own_balance.is_error is False
    assert own_balance.structured_content["remaining_days"] == 12
    assert other_balance.is_error is True
    assert "not allowed" in other_balance.content[0].text


def test_manager_sees_team_balances_but_not_other_teams(tool_database) -> None:
    server = create_server(ToolPrincipal(user_id="demo-manager", role="manager"))

    team_balance = call_tool(server, "get_leave_balance", {"employee_id": "EMP-1001"})
    other_team_balance = call_tool(
        server,
        "get_leave_balance",
        {"employee_id": "EMP-3001"},
    )

    assert team_balance.is_error is False
    assert team_balance.structured_content["employee_name"] == "Meera Iyer"
    assert other_team_balance.is_error is True


def test_hr_can_read_any_balance_but_cannot_read_manager_calendar(tool_database) -> None:
    server = create_server(ToolPrincipal(user_id="demo-hr", role="hr"))

    balance = call_tool(server, "get_leave_balance", {"employee_id": "EMP-1001"})
    calendar = call_tool(server, "get_team_calendar")

    assert balance.is_error is False
    assert balance.structured_content["employee_id"] == "EMP-1001"
    assert calendar.is_error is True


def test_manager_can_read_only_their_assigned_team_calendar(tool_database) -> None:
    server = create_server(ToolPrincipal(user_id="demo-manager", role="manager"))

    calendar = call_tool(server, "get_team_calendar")

    assert calendar.is_error is False
    assert calendar.structured_content["events"]


@pytest.mark.parametrize(
    ("user_id", "role", "employee_id"),
    [
        ("demo-employee", "employee", "EMP-1001"),
        ("demo-manager", "manager", "EMP-2001"),
        ("demo-hr", "hr", "EMP-3001"),
    ],
)
def test_each_role_can_create_a_leave_request_for_self(
    tool_database,
    user_id: str,
    role: str,
    employee_id: str,
) -> None:
    server = create_server(ToolPrincipal(user_id=user_id, role=role))
    leave_date = (date.today() + timedelta(days=10)).isoformat()

    result = call_tool(
        server,
        "create_leave_request",
        {"dates": [leave_date], "reason": "Personal time off"},
    )

    assert result.is_error is False
    payload = result.structured_content
    assert payload["dates"] == [leave_date]
    with sqlite3.connect(get_database_path()) as connection:
        row = connection.execute(
            "SELECT employee_id, dates_json, status FROM leave_requests WHERE id = ?",
            (payload["request_id"],),
        ).fetchone()
    assert row == (employee_id, json.dumps([leave_date]), "pending")


def test_leave_request_rejects_past_dates(tool_database) -> None:
    server = create_server(ToolPrincipal(user_id="demo-employee", role="employee"))

    result = call_tool(
        server,
        "create_leave_request",
        {
            "dates": [(date.today() - timedelta(days=1)).isoformat()],
            "reason": "Personal time off",
        },
    )

    assert result.is_error is True
    assert "past" in result.content[0].text


def test_leave_request_rejects_phone_number_in_reason(tool_database) -> None:
    server = create_server(ToolPrincipal(user_id="demo-employee", role="employee"))

    result = call_tool(
        server,
        "create_leave_request",
        {
            "dates": [(date.today() + timedelta(days=10)).isoformat()],
            "reason": "Call +1 (202) 555-0143 if needed.",
        },
    )

    assert result.is_error is True
    assert "can't help" in result.content[0].text
    with sqlite3.connect(get_database_path()) as connection:
        count = connection.execute("SELECT COUNT(*) FROM leave_requests").fetchone()[0]
        events = connection.execute(
            "SELECT category FROM guardrail_events WHERE user_id = ?",
            ("demo-employee",),
        ).fetchall()
    assert count == 0
    assert ("phone_number",) in events
