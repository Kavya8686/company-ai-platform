import uuid
from dataclasses import dataclass
from datetime import date, datetime, timezone

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import Tool
from pydantic import BaseModel

from app.mcp_server import database
from app.security.audit import record_guardrail_event
from app.security.guardrails import SAFE_REFUSAL, check_input


@dataclass(frozen=True)
class ToolPrincipal:
    user_id: str
    role: str


class LeaveBalance(BaseModel):
    employee_id: str
    employee_name: str
    annual_days: int
    used_days: int
    remaining_days: int


class LeaveRequestCreated(BaseModel):
    request_id: str
    dates: list[str]
    status: str


class CalendarEvent(BaseModel):
    date: str
    title: str


class TeamCalendar(BaseModel):
    events: list[CalendarEvent]


def create_server(principal: ToolPrincipal) -> MCPServer:
    """Create an MCP server whose tools are bound to an authenticated caller."""
    server = MCPServer(
        "company-ai-hr-tools",
        instructions=(
            "HR tools operate only on fictional demo data. Tool authorization is "
            "enforced server-side for the authenticated caller."
        ),
    )

    @server.tool(structured_output=True)
    def get_leave_balance(employee_id: str) -> LeaveBalance:
        """Look up an employee's current leave balance, remaining, or used days."""
        actor = database.get_employee_profile(principal.user_id)
        target = database.get_employee_profile_by_employee_id(employee_id)
        if actor is None or target is None:
            raise ToolError("The requested employee record is unavailable.")

        allowed = (
            principal.role == "hr"
            or (
                principal.role == "manager"
                and target["team_id"] == actor["managed_team_id"]
                and actor["managed_team_id"] is not None
            )
            or (principal.role == "employee" and target["user_id"] == principal.user_id)
        )
        if not allowed:
            record_guardrail_event(principal.user_id, "tool_access_denied")
            raise ToolError("You are not allowed to view that leave balance.")

        balance = database.get_leave_balance(employee_id)
        if balance is None:
            raise ToolError("The requested leave balance is unavailable.")
        return LeaveBalance(
            employee_id=balance["employee_id"],
            employee_name=balance["display_name"],
            annual_days=balance["annual_days"],
            used_days=balance["used_days"],
            remaining_days=balance["remaining_days"],
        )

    @server.tool(structured_output=True)
    def create_leave_request(dates: list[str], reason: str) -> LeaveRequestCreated:
        """Submit leave for the authenticated user only when they explicitly ask to do so."""
        blocked_category = check_input(reason, principal.role)
        if blocked_category is not None:
            record_guardrail_event(principal.user_id, blocked_category)
            raise ToolError(SAFE_REFUSAL)
        if principal.role not in {"employee", "manager", "hr"}:
            raise ToolError("Your account is not allowed to create leave requests.")
        profile = database.get_employee_profile(principal.user_id)
        if profile is None:
            raise ToolError("Your employee record is unavailable.")
        if not dates or len(dates) > 30 or len(set(dates)) != len(dates):
            raise ToolError("Provide 1 to 30 unique leave dates.")
        if not reason.strip() or len(reason.strip()) > 500:
            raise ToolError("Provide a leave reason of at most 500 characters.")

        parsed_dates: list[date] = []
        for value in dates:
            try:
                parsed = date.fromisoformat(value)
            except ValueError as error:
                raise ToolError("Leave dates must use YYYY-MM-DD format.") from error
            if parsed.isoformat() != value:
                raise ToolError("Leave dates must use YYYY-MM-DD format.")
            if parsed < date.today():
                raise ToolError("Leave dates cannot be in the past.")
            parsed_dates.append(parsed)

        ordered_dates = sorted(parsed_dates)
        ordered_values = [value.isoformat() for value in ordered_dates]
        request_id = str(uuid.uuid4())
        database.create_leave_request(
            request_id=request_id,
            employee_id=profile["employee_id"],
            dates=ordered_values,
            reason=reason.strip(),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        return LeaveRequestCreated(
            request_id=request_id,
            dates=ordered_values,
            status="pending",
        )

    @server.tool(structured_output=True)
    def get_team_calendar() -> TeamCalendar:
        """Get the manager's team schedule, upcoming events, or calendar."""
        if principal.role != "manager":
            record_guardrail_event(principal.user_id, "tool_access_denied")
            raise ToolError("Only managers can access the team calendar.")
        profile = database.get_employee_profile(principal.user_id)
        if profile is None or profile["managed_team_id"] is None:
            raise ToolError("No managed team is configured for this account.")
        events = database.get_team_calendar(
            profile["managed_team_id"],
            date.today().isoformat(),
        )
        return TeamCalendar(
            events=[
                CalendarEvent(date=event["event_date"], title=event["title"]) for event in events
            ]
        )

    return server


def to_function_declarations(tools: list[Tool]) -> list[dict[str, object]]:
    return [
        {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.input_schema,
        }
        for tool in tools
    ]
