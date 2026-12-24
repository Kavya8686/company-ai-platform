import json
import logging
import re
import time
import uuid

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from app.observability.context import (
    RequestObservation,
    reset_current_observation,
    set_current_observation,
)
from app.observability.database import record_request_event


_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_logger = logging.getLogger("app.request")


class RequestObservabilityMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        supplied_request_id = request.headers.get("X-Request-ID", "")
        request_id = (
            supplied_request_id
            if _REQUEST_ID_PATTERN.fullmatch(supplied_request_id)
            else uuid.uuid4().hex
        )
        observation = RequestObservation(request_id=request_id)
        context_token = set_current_observation(observation)
        request.state.request_id = request_id
        started_at = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        except Exception as error:
            observation.error_code = type(error).__name__
            raise
        finally:
            latency_ms = (time.perf_counter() - started_at) * 1000
            if status_code >= 400 and observation.error_code is None:
                observation.error_code = f"http_{status_code}"
            if status_code >= 500 and observation.assistant_route is None:
                observation.assistant_route = "error"
            record_request_event(
                observation,
                request.method,
                request.url.path,
                status_code,
                latency_ms,
            )
            log_entry = {
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": status_code,
                "latency_ms": round(latency_ms, 3),
                "input_tokens": observation.input_tokens,
                "output_tokens": observation.output_tokens,
                "estimated_cost_usd": observation.estimated_cost_usd,
                "model": observation.model,
                "assistant_route": observation.assistant_route,
                "cache_status": observation.cache_status,
                "guardrail_block": observation.guardrail_block,
                "error_code": observation.error_code,
            }
            log_method = _logger.error if status_code >= 500 else (
                _logger.warning if status_code >= 400 else _logger.info
            )
            log_method(json.dumps(log_entry, separators=(",", ":"), sort_keys=True))
            reset_current_observation(context_token)
