from contextvars import ContextVar, Token
from dataclasses import dataclass


@dataclass
class RequestObservation:
    request_id: str
    assistant_route: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float | None = None
    cost_estimate_complete: bool = True
    model_call_count: int = 0
    model: str | None = None
    cache_status: str = "not_applicable"
    guardrail_block: str | None = None
    error_code: str | None = None


_current_observation: ContextVar[RequestObservation | None] = ContextVar(
    "current_request_observation",
    default=None,
)


def set_current_observation(observation: RequestObservation) -> Token[RequestObservation | None]:
    return _current_observation.set(observation)


def reset_current_observation(token: Token[RequestObservation | None]) -> None:
    _current_observation.reset(token)


def get_current_observation() -> RequestObservation | None:
    return _current_observation.get()


def set_assistant_route(route: str) -> None:
    observation = get_current_observation()
    if observation is not None:
        observation.assistant_route = route


def set_cache_status(status: str) -> None:
    if status not in {"hit", "miss", "not_applicable"}:
        raise ValueError(f"Unsupported cache status: {status}")
    observation = get_current_observation()
    if observation is not None:
        observation.cache_status = status


def set_guardrail_block(category: str) -> None:
    observation = get_current_observation()
    if observation is not None:
        observation.guardrail_block = category


def add_model_usage(
    input_tokens: int,
    output_tokens: int,
    model: str,
    estimated_cost_usd: float | None,
) -> None:
    observation = get_current_observation()
    if observation is None:
        return
    observation.input_tokens += input_tokens
    observation.output_tokens += output_tokens
    observation.model_call_count += 1
    observation.model = model
    if estimated_cost_usd is None:
        observation.cost_estimate_complete = False
        observation.estimated_cost_usd = None
    elif observation.cost_estimate_complete:
        if observation.estimated_cost_usd is None:
            observation.estimated_cost_usd = 0.0
        observation.estimated_cost_usd += estimated_cost_usd


def set_error_code(error_code: str) -> None:
    observation = get_current_observation()
    if observation is not None:
        observation.error_code = error_code
