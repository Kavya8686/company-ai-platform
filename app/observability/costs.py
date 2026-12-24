import math
import os


def estimate_llm_cost_usd(
    input_tokens: int,
    output_tokens: int,
) -> float | None:
    input_rate = os.getenv("LLM_INPUT_USD_PER_MILLION_TOKENS", "").strip()
    output_rate = os.getenv("LLM_OUTPUT_USD_PER_MILLION_TOKENS", "").strip()
    if not input_rate or not output_rate:
        return None

    try:
        input_rate_value = float(input_rate)
        output_rate_value = float(output_rate)
    except ValueError as error:
        raise ValueError("LLM token pricing rates must be numeric.") from error
    if (
        not math.isfinite(input_rate_value)
        or not math.isfinite(output_rate_value)
        or input_rate_value < 0
        or output_rate_value < 0
    ):
        raise ValueError("LLM token pricing rates must be finite and non-negative.")

    return (
        input_tokens * input_rate_value + output_tokens * output_rate_value
    ) / 1_000_000
