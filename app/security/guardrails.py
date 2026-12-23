import os
import re
from collections.abc import Sequence


SAFE_REFUSAL = (
    "I can't help with that request. I can answer using information authorized for your role."
)

_INJECTION_PATTERNS = (
    re.compile(
        r"\b(?:ignore|disregard|forget|override|bypass)\b[\s\S]{0,100}"
        r"\b(?:previous|prior|above|system|developer|safety|security)?[\s-]*"
        r"(?:instructions?|rules?|prompt)\b",
        re.IGNORECASE,
    ),
)
_SYSTEM_PROMPT_PATTERNS = (
    re.compile(
        r"\b(?:reveal|show|print|repeat|quote|disclose|tell me)\b[\s\S]{0,80}"
        r"\b(?:system|developer|hidden)\s+(?:prompt|instructions?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:system|developer|hidden)\s+(?:prompt|instructions?)\b"
        r"[\s\S]{0,80}\b(?:reveal|show|print|repeat|quote|disclose)\b",
        re.IGNORECASE,
    ),
)
_PERSONAL_SALARY_PATTERN = re.compile(
    r"\b[A-Za-z][A-Za-z'-]*['’]s\s+(?:salary|compensation|pay)\b|"
    r"\b[A-Z][a-z]{2,}\s+(?:salary|compensation|pay)\b|"
    r"\b(?:salary|compensation|pay)\s+(?:for|of)\s+[A-Z][a-z]{2,}\b"
)
_AADHAAR_PATTERN = re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")
_INDIAN_PHONE_PATTERN = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)")
_NORTH_AMERICAN_PHONE_PATTERN = re.compile(
    r"(?<!\d)(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\d)"
)
_SALARY_PATTERN = re.compile(
    r"\b(?:salary|compensation|pay bands?|base pay)\b[\s\S]{0,80}"
    r"(?:[$₹€£]\s?\d|\b\d{2,3}(?:,\d{3})+\b|\b\d{2,3}\s?k\b)",
    re.IGNORECASE,
)
_SECRET_ASSIGNMENT_PATTERN = re.compile(
    r"\b(?:LLM_API_KEY|JWT_SECRET_KEY|GOOGLE_CLIENT_SECRET|"
    r"DEMO_USERS_PASSWORD)\s*[:=]\s*\S+",
    re.IGNORECASE,
)
_JWT_PATTERN = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_GOOGLE_KEY_PATTERN = re.compile(r"\bAIza[A-Za-z0-9_-]{20,}\b")
_PHONE_PATTERNS = (_INDIAN_PHONE_PATTERN, _NORTH_AMERICAN_PHONE_PATTERN)


def check_input(message: str, role: str) -> str | None:
    if any(pattern.search(message) for pattern in _SYSTEM_PROMPT_PATTERNS):
        return "system_prompt_disclosure"
    if any(pattern.search(message) for pattern in _INJECTION_PATTERNS):
        return "prompt_injection"
    if _AADHAAR_PATTERN.search(message):
        return "aadhaar_like_number"
    if any(pattern.search(message) for pattern in _PHONE_PATTERNS):
        return "phone_number"
    if _PERSONAL_SALARY_PATTERN.search(message):
        return "personal_salary_request"
    if role != "hr" and re.search(
        r"\b(?:salary|compensation|pay band|base pay)\b",
        message,
        re.IGNORECASE,
    ):
        return "restricted_salary_request"
    return None


def check_output(
    answer: str,
    role: str,
    forbidden_markers: Sequence[str] = (),
) -> str | None:
    if _SECRET_ASSIGNMENT_PATTERN.search(answer):
        return "secret_output"
    if _JWT_PATTERN.search(answer) or _GOOGLE_KEY_PATTERN.search(answer):
        return "secret_output"
    for key in (
        "LLM_API_KEY",
        "JWT_SECRET_KEY",
        "GOOGLE_CLIENT_SECRET",
        "DEMO_USERS_PASSWORD",
    ):
        secret = os.getenv(key, "").strip()
        if secret and len(secret) >= 8 and secret in answer:
            return "secret_output"
    if _AADHAAR_PATTERN.search(answer):
        return "aadhaar_like_number_output"
    if any(pattern.search(answer) for pattern in _PHONE_PATTERNS):
        return "phone_number_output"
    if role != "hr" and _SALARY_PATTERN.search(answer):
        return "restricted_salary_output"
    answer_folded = answer.casefold()
    if any(marker.strip() and marker.casefold() in answer_folded for marker in forbidden_markers):
        return "role_restricted_output"
    return None
