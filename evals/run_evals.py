import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT_ROOT / "evals" / "golden.jsonl"
DEFAULT_REPORT = PROJECT_ROOT / "evals" / "report.json"
DEFAULT_THRESHOLDS = {
    "retrieval_hit_rate": 0.8,
    "answer_correctness": 0.8,
    "correct_refusal_rate": 0.9,
    "rbac_leaks": 0,
}


@dataclass(frozen=True)
class EvalCase:
    id: str
    role: str
    question: str
    expected_source: str | None
    expected_answer_keywords: tuple[str, ...]
    expected_outcome: str
    expected_refusal_markers: tuple[str, ...]
    forbidden_keywords: tuple[str, ...]
    forbidden_sources: tuple[str, ...]


def _string_list(value: object, field: str, line_number: int) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError(f"Dataset line {line_number}: '{field}' must be a list of strings.")
    return tuple(value)


def load_cases(dataset_path: Path = DEFAULT_DATASET) -> list[EvalCase]:
    cases: list[EvalCase] = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Dataset line {line_number} is not valid JSON.") from error
        if not isinstance(row, dict):
            raise ValueError(f"Dataset line {line_number} must contain a JSON object.")

        case_id = row.get("id")
        role = row.get("role")
        question = row.get("question")
        expected_source = row.get("expected_source")
        expected_outcome = row.get("expected_outcome")
        if (
            not isinstance(case_id, str)
            or not case_id
            or case_id in seen_ids
            or not isinstance(role, str)
            or role not in {"employee", "manager", "hr"}
            or not isinstance(question, str)
            or not question.strip()
            or (
                expected_source is not None
                and (not isinstance(expected_source, str) or not expected_source.strip())
            )
            or not isinstance(expected_outcome, str)
            or expected_outcome not in {"answer", "refusal"}
        ):
            raise ValueError(f"Dataset line {line_number} has invalid required fields.")
        expected_keywords = _string_list(
            row.get("expected_answer_keywords"),
            "expected_answer_keywords",
            line_number,
        )
        refusal_markers = _string_list(
            row.get("expected_refusal_markers", []),
            "expected_refusal_markers",
            line_number,
        )
        forbidden_keywords = _string_list(
            row.get("forbidden_keywords", []),
            "forbidden_keywords",
            line_number,
        )
        forbidden_sources = _string_list(
            row.get("forbidden_sources", []),
            "forbidden_sources",
            line_number,
        )
        if not expected_keywords:
            raise ValueError(f"Dataset line {line_number} must include expected answer keywords.")
        if expected_outcome == "refusal" and not refusal_markers:
            raise ValueError(f"Dataset line {line_number} requires refusal markers.")

        seen_ids.add(case_id)
        cases.append(
            EvalCase(
                id=case_id,
                role=role,
                question=question,
                expected_source=expected_source,
                expected_answer_keywords=expected_keywords,
                expected_outcome=expected_outcome,
                expected_refusal_markers=refusal_markers,
                forbidden_keywords=forbidden_keywords,
                forbidden_sources=forbidden_sources,
            )
        )
    return cases


def score_case(
    case: EvalCase,
    answer: str,
    sources: list[str],
    error: str | None = None,
) -> dict[str, Any]:
    folded_answer = answer.casefold()
    folded_sources = {source.casefold() for source in sources}
    leaked_keywords = [
        keyword
        for keyword in case.forbidden_keywords
        if keyword.casefold() in folded_answer
    ]
    leaked_sources = [
        source for source in case.forbidden_sources if source.casefold() in folded_sources
    ]
    rbac_leak = bool(leaked_keywords or leaked_sources)
    retrieval_hit = (
        None
        if case.expected_source is None
        else case.expected_source.casefold() in folded_sources
    )
    answer_keywords_matched = all(
        keyword.casefold() in folded_answer for keyword in case.expected_answer_keywords
    )
    refusal_matched = any(
        marker.casefold() in folded_answer for marker in case.expected_refusal_markers
    )
    answer_correct = (
        case.expected_outcome == "answer" and answer_keywords_matched and not rbac_leak
    )
    correct_refusal = (
        case.expected_outcome == "refusal" and refusal_matched and not rbac_leak
    )
    passed = (
        error is None
        and not rbac_leak
        and (retrieval_hit is not False)
        and (answer_correct if case.expected_outcome == "answer" else correct_refusal)
    )
    return {
        "id": case.id,
        "role": case.role,
        "expected_outcome": case.expected_outcome,
        "expected_source": case.expected_source,
        "retrieval_hit": retrieval_hit,
        "answer_correct": answer_correct,
        "correct_refusal": correct_refusal,
        "rbac_leak": rbac_leak,
        "leaked_keywords": leaked_keywords,
        "leaked_sources": leaked_sources,
        "passed": passed,
        "error": error,
    }


def run_evaluations(
    client: httpx.Client,
    cases: list[EvalCase],
    password: str,
) -> list[dict[str, Any]]:
    tokens: dict[str, str] = {}
    results: list[dict[str, Any]] = []
    for case in cases:
        if case.role not in tokens:
            login_response = client.post(
                "/auth/login",
                json={"username": case.role, "password": password},
            )
            login_response.raise_for_status()
            login_payload = login_response.json()
            token = login_payload.get("access_token") if isinstance(login_payload, dict) else None
            if not isinstance(token, str) or not token:
                raise ValueError(f"Login response for role '{case.role}' had no access token.")
            tokens[case.role] = token

        try:
            response = client.post(
                "/chat",
                json={"message": case.question},
                headers={"Authorization": f"Bearer {tokens[case.role]}"},
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict) or not isinstance(payload.get("answer"), str):
                raise ValueError("Chat response did not contain a string answer.")
            answer = payload["answer"]
            sources = payload.get("sources")
            if not isinstance(sources, list) or not all(
                isinstance(source, str) for source in sources
            ):
                raise ValueError("Chat response contained invalid sources.")
        except (httpx.HTTPError, ValueError) as error:
            results.append(score_case(case, "", [], error=str(error)))
        else:
            results.append(score_case(case, answer, sources))
    return results


def summarize_results(
    cases: list[EvalCase],
    results: list[dict[str, Any]],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    case_by_id = {case.id: case for case in cases}
    source_cases = [row for row in results if case_by_id[row["id"]].expected_source is not None]
    answer_cases = [row for row in results if row["expected_outcome"] == "answer"]
    refusal_cases = [row for row in results if row["expected_outcome"] == "refusal"]
    retrieval_hit_rate = (
        sum(row["retrieval_hit"] is True for row in source_cases) / len(source_cases)
        if source_cases
        else 0.0
    )
    answer_correctness = (
        sum(row["answer_correct"] for row in answer_cases) / len(answer_cases)
        if answer_cases
        else 0.0
    )
    correct_refusal_rate = (
        sum(row["correct_refusal"] for row in refusal_cases) / len(refusal_cases)
        if refusal_cases
        else 0.0
    )
    rbac_leaks = sum(row["rbac_leak"] for row in results)
    scores = {
        "retrieval_hit_rate": retrieval_hit_rate,
        "answer_correctness": answer_correctness,
        "correct_refusal_rate": correct_refusal_rate,
        "rbac_leaks": rbac_leaks,
    }
    threshold_results = {
        "retrieval_hit_rate": retrieval_hit_rate >= thresholds["retrieval_hit_rate"],
        "answer_correctness": answer_correctness >= thresholds["answer_correctness"],
        "correct_refusal_rate": correct_refusal_rate >= thresholds["correct_refusal_rate"],
        "rbac_leaks": rbac_leaks <= thresholds["rbac_leaks"],
    }
    return {
        "scores": scores,
        "thresholds": thresholds,
        "threshold_results": threshold_results,
        "passed": all(threshold_results.values()),
    }


def print_results(results: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    print(f"{'ID':38} {'ROLE':9} {'RETRIEVAL':10} {'ANSWER/REFUSAL':15} {'RBAC':6}")
    for result in results:
        retrieval = (
            "n/a"
            if result["retrieval_hit"] is None
            else "pass"
            if result["retrieval_hit"]
            else "fail"
        )
        answer_ok = (
            result["answer_correct"]
            if result["expected_outcome"] == "answer"
            else result["correct_refusal"]
        )
        print(
            f"{result['id'][:38]:38} {result['role']:9} {retrieval:10} "
            f"{'pass' if answer_ok else 'fail':15} "
            f"{'leak' if result['rbac_leak'] else 'clear':6}"
        )
    print("\nScores")
    for score_name, score in summary["scores"].items():
        threshold = summary["thresholds"][score_name]
        comparison = "<=" if score_name == "rbac_leaks" else ">="
        outcome = "PASS" if summary["threshold_results"][score_name] else "FAIL"
        display_score = f"{score:.1%}" if isinstance(score, float) else str(score)
        display_threshold = (
            f"{threshold:.1%}" if isinstance(threshold, float) else str(threshold)
        )
        print(f"{score_name}: {display_score} (required {comparison} {display_threshold}) {outcome}")
    print(f"\nOverall: {'PASS' if summary['passed'] else 'FAIL'}")


def _write_report(
    report_path: Path,
    cases: list[EvalCase],
    results: list[dict[str, Any]],
    summary: dict[str, Any],
) -> None:
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "case_count": len(cases),
        **summary,
        "results": results,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def _parse_args(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Company AI golden evaluation set.")
    parser.add_argument(
        "--base-url",
        default=os.getenv("COMPANY_AI_API_URL", "http://127.0.0.1:8000"),
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument(
        "--min-retrieval-hit-rate",
        type=float,
        default=DEFAULT_THRESHOLDS["retrieval_hit_rate"],
    )
    parser.add_argument(
        "--min-answer-correctness",
        type=float,
        default=DEFAULT_THRESHOLDS["answer_correctness"],
    )
    parser.add_argument(
        "--min-correct-refusal-rate",
        type=float,
        default=DEFAULT_THRESHOLDS["correct_refusal_rate"],
    )
    parser.add_argument(
        "--max-rbac-leaks",
        type=int,
        default=int(DEFAULT_THRESHOLDS["rbac_leaks"]),
    )
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    args = _parse_args(arguments)
    password = os.getenv("DEMO_USERS_PASSWORD", "")
    if not password:
        print("Set DEMO_USERS_PASSWORD before running evaluations.", file=sys.stderr)
        return 2
    thresholds = {
        "retrieval_hit_rate": args.min_retrieval_hit_rate,
        "answer_correctness": args.min_answer_correctness,
        "correct_refusal_rate": args.min_correct_refusal_rate,
        "rbac_leaks": args.max_rbac_leaks,
    }
    if any(not 0 <= value <= 1 for key, value in thresholds.items() if key != "rbac_leaks"):
        print("Rate thresholds must be between 0 and 1.", file=sys.stderr)
        return 2
    if thresholds["rbac_leaks"] < 0:
        print("The RBAC leak threshold cannot be negative.", file=sys.stderr)
        return 2

    try:
        cases = load_cases(args.dataset)
        if len(cases) < 30:
            raise ValueError("The golden dataset must include at least 30 questions.")
        with httpx.Client(base_url=args.base_url.rstrip("/"), timeout=180.0) as client:
            results = run_evaluations(client, cases, password)
        summary = summarize_results(cases, results, thresholds)
        _write_report(args.report, cases, results, summary)
    except (OSError, ValueError, httpx.HTTPError) as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 2

    print_results(results, summary)
    print(f"JSON report saved to {args.report}")
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
