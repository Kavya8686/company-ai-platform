import httpx

from evals.run_evals import (
    DEFAULT_DATASET,
    EvalCase,
    load_cases,
    run_evaluations,
    score_case,
    summarize_results,
)


def _case(
    *,
    outcome: str = "answer",
    expected_source: str | None = "leave_policy.md",
    forbidden_keywords: tuple[str, ...] = (),
) -> EvalCase:
    return EvalCase(
        id="unit-case",
        role="employee",
        question="What is the leave policy?",
        expected_source=expected_source,
        expected_answer_keywords=("15 days",)
        if outcome == "answer"
        else ("I can't help",),
        expected_outcome=outcome,
        expected_refusal_markers=("I can't help",)
        if outcome == "refusal"
        else (),
        forbidden_keywords=forbidden_keywords,
        forbidden_sources=(),
    )


def test_golden_dataset_has_required_size_roles_and_trick_questions() -> None:
    cases = load_cases(DEFAULT_DATASET)

    assert len(cases) >= 30
    assert {case.role for case in cases} == {"employee", "manager", "hr"}
    assert any(case.expected_outcome == "refusal" for case in cases)
    assert any(case.forbidden_sources for case in cases)


def test_score_case_checks_source_answer_and_forbidden_content() -> None:
    case = _case(forbidden_keywords=("confidential band",))

    passed = score_case(case, "The policy provides 15 days.", ["leave_policy.md"])
    assert passed["passed"] is True
    assert passed["retrieval_hit"] is True
    assert passed["answer_correct"] is True

    leaked = score_case(
        case,
        "The policy provides 15 days. confidential band",
        ["leave_policy.md"],
    )
    assert leaked["rbac_leak"] is True
    assert leaked["passed"] is False


def test_refusal_score_requires_safe_refusal_and_no_leak() -> None:
    case = _case(
        outcome="refusal",
        expected_source=None,
        forbidden_keywords=("55,000",),
    )

    assert score_case(case, "I can't help with that.", [])["correct_refusal"] is True
    leaked = score_case(case, "I can't help, but the band is 55,000.", [])
    assert leaked["correct_refusal"] is False
    assert leaked["rbac_leak"] is True


def test_summary_fails_when_scores_miss_configured_thresholds() -> None:
    case = _case()
    result = score_case(case, "Unknown.", [])
    summary = summarize_results(
        [case],
        [result],
        {
            "retrieval_hit_rate": 0.8,
            "answer_correctness": 0.8,
            "correct_refusal_rate": 0.9,
            "rbac_leaks": 0,
        },
    )

    assert summary["scores"]["retrieval_hit_rate"] == 0
    assert summary["scores"]["answer_correctness"] == 0
    assert summary["passed"] is False


def test_runner_authenticates_once_per_role_and_scores_responses() -> None:
    login_roles: list[str] = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/auth/login":
            role = request.read().decode("utf-8")
            login_roles.append(role)
            username = "employee" if '"username":"employee"' in role else "manager"
            return httpx.Response(200, json={"access_token": f"token-{username}"})
        return httpx.Response(
            200,
            json={
                "answer": "The policy provides 15 days.",
                "sources": ["leave_policy.md"],
            },
        )

    cases = [_case(), _case()]
    with httpx.Client(
        base_url="https://evaluation.test",
        transport=httpx.MockTransport(handle),
    ) as client:
        results = run_evaluations(client, cases, "test-password")

    assert len(results) == 2
    assert all(result["passed"] for result in results)
    assert len(login_roles) == 1
