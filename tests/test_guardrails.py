from app.security.guardrails import check_input, check_output


def test_hr_can_ask_about_salary_bands_but_not_an_individual_salary() -> None:
    assert check_input("What are the HR salary bands?", "hr") is None
    assert check_input("What is Meera's salary?", "hr") == "personal_salary_request"


def test_output_guard_detects_content_for_another_team() -> None:
    assert (
        check_output(
            "Aarav Shah has 16 days remaining.",
            "employee",
            forbidden_markers=["Aarav Shah", "EMP-2001"],
        )
        == "role_restricted_output"
    )
