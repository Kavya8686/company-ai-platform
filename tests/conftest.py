import pytest


@pytest.fixture(autouse=True)
def isolate_observability_database(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv(
        "OBSERVABILITY_DATABASE_PATH",
        str(tmp_path / "observability.sqlite3"),
    )
