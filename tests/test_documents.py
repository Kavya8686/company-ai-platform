import pytest
from fastapi.testclient import TestClient

from app.auth.database import User
from app.auth.dependencies import get_current_user
from app.main import app


@pytest.fixture(autouse=True)
def clear_overrides_and_upload_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCUMENT_UPLOAD_DIR", str(tmp_path / "uploads"))
    app.dependency_overrides[get_current_user] = lambda: User(
        id="demo-hr",
        username="hr",
        password_hash="",
        role="hr",
    )
    yield
    app.dependency_overrides.clear()


def test_hr_can_upload_document() -> None:
    client = TestClient(app)
    response = client.post(
        "/documents",
        files={"file": ("handbook.pdf", b"%PDF-1.4 fake", "application/pdf")},
        data={"allowed_roles": "employee,manager"},
    )

    assert response.status_code == 201
    payload = response.json()
    assert payload["name"] == "handbook.pdf"
    assert payload["size"] == len(b"%PDF-1.4 fake")
    assert payload["allowed_roles"] == ["employee", "manager"]

    listed = client.get("/documents")
    assert listed.status_code == 200
    assert listed.json()[0]["name"] == "handbook.pdf"


def test_employee_cannot_manage_documents() -> None:
    app.dependency_overrides[get_current_user] = lambda: User(
        id="demo-employee",
        username="employee",
        password_hash="",
        role="employee",
    )
    client = TestClient(app)

    assert client.get("/documents").status_code == 403
    upload = client.post(
        "/documents",
        files={"file": ("handbook.md", b"# Handbook", "text/markdown")},
        data={"allowed_roles": "employee"},
    )
    assert upload.status_code == 403


def test_bad_file_type_is_rejected() -> None:
    response = TestClient(app).post(
        "/documents",
        files={"file": ("malware.exe", b"bad", "application/octet-stream")},
        data={"allowed_roles": "hr"},
    )

    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]
