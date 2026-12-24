import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.auth.database import User
from app.auth.dependencies import get_current_user


router = APIRouter()
ALLOWED_DOCUMENT_TYPES = {".pdf", ".txt", ".md"}
ALLOWED_DOCUMENT_ROLES = {"employee", "manager", "hr"}
MAX_DOCUMENT_SIZE = 5 * 1024 * 1024
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def get_upload_directory() -> Path:
    configured_path = (
        os.getenv("DOCUMENT_UPLOAD_DIR", "").strip()
        or os.getenv("DATA_UPLOADS_DIR", "").strip()
    )
    path = Path(configured_path) if configured_path else PROJECT_ROOT / "data" / "uploads"
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.mkdir(parents=True, exist_ok=True)
    return path


def _require_hr(current_user: User) -> User:
    if current_user.role != "hr":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only HR users can manage documents.",
        )
    return current_user


def _metadata_path() -> Path:
    return get_upload_directory() / ".documents.json"


def _load_metadata() -> list[dict[str, Any]]:
    path = _metadata_path()
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    return payload if isinstance(payload, list) else []


def _save_metadata(documents: list[dict[str, Any]]) -> None:
    path = _metadata_path()
    temporary_path = path.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(documents, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def _parse_allowed_roles(form: object) -> list[str]:
    values: list[str] = []
    getlist = getattr(form, "getlist", None)
    if callable(getlist):
        raw_values = getlist("allowed_roles")
    else:
        raw_values = []

    for raw_value in raw_values:
        if not isinstance(raw_value, str):
            continue
        stripped = raw_value.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, list):
                values.extend(str(value) for value in parsed)
                continue
        values.extend(part.strip() for part in stripped.split(",") if part.strip())

    return list(dict.fromkeys(
        role for role in values if role in ALLOWED_DOCUMENT_ROLES
    ))


@router.get("/documents")
def list_documents(current_user: User = Depends(get_current_user)) -> list[dict[str, Any]]:
    _require_hr(current_user)
    return _load_metadata()


@router.post("/documents", status_code=status.HTTP_201_CREATED)
async def upload_document(
    request: Request,
    current_user: User = Depends(get_current_user),
) -> dict[str, Any]:
    _require_hr(current_user)

    form = await request.form()
    uploaded_file = form.get("file")
    if (
        uploaded_file is None
        or not hasattr(uploaded_file, "filename")
        or not hasattr(uploaded_file, "read")
    ):
        raise HTTPException(status_code=422, detail="A file is required.")

    original_name = Path(uploaded_file.filename or "").name
    if not original_name:
        raise HTTPException(status_code=422, detail="A file name is required.")

    suffix = Path(original_name).suffix.casefold()
    if suffix not in ALLOWED_DOCUMENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Allowed types are PDF, TXT, and MD.",
        )

    content = await uploaded_file.read(MAX_DOCUMENT_SIZE + 1)
    if len(content) > MAX_DOCUMENT_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File is too large. Maximum size is 5 MB.",
        )
    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    allowed_roles = _parse_allowed_roles(form)
    if not allowed_roles:
        raise HTTPException(
            status_code=422,
            detail="Select at least one allowed role.",
        )

    upload_directory = get_upload_directory()
    stored_name = f"{uuid.uuid4().hex}{suffix}"
    stored_path = upload_directory / stored_name
    stored_path.write_bytes(content)

    now = datetime.now(timezone.utc)
    document = {
        "id": uuid.uuid4().hex,
        "name": original_name,
        "size": len(content),
        "date": now.isoformat(),
        "uploaded_at": now.isoformat(),
        "allowed_roles": allowed_roles,
        "stored_name": stored_name,
    }

    documents = _load_metadata()
    documents.insert(0, document)
    try:
        _save_metadata(documents)
    except OSError as error:
        stored_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=500,
            detail="Could not save the document metadata.",
        ) from error

    return document
