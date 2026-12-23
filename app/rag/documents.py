from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HRDocument:
    title: str
    allowed_roles: tuple[str, ...]
    source: str
    content: str


def load_document(path: Path) -> HRDocument:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"{path.name} must start with a metadata header.")

    try:
        header_end = lines.index("---", 1)
    except ValueError as error:
        raise ValueError(f"{path.name} has an unterminated metadata header.") from error

    metadata: dict[str, str] = {}
    for line in lines[1:header_end]:
        key, separator, value = line.partition(":")
        if not separator:
            raise ValueError(f"{path.name} has an invalid metadata line: {line}")
        metadata[key.strip()] = value.strip()

    title = metadata.get("title", "").strip()
    raw_roles = metadata.get("allowed_roles", "").strip().strip("[]")
    allowed_roles = tuple(
        role.strip().strip("\"'").casefold()
        for role in raw_roles.split(",")
        if role.strip().strip("\"'")
    )
    content = "\n".join(lines[header_end + 1 :]).strip()
    if not title or not allowed_roles or not content:
        raise ValueError(f"{path.name} must include title, allowed_roles, and content.")

    return HRDocument(
        title=title,
        allowed_roles=allowed_roles,
        source=path.name,
        content=content,
    )


def load_documents(directory: Path) -> list[HRDocument]:
    if not directory.is_dir():
        raise FileNotFoundError(f"HR documents directory does not exist: {directory}")

    documents = [load_document(path) for path in sorted(directory.glob("*.md"))]
    if not documents:
        raise FileNotFoundError(f"No Markdown HR documents found in {directory}.")
    return documents
