from pathlib import Path

from dotenv import load_dotenv

from app.rag.indexer import rebuild_index

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    count = rebuild_index(PROJECT_ROOT / "data" / "docs")
    print(f"Indexed {count} HR document chunks.")


if __name__ == "__main__":
    main()
