import os
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from argon2 import PasswordHasher


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEMO_USERS = (
    ("employee", "employee"),
    ("manager", "manager"),
    ("hr", "hr"),
)


class AuthConfigurationError(RuntimeError):
    pass


@dataclass(frozen=True)
class User:
    id: str
    username: str
    password_hash: str
    role: str
    google_email: str | None = None


def get_database_path() -> Path:
    configured_path = os.getenv("AUTH_DATABASE_PATH", "").strip()
    if not configured_path:
        return PROJECT_ROOT / "data" / "users.sqlite3"

    path = Path(configured_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


@contextmanager
def _connection() -> Iterator[sqlite3.Connection]:
    path = get_database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database() -> None:
    with _connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('employee', 'manager', 'hr')),
                google_email TEXT UNIQUE
            );
            CREATE TABLE IF NOT EXISTS oauth_states (
                state_hash TEXT PRIMARY KEY,
                code_verifier TEXT NOT NULL,
                nonce TEXT NOT NULL,
                expires_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS oauth_codes (
                code_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                expires_at INTEGER NOT NULL
            );
            """
        )

        existing_usernames = {
            row["username"] for row in connection.execute("SELECT username FROM users")
        }
        missing_users = [
            (username, role) for username, role in DEMO_USERS if username not in existing_usernames
        ]
        if missing_users:
            demo_password = os.getenv("DEMO_USERS_PASSWORD", "")
            if len(demo_password) < 12:
                raise AuthConfigurationError(
                    "Set DEMO_USERS_PASSWORD to at least 12 characters to seed demo users."
                )

            for username, role in missing_users:
                password_hash = PasswordHasher().hash(demo_password)
                connection.execute(
                    """
                    INSERT INTO users (id, username, password_hash, role)
                    VALUES (?, ?, ?, ?)
                    """,
                    (f"demo-{username}", username, password_hash, role),
                )

        now = int(time.time())
        connection.execute("DELETE FROM oauth_states WHERE expires_at <= ?", (now,))
        connection.execute("DELETE FROM oauth_codes WHERE expires_at <= ?", (now,))


def _user_from_row(row: sqlite3.Row | None) -> User | None:
    if row is None:
        return None
    return User(
        id=row["id"],
        username=row["username"],
        password_hash=row["password_hash"],
        role=row["role"],
        google_email=row["google_email"],
    )


def get_user_by_username(username: str) -> User | None:
    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM users WHERE username = ?",
            (username.strip().casefold(),),
        ).fetchone()
    return _user_from_row(row)


def get_user_by_id(user_id: str) -> User | None:
    with _connection() as connection:
        row = connection.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return _user_from_row(row)


def get_user_by_google_email(email: str) -> User | None:
    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM users WHERE lower(google_email) = ?",
            (email.strip().casefold(),),
        ).fetchone()
    return _user_from_row(row)


def save_oauth_state(
    state_hash: str,
    verifier: str,
    nonce: str,
    expires_at: int,
) -> None:
    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO oauth_states (state_hash, code_verifier, nonce, expires_at)
            VALUES (?, ?, ?, ?)
            """,
            (state_hash, verifier, nonce, expires_at),
        )


def consume_oauth_state(state_hash: str, now: int) -> tuple[str, str] | None:
    with _connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            """
            SELECT code_verifier, nonce FROM oauth_states
            WHERE state_hash = ? AND expires_at > ?
            """,
            (state_hash, now),
        ).fetchone()
        connection.execute("DELETE FROM oauth_states WHERE state_hash = ?", (state_hash,))
    if row is None:
        return None
    return row["code_verifier"], row["nonce"]


def save_oauth_code(code_hash: str, user_id: str, expires_at: int) -> None:
    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO oauth_codes (code_hash, user_id, expires_at)
            VALUES (?, ?, ?)
            """,
            (code_hash, user_id, expires_at),
        )


def consume_oauth_code(code_hash: str, now: int) -> str | None:
    with _connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT user_id FROM oauth_codes WHERE code_hash = ? AND expires_at > ?",
            (code_hash, now),
        ).fetchone()
        connection.execute("DELETE FROM oauth_codes WHERE code_hash = ?", (code_hash,))
    return row["user_id"] if row is not None else None
