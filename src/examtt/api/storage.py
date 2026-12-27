"""Lưu trữ kỳ thi bằng SQLite. Tệp gốc được giữ nguyên để mọi kết quả đều truy lại được."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS session (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    summary TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS source_file (
    session_id INTEGER NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    table_name TEXT NOT NULL,
    content BLOB NOT NULL,
    PRIMARY KEY (session_id, table_name)
);
CREATE TABLE IF NOT EXISTS fixed_slot (
    session_id INTEGER NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    exam TEXT NOT NULL,
    slot TEXT,
    PRIMARY KEY (session_id, exam)
);
CREATE TABLE IF NOT EXISTS plan (
    session_id INTEGER PRIMARY KEY REFERENCES session(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    options TEXT NOT NULL,
    document TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Storage:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def create(self, name: str, files: Mapping[str, bytes], summary: dict[str, Any]) -> int:
        with self._connect() as db:
            cursor = db.execute(
                "INSERT INTO session (name, created_at, summary) VALUES (?, ?, ?)",
                (name, _now(), json.dumps(summary, ensure_ascii=False)),
            )
            identifier = int(cursor.lastrowid or 0)
            db.executemany(
                "INSERT INTO source_file VALUES (?, ?, ?)",
                [(identifier, table, content) for table, content in files.items()],
            )
        return identifier

    def list(self) -> list[dict[str, Any]]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT s.id, s.name, s.created_at, s.summary, p.created_at AS planned_at "
                "FROM session s LEFT JOIN plan p ON p.session_id = s.id ORDER BY s.id DESC"
            ).fetchall()
        return [{**dict(row), "summary": json.loads(row["summary"])} for row in rows]

    def get(self, identifier: int) -> dict[str, Any] | None:
        return next((row for row in self.list() if row["id"] == identifier), None)

    def delete(self, identifier: int) -> bool:
        with self._connect() as db:
            return db.execute("DELETE FROM session WHERE id = ?", (identifier,)).rowcount > 0

    def files(self, identifier: int) -> dict[str, bytes]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT table_name, content FROM source_file WHERE session_id = ?", (identifier,)
            ).fetchall()
        return {row["table_name"]: bytes(row["content"]) for row in rows}

    def fixed_slots(self, identifier: int) -> dict[str, str | None]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT exam, slot FROM fixed_slot WHERE session_id = ?", (identifier,)
            ).fetchall()
        return {row["exam"]: row["slot"] for row in rows}

    def fix_slot(self, identifier: int, exam: str, slot: str | None) -> None:
        """Ghi đè ca cố định của một môn; lịch cũ bị xóa vì không còn khớp dữ liệu."""
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO fixed_slot VALUES (?, ?, ?)", (identifier, exam, slot)
            )
            db.execute("DELETE FROM plan WHERE session_id = ?", (identifier,))

    def save_plan(self, identifier: int, options: dict[str, Any], document: dict[str, Any]) -> None:
        with self._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO plan VALUES (?, ?, ?, ?)",
                (identifier, _now(), json.dumps(options), json.dumps(document, ensure_ascii=False)),
            )

    def plan(self, identifier: int) -> dict[str, Any] | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT document FROM plan WHERE session_id = ?", (identifier,)
            ).fetchone()
        return None if row is None else json.loads(row["document"])
