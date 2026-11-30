"""Store API transaction events in SQLite, with one connection per operation."""

from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

EVENT_TYPES = ("prediction", "training")


class EventLog:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS transactions (
                    id INTEGER PRIMARY KEY, logged_at TEXT NOT NULL, event TEXT NOT NULL,
                    status INTEGER NOT NULL, duration_ms REAL NOT NULL, details TEXT NOT NULL
                )
            """)

    def connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def append(self, event: str, status: int, duration_ms: float, details: dict) -> None:
        if event not in EVENT_TYPES:
            raise ValueError("Unknown event type")
        now = datetime.now(timezone.utc).isoformat()
        with closing(self.connect()) as db, db:
            db.execute("INSERT INTO transactions (logged_at, event, status, duration_ms, details) "
                       "VALUES (?, ?, ?, ?, ?)",
                       (now, event, status, duration_ms, json.dumps(details, allow_nan=False)))

    def read(self, event=None, limit=None):
        sql = "SELECT id, logged_at, event, status, duration_ms, details FROM transactions"
        arguments = []
        if event is not None:
            sql += " WHERE event = ?"
            arguments.append(event)
        sql += " ORDER BY id DESC"
        if limit is not None:
            sql += " LIMIT ?"
            arguments.append(limit)
        with closing(self.connect()) as db:
            db.row_factory = sqlite3.Row
            entries = [dict(row) for row in db.execute(sql, arguments)]
        for entry in entries:
            entry["details"] = json.loads(entry["details"])
        return entries
