"""Сховище SQLite: стан діалогу, новини, записи на консультації, журнал запитів."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS user_state (
    user_key TEXT PRIMARY KEY, state TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS news (
    link TEXT PRIMARY KEY, title TEXT NOT NULL, published TEXT NOT NULL, summary TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS bookings (
    id INTEGER PRIMARY KEY AUTOINCREMENT, user_key TEXT NOT NULL, display_name TEXT NOT NULL,
    teacher_id TEXT NOT NULL, slot_date TEXT NOT NULL, slot_time TEXT NOT NULL, topic TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active', created_at TEXT NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS one_active_booking_per_slot
    ON bookings (user_key, teacher_id, slot_date, slot_time) WHERE status = 'active';
CREATE TABLE IF NOT EXISTS request_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, user_hash TEXT NOT NULL,
    text TEXT NOT NULL, intent TEXT NOT NULL, confidence REAL NOT NULL, status TEXT NOT NULL,
    sources TEXT NOT NULL, latency_ms REAL NOT NULL);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Storage:
    def __init__(self, path: Path | str) -> None:
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    # --- стан діалогу ---
    def load_state(self, user_key: str) -> dict:
        row = self.db.execute("SELECT state FROM user_state WHERE user_key = ?", (user_key,)).fetchone()
        return json.loads(row["state"]) if row else {}

    def save_state(self, user_key: str, state: dict) -> None:
        with self.db:
            self.db.execute(
                "INSERT INTO user_state VALUES (?, ?, ?) ON CONFLICT (user_key) "
                "DO UPDATE SET state = excluded.state, updated_at = excluded.updated_at",
                (user_key, json.dumps(state, ensure_ascii=False), _now()),
            )

    # --- новини ---
    def upsert_news(self, items: list[dict]) -> int:
        with self.db:
            self.db.executemany(
                "INSERT INTO news VALUES (:link, :title, :published, :summary) ON CONFLICT (link) "
                "DO UPDATE SET title = excluded.title, summary = excluded.summary",
                items,
            )
        return len(items)

    def news(self, limit: int = 50) -> list[dict]:
        rows = self.db.execute("SELECT * FROM news ORDER BY published DESC, link LIMIT ?", (limit,))
        return [dict(r) for r in rows]

    # --- консультації ---
    def add_booking(self, user_key: str, name: str, teacher_id: str, day: str, time: str, topic: str) -> int | None:
        """Повертає номер запису або None, якщо такий активний запис уже є."""
        try:
            with self.db:
                cursor = self.db.execute(
                    "INSERT INTO bookings (user_key, display_name, teacher_id, slot_date, slot_time, topic, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (user_key, name, teacher_id, day, time, topic, _now()),
                )
            return cursor.lastrowid
        except sqlite3.IntegrityError:
            return None

    def bookings(self, user_key: str) -> list[dict]:
        rows = self.db.execute(
            "SELECT * FROM bookings WHERE user_key = ? AND status = 'active' ORDER BY slot_date, slot_time", (user_key,)
        )
        return [dict(r) for r in rows]

    def cancel_booking(self, user_key: str, booking_id: int) -> bool:
        with self.db:
            cursor = self.db.execute(
                "UPDATE bookings SET status = 'cancelled' WHERE id = ? AND user_key = ? AND status = 'active'",
                (booking_id, user_key),
            )
        return cursor.rowcount == 1

    # --- журнал ---
    def log(self, user_key: str, text: str, intent: str, confidence: float, status: str, sources: list[str],
            latency_ms: float) -> None:
        user_hash = hashlib.sha256(user_key.encode()).hexdigest()[:16]
        with self.db:
            self.db.execute(
                "INSERT INTO request_log (created_at, user_hash, text, intent, confidence, status, sources, latency_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (_now(), user_hash, text[:500], intent, confidence, status, json.dumps(sources), latency_ms),
            )

    def stats(self) -> dict:
        total, unknown, latency = self.db.execute(
            "SELECT COUNT(*), COALESCE(SUM(intent = 'unknown'), 0), COALESCE(AVG(latency_ms), 0) FROM request_log"
        ).fetchone()
        top = self.db.execute(
            "SELECT intent, COUNT(*) AS n FROM request_log GROUP BY intent ORDER BY n DESC, intent LIMIT 5"
        ).fetchall()
        return {"total": total, "unknown": unknown, "latency_ms": latency, "top": [(r["intent"], r["n"]) for r in top]}
