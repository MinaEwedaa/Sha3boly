import hashlib
import sqlite3
from datetime import datetime, timezone
from typing import Optional, Tuple


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ScoreCache:
    """SQLite cache mapping paragraph SHA-256 hashes to local AI-detector scores."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS paragraph_scores (
                sha256 TEXT PRIMARY KEY,
                fakespot REAL NOT NULL,
                chatgpt REAL NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def get(self, text_hash: str) -> Optional[Tuple[float, float]]:
        cur = self._conn.execute(
            "SELECT fakespot, chatgpt FROM paragraph_scores WHERE sha256 = ?",
            (text_hash,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return float(row[0]), float(row[1])

    def set(self, text_hash: str, fakespot: float, chatgpt: float) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT INTO paragraph_scores (sha256, fakespot, chatgpt, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(sha256) DO UPDATE SET
                fakespot = excluded.fakespot,
                chatgpt = excluded.chatgpt,
                updated_at = excluded.updated_at
            """,
            (text_hash, float(fakespot), float(chatgpt), now),
        )
        self._conn.commit()

    def stats(self) -> dict:
        cur = self._conn.execute("SELECT COUNT(*) FROM paragraph_scores")
        count = cur.fetchone()[0]
        return {"entries": int(count), "db_path": self.db_path}

    def close(self) -> None:
        self._conn.close()
