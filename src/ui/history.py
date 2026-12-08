"""What the app remembers besides the messages: conversation names, answer ratings (thumbs up or
down) and how long each answer took.

Kept in the same SQLite file as the conversation memory (data/memory.sqlite), in tables of its
own, so deleting a conversation removes everything about it. The ratings are the user feedback
reported in the coursework report (`summary()`).
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

TABLES = """
CREATE TABLE IF NOT EXISTS conversation_titles (
    thread_id TEXT PRIMARY KEY,
    title TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS answer_ratings (
    thread_id TEXT NOT NULL,
    turn INTEGER NOT NULL,          -- 0 = the first question of the conversation
    score INTEGER NOT NULL,         -- 1 = thumbs up, 0 = thumbs down
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    rated_at TEXT NOT NULL,
    PRIMARY KEY (thread_id, turn)
);
CREATE TABLE IF NOT EXISTS answer_times (
    thread_id TEXT NOT NULL,
    turn INTEGER NOT NULL,
    seconds REAL NOT NULL,
    PRIMARY KEY (thread_id, turn)
);
"""


class History:
    def __init__(self, path: Path | str):
        # One connection for the app; Streamlit serves each browser tab from its own thread.
        self.conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self.conn.executescript(TABLES)

    # --- names -------------------------------------------------------------------------------

    def title(self, thread_id: str) -> str | None:
        row = self.conn.execute(
            "SELECT title FROM conversation_titles WHERE thread_id = ?", (thread_id,)
        ).fetchone()
        return row[0] if row else None

    def rename(self, thread_id: str, title: str) -> None:
        title = " ".join(title.split())
        if not title:
            self.conn.execute("DELETE FROM conversation_titles WHERE thread_id = ?", (thread_id,))
            return
        self.conn.execute(
            "INSERT INTO conversation_titles VALUES (?, ?) "
            "ON CONFLICT(thread_id) DO UPDATE SET title = excluded.title",
            (thread_id, title),
        )

    # --- ratings -----------------------------------------------------------------------------

    def rate(self, thread_id: str, turn: int, score: int | None, question="", answer="") -> None:
        """score 1 (thumbs up) or 0 (thumbs down); None takes the rating back."""
        if score is None:
            self.conn.execute(
                "DELETE FROM answer_ratings WHERE thread_id = ? AND turn = ?", (thread_id, turn)
            )
            return
        self.conn.execute(
            "INSERT INTO answer_ratings VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(thread_id, turn) DO UPDATE SET score = excluded.score, "
            "question = excluded.question, answer = excluded.answer, rated_at = excluded.rated_at",
            (
                thread_id,
                turn,
                int(score),
                question,
                answer,
                datetime.now().isoformat(timespec="seconds"),
            ),
        )

    def ratings(self, thread_id: str) -> dict[int, int]:
        rows = self.conn.execute(
            "SELECT turn, score FROM answer_ratings WHERE thread_id = ?", (thread_id,)
        )
        return dict(rows.fetchall())

    def summary(self) -> dict[str, int]:
        """Thumbs up and down over every conversation."""
        up, down = self.conn.execute(
            "SELECT COALESCE(SUM(score), 0), COALESCE(SUM(1 - score), 0) FROM answer_ratings"
        ).fetchone()
        return {"up": int(up), "down": int(down)}

    # --- answer times ------------------------------------------------------------------------

    def record_time(self, thread_id: str, turn: int, seconds: float) -> None:
        self.conn.execute(
            "INSERT INTO answer_times VALUES (?, ?, ?) "
            "ON CONFLICT(thread_id, turn) DO UPDATE SET seconds = excluded.seconds",
            (thread_id, turn, float(seconds)),
        )

    def times(self, thread_id: str) -> dict[int, float]:
        rows = self.conn.execute(
            "SELECT turn, seconds FROM answer_times WHERE thread_id = ?", (thread_id,)
        )
        return dict(rows.fetchall())

    # --- clean-up ----------------------------------------------------------------------------

    def forget_turn(self, thread_id: str, turn: int) -> None:
        """The answer is asked again (Retry, Edit): its old rating and time no longer apply."""
        for table in ("answer_ratings", "answer_times"):
            self.conn.execute(
                f"DELETE FROM {table} WHERE thread_id = ? AND turn >= ?",  # noqa: S608
                (thread_id, turn),
            )

    def delete(self, thread_id: str) -> None:
        for table in ("conversation_titles", "answer_ratings", "answer_times"):
            self.conn.execute(f"DELETE FROM {table} WHERE thread_id = ?", (thread_id,))  # noqa: S608
