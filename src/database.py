"""SQLite chat history database management module."""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional, Union
from config import Config


@dataclass
class HistoryChat:
    """Represents a single chat message record."""

    session_id: str
    chat_id: int
    role: str
    content: str
    time: str = field(
        default_factory=lambda: datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    )

    @property
    def chat(self) -> str:
        """Alias for content to maintain backwards compatibility."""
        return self.content


class HistoryChatDatabase:
    """Manages SQLite storage for conversation sessions and messages."""

    def __init__(self, database_path: Optional[Union[str, Path]] = None) -> None:
        """Initializes database connection and creates table if not existing.

        Args:
            database_path: Path to the SQLite database file. Defaults to Config.DATABASE_PATH.
        """
        self.db_path = Path(database_path) if database_path else Config.DATABASE_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.cursor = self.conn.cursor()
        self.create_table()

    @property
    def corsur(self) -> sqlite3.Cursor:
        """Backwards compatibility for legacy typo 'corsur'."""
        return self.cursor

    def create_table(self) -> None:
        """Creates the HistoryChat table if it does not already exist."""
        self.cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS HistoryChat (
                session_id TEXT NOT NULL,
                chat_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                chat TEXT NOT NULL,
                time TEXT NOT NULL
            );
            """
        )
        self.cursor.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_session_id ON HistoryChat (session_id);
            """
        )
        self.conn.commit()

    def insert_history(self, history: HistoryChat) -> None:
        """Inserts a new chat record into the database."""
        self.cursor.execute(
            """
            INSERT INTO HistoryChat (session_id, chat_id, role, chat, time)
            VALUES (?, ?, ?, ?, ?);
            """,
            (
                history.session_id,
                history.chat_id,
                history.role,
                history.content,
                history.time,
            ),
        )
        self.conn.commit()

    def get_history(self, session_id: str, limit: int = 50) -> List[tuple]:
        """Retrieves the most recent messages for a session in chronological order."""
        self.cursor.execute(
            """
            SELECT session_id, chat_id, role, chat, time
            FROM HistoryChat
            WHERE session_id = ?
            ORDER BY rowid DESC
            LIMIT ?;
            """,
            (session_id, limit),
        )
        records = self.cursor.fetchall()
        return records[::-1]

    def get_history_as_objects(
        self, session_id: str, limit: int = 50
    ) -> List[HistoryChat]:
        """Retrieves the most recent messages parsed as HistoryChat dataclass objects."""
        rows = self.get_history(session_id=session_id, limit=limit)
        return [
            HistoryChat(
                session_id=row[0],
                chat_id=row[1],
                role=row[2],
                content=row[3],
                time=row[4],
            )
            for row in rows
        ]

    def get_all_sessions(self) -> List[Dict[str, Any]]:
        """Returns a list of all distinct conversation sessions with metadata."""
        self.cursor.execute(
            """
            SELECT session_id, MIN(time) as started_at, MAX(time) as updated_at, COUNT(*) as count
            FROM HistoryChat
            GROUP BY session_id
            ORDER BY MAX(rowid) DESC;
            """
        )
        rows = self.cursor.fetchall()
        sessions = []
        for r in rows:
            # Get first user query as title preview
            self.cursor.execute(
                """
                SELECT chat FROM HistoryChat
                WHERE session_id = ? AND role = 'user'
                ORDER BY rowid ASC LIMIT 1;
                """,
                (r[0],),
            )
            first_msg = self.cursor.fetchone()
            title = (
                (first_msg[0][:32] + "...")
                if first_msg and len(first_msg[0]) > 32
                else (first_msg[0] if first_msg else f"Phiên {r[0][:8]}")
            )
            sessions.append({
                "session_id": r[0],
                "title": title,
                "started_at": r[1],
                "updated_at": r[2],
                "msg_count": r[3],
            })
        return sessions

    def clear_session(self, session_id: str) -> None:
        """Deletes all messages associated with a session ID."""
        self.cursor.execute(
            "DELETE FROM HistoryChat WHERE session_id = ?;", (session_id,)
        )
        self.conn.commit()

    def clear_all(self) -> None:
        """Clears all records in the database."""
        self.cursor.execute("DELETE FROM HistoryChat;")
        self.conn.commit()

    def close(self) -> None:
        """Closes the database cursor and connection."""
        try:
            self.cursor.close()
            self.conn.close()
        except sqlite3.Error:
            pass

    def __enter__(self) -> "HistoryChatDatabase":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
