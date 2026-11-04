"""Unit tests for SQLite database module."""

import tempfile
from pathlib import Path
import unittest
from src.database import HistoryChat, HistoryChatDatabase


class TestHistoryChatDatabase(unittest.TestCase):
    """Test HistoryChat database operations."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_history.db"
        self.db = HistoryChatDatabase(database_path=self.db_path)

    def tearDown(self):
        self.db.close()
        self.temp_dir.cleanup()

    def test_insert_and_get_history(self):
        msg1 = HistoryChat(session_id="s1", chat_id=1, role="user", content="Hello")
        msg2 = HistoryChat(session_id="s1", chat_id=2, role="assistant", content="Hi there!")
        self.db.insert_history(msg1)
        self.db.insert_history(msg2)

        history = self.db.get_history(session_id="s1", limit=5)
        self.assertEqual(len(history), 2)
        # Verify chronological order
        self.assertEqual(history[0][3], "Hello")
        self.assertEqual(history[1][3], "Hi there!")

    def test_get_history_limit(self):
        for i in range(10):
            msg = HistoryChat(
                session_id="s2", chat_id=i, role="user", content=f"Message {i}"
            )
            self.db.insert_history(msg)

        history = self.db.get_history(session_id="s2", limit=3)
        self.assertEqual(len(history), 3)
        # Should be the 3 most recent, in chronological order: Message 7, 8, 9
        self.assertEqual(history[0][3], "Message 7")
        self.assertEqual(history[1][3], "Message 8")
        self.assertEqual(history[2][3], "Message 9")

    def test_get_history_as_objects(self):
        msg = HistoryChat(
            session_id="s3", chat_id=1, role="user", content="Object test"
        )
        self.db.insert_history(msg)

        objects = self.db.get_history_as_objects(session_id="s3", limit=1)
        self.assertEqual(len(objects), 1)
        self.assertIsInstance(objects[0], HistoryChat)
        self.assertEqual(objects[0].content, "Object test")
        self.assertEqual(objects[0].chat, "Object test")

    def test_clear_session(self):
        msg = HistoryChat(
            session_id="s4", chat_id=1, role="user", content="To delete"
        )
        self.db.insert_history(msg)
        self.db.clear_session("s4")

        history = self.db.get_history(session_id="s4")
        self.assertEqual(len(history), 0)

    def test_context_manager(self):
        ctx_db_path = Path(self.temp_dir.name) / "ctx_test.db"
        with HistoryChatDatabase(database_path=ctx_db_path) as ctx_db:
            msg = HistoryChat(
                session_id="ctx", chat_id=1, role="user", content="Context Test"
            )
            ctx_db.insert_history(msg)
            records = ctx_db.get_history(session_id="ctx")
            self.assertEqual(len(records), 1)


if __name__ == "__main__":
    unittest.main()

