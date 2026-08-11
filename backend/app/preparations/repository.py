import logging
import os
import sqlite3
from datetime import datetime, timezone
from app.models.preparation import Preparation

logger = logging.getLogger(__name__)


class PreparationRepository:
    """SQLite-backed repository for persisting student preparation context profiles."""

    def __init__(self, storage_path: str):
        self.storage_path = storage_path
        os.makedirs(self.storage_path, exist_ok=True)
        self.db_path = os.path.join(self.storage_path, "preparations.db")
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        """Create sqlite preparations table if not exists."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS preparations (
                    preparation_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    type TEXT NOT NULL,
                    exam_key TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_prep_user ON preparations(user_id)")
            conn.commit()
        finally:
            conn.close()

    def save(self, prep: Preparation) -> None:
        """Save or update Preparation object in SQLite database."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT OR REPLACE INTO preparations (
                    preparation_id, user_id, name, type, exam_key, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    prep.preparation_id,
                    prep.user_id,
                    prep.name,
                    prep.type,
                    prep.exam_key,
                    prep.created_at.isoformat(),
                ),
            )
            conn.commit()
            logger.info(f"Saved Preparation '{prep.preparation_id}' ({prep.name}) for user '{prep.user_id}'")
        finally:
            conn.close()

    def get(self, preparation_id: str) -> Preparation | None:
        """Retrieve single Preparation by preparation_id."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM preparations WHERE preparation_id = ?", (preparation_id,))
            row = cursor.fetchone()
        finally:
            conn.close()

        if not row:
            return None
        return self._row_to_preparation(row)

    def list_for_user(self, user_id: str) -> list[Preparation]:
        """Retrieve all Preparation records for a given user_id."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM preparations WHERE user_id = ? ORDER BY created_at DESC", (user_id,)
            )
            rows = cursor.fetchall()
        finally:
            conn.close()

        return [self._row_to_preparation(row) for row in rows]

    def delete(self, preparation_id: str) -> None:
        """Delete Preparation record by preparation_id."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM preparations WHERE preparation_id = ?", (preparation_id,))
            conn.commit()
            logger.info(f"Deleted Preparation '{preparation_id}'")
        finally:
            conn.close()

    def _row_to_preparation(self, row: tuple) -> Preparation:
        """Convert SQLite database row tuple to Pydantic Preparation model."""
        prep_id, user_id, name, p_type, exam_key, created_at_str = row
        created_at_dt = datetime.fromisoformat(created_at_str)
        return Preparation(
            preparation_id=prep_id,
            user_id=user_id,
            name=name,
            type=p_type,
            exam_key=exam_key,
            created_at=created_at_dt,
        )
