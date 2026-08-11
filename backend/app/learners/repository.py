import json
import logging
import os
import sqlite3
from datetime import datetime
from app.models.attempt import ErrorType
from app.models.learner import LearnerState

logger = logging.getLogger(__name__)


class LearnerRepository:
    """SQLite-backed repository for persisting and searching topic-level LearnerState records."""

    def __init__(self, storage_path: str):
        self.storage_path = storage_path
        os.makedirs(self.storage_path, exist_ok=True)
        self.db_path = os.path.join(self.storage_path, "learners.db")
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        """Create sqlite learner_state table and index if not exists."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS learner_state (
                    user_id TEXT NOT NULL,
                    topic_key TEXT NOT NULL,
                    attempt_count INTEGER NOT NULL,
                    correct_count INTEGER NOT NULL,
                    accuracy REAL NOT NULL,
                    recent_accuracy REAL NOT NULL,
                    mastery_score REAL NOT NULL,
                    error_counts_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (user_id, topic_key)
                )
                """
            )
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_learner_user ON learner_state(user_id)")
            conn.commit()
        finally:
            conn.close()

    def save(self, state: LearnerState) -> None:
        """Save or update LearnerState contract in SQLite database."""
        error_counts_dict = {err.value: count for err, count in state.error_counts.items()}
        error_counts_json = json.dumps(error_counts_dict)

        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT OR REPLACE INTO learner_state (
                    user_id, topic_key, attempt_count, correct_count,
                    accuracy, recent_accuracy, mastery_score, error_counts_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    state.user_id,
                    state.topic_key,
                    state.attempt_count,
                    state.correct_count,
                    state.accuracy,
                    state.recent_accuracy,
                    state.mastery_score,
                    error_counts_json,
                    state.updated_at.isoformat(),
                ),
            )
            conn.commit()
            logger.info(f"Saved learner state for user '{state.user_id}', topic '{state.topic_key}'")
        finally:
            conn.close()

    def get(self, user_id: str, topic_key: str) -> LearnerState | None:
        """Retrieve LearnerState by user_id and topic_key."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM learner_state WHERE user_id = ? AND topic_key = ?",
                (user_id, topic_key),
            )
            row = cursor.fetchone()
        finally:
            conn.close()

        if not row:
            return None
        return self._row_to_learner_state(row)

    def get_by_user(self, user_id: str) -> list[LearnerState]:
        """Retrieve all LearnerState records for a given user_id."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM learner_state WHERE user_id = ? ORDER BY mastery_score ASC",
                (user_id,),
            )
            rows = cursor.fetchall()
        finally:
            conn.close()

        return [self._row_to_learner_state(row) for row in rows]

    def _row_to_learner_state(self, row: tuple) -> LearnerState:
        """Convert SQLite database row tuple to Pydantic LearnerState model."""
        (
            user_id,
            topic_key,
            attempt_count,
            correct_count,
            accuracy,
            recent_accuracy,
            mastery_score,
            error_counts_json,
            updated_at_str,
        ) = row

        raw_err_map = json.loads(error_counts_json)
        error_counts = {ErrorType(k): int(v) for k, v in raw_err_map.items()}
        updated_at_dt = datetime.fromisoformat(updated_at_str)

        return LearnerState(
            user_id=user_id,
            topic_key=topic_key,
            attempt_count=attempt_count,
            correct_count=correct_count,
            accuracy=accuracy,
            recent_accuracy=recent_accuracy,
            mastery_score=mastery_score,
            error_counts=error_counts,
            updated_at=updated_at_dt,
        )
