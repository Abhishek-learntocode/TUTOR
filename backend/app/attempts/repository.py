import logging
import os
import sqlite3
from datetime import datetime, timezone
from app.models.attempt import Attempt, ErrorType, EvaluationResult

logger = logging.getLogger(__name__)


class AttemptRepository:
    """SQLite-backed repository for storing and retrieving student question attempt history."""

    def __init__(self, storage_path: str):
        self.storage_path = storage_path
        os.makedirs(self.storage_path, exist_ok=True)
        self.db_path = os.path.join(self.storage_path, "attempts.db")
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        """Create sqlite attempts table and indexes if not exists."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS attempts (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    question_id TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    submitted_at TEXT NOT NULL,
                    is_correct INTEGER NOT NULL,
                    score REAL NOT NULL,
                    feedback TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    error_type TEXT NOT NULL
                )
                """
            )
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_attempts_user ON attempts(user_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_attempts_question ON attempts(question_id)")
            conn.commit()
        finally:
            conn.close()

    def save(self, attempt: Attempt) -> None:
        """Save attempt object into SQLite database."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT OR REPLACE INTO attempts (
                    id, user_id, question_id, answer, submitted_at,
                    is_correct, score, feedback, explanation, error_type
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    attempt.id,
                    attempt.user_id,
                    attempt.question_id,
                    attempt.answer,
                    attempt.submitted_at.isoformat(),
                    1 if attempt.evaluation.is_correct else 0,
                    attempt.evaluation.score,
                    attempt.evaluation.feedback,
                    attempt.evaluation.explanation,
                    attempt.evaluation.error_type.value,
                ),
            )
            conn.commit()
            logger.info(f"Saved attempt ID '{attempt.id}' for user '{attempt.user_id}'")
        finally:
            conn.close()

    def get(self, attempt_id: str) -> Attempt | None:
        """Retrieve single attempt by attempt_id."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM attempts WHERE id = ?", (attempt_id,))
            row = cursor.fetchone()
        finally:
            conn.close()

        if not row:
            return None
        return self._row_to_attempt(row)

    def get_by_user(self, user_id: str) -> list[Attempt]:
        """Retrieve all attempts submitted by a specific user_id."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM attempts WHERE user_id = ? ORDER BY submitted_at DESC", (user_id,)
            )
            rows = cursor.fetchall()
        finally:
            conn.close()

        return [self._row_to_attempt(row) for row in rows]

    def get_by_question(self, question_id: str) -> list[Attempt]:
        """Retrieve all attempts for a specific question_id."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT * FROM attempts WHERE question_id = ? ORDER BY submitted_at DESC", (question_id,)
            )
            rows = cursor.fetchall()
        finally:
            conn.close()

        return [self._row_to_attempt(row) for row in rows]

    def _row_to_attempt(self, row: tuple) -> Attempt:
        """Convert SQLite database row tuple to Pydantic Attempt model."""
        (
            att_id,
            user_id,
            question_id,
            answer,
            submitted_at_str,
            is_correct,
            score,
            feedback,
            explanation,
            error_type,
        ) = row

        submitted_dt = datetime.fromisoformat(submitted_at_str)

        evaluation = EvaluationResult(
            is_correct=bool(is_correct),
            score=float(score),
            feedback=feedback,
            explanation=explanation,
            error_type=ErrorType(error_type),
        )

        return Attempt(
            id=att_id,
            user_id=user_id,
            question_id=question_id,
            answer=answer,
            submitted_at=submitted_dt,
            evaluation=evaluation,
        )
