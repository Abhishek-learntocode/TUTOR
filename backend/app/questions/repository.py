import json
import logging
import os
import re
import sqlite3
from app.models.question import Difficulty, Question, QuestionType

logger = logging.getLogger(__name__)


def normalize_text(text: str) -> str:
    """Normalize text for duplicate checking (lower case, alphanumeric & whitespace only)."""
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


class QuestionRepository:
    """SQLite-backed repository for persisting and searching generated exam questions."""

    def __init__(self, storage_path: str):
        self.storage_path = storage_path
        os.makedirs(self.storage_path, exist_ok=True)
        self.db_path = os.path.join(self.storage_path, "questions.db")
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        """Create sqlite questions table if it does not exist."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS questions (
                    id TEXT PRIMARY KEY,
                    question_text TEXT NOT NULL,
                    normalized_text TEXT NOT NULL,
                    question_type TEXT NOT NULL,
                    options_json TEXT NOT NULL,
                    correct_answer TEXT NOT NULL,
                    explanation TEXT NOT NULL,
                    difficulty TEXT NOT NULL,
                    subject TEXT,
                    topic TEXT,
                    source_chunks_json TEXT NOT NULL
                )
                """
            )
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_norm_text ON questions(normalized_text)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_topic_type ON questions(topic, question_type, difficulty)")
            conn.commit()
        finally:
            conn.close()

    def save(self, question: Question) -> None:
        """Save question contract to SQLite database."""
        norm_text = normalize_text(question.question_text)
        options_json = json.dumps(question.options)
        source_chunks_json = json.dumps(question.source_chunks)

        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT OR REPLACE INTO questions (
                    id, question_text, normalized_text, question_type,
                    options_json, correct_answer, explanation, difficulty,
                    subject, topic, source_chunks_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    question.id,
                    question.question_text,
                    norm_text,
                    question.question_type.value,
                    options_json,
                    question.correct_answer,
                    question.explanation,
                    question.difficulty.value,
                    question.subject,
                    question.topic,
                    source_chunks_json,
                ),
            )
            conn.commit()
            logger.info(f"Saved question ID '{question.id}' to repository database.")
        finally:
            conn.close()

    def get(self, question_id: str) -> Question | None:
        """Retrieve question by ID."""
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM questions WHERE id = ?", (question_id,))
            row = cursor.fetchone()
        finally:
            conn.close()

        if not row:
            return None
        return self._row_to_question(row)

    def search(
        self,
        topic: str | None = None,
        question_type: QuestionType | None = None,
        difficulty: Difficulty | None = None,
        limit: int = 10,
    ) -> list[Question]:
        """Search existing questions by topic, question_type, and difficulty filters."""
        query = "SELECT * FROM questions WHERE 1=1"
        params: list[str | int] = []

        if topic and topic.strip():
            query += " AND (topic LIKE ? OR question_text LIKE ?)"
            params.extend([f"%{topic.strip()}%", f"%{topic.strip()}%"])

        if question_type:
            query += " AND question_type = ?"
            params.append(question_type.value)

        if difficulty:
            query += " AND difficulty = ?"
            params.append(difficulty.value)

        query += " LIMIT ?"
        params.append(limit)

        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
        finally:
            conn.close()

        return [self._row_to_question(row) for row in rows]

    def exists_similar(self, question_text: str) -> bool:
        """Check if a question with matching normalized text already exists."""
        norm_text = normalize_text(question_text)
        if not norm_text:
            return False

        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT 1 FROM questions WHERE normalized_text = ? LIMIT 1", (norm_text,))
            return cursor.fetchone() is not None
        finally:
            conn.close()

    def _row_to_question(self, row: tuple) -> Question:
        """Convert SQLite database row tuple to Pydantic Question model."""
        (
            q_id,
            q_text,
            _,
            q_type,
            opts_json,
            c_answer,
            explanation,
            diff,
            subject,
            topic,
            src_chunks_json,
        ) = row

        return Question(
            id=q_id,
            question_text=q_text,
            question_type=QuestionType(q_type),
            options=json.loads(opts_json),
            correct_answer=c_answer,
            explanation=explanation,
            difficulty=Difficulty(diff),
            subject=subject,
            topic=topic,
            source_chunks=json.loads(src_chunks_json),
        )
