"""
TOPIC: Database (User Data & Preferences)
--------------------------------------------
Job: remember things between sessions - which documents were uploaded, how
the student did on past quizzes, and their preferences (e.g. difficulty).

We use SQLite because it's a single file on disk, built into Python, and
needs ZERO setup or signup - perfect for a free, local MVP. If you outgrow
this later, the same table structure maps directly onto Postgres/Supabase.
"""

import sqlite3
from contextlib import contextmanager

DB_PATH = "study_tutor.db"


@contextmanager
def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                title TEXT,
                source_type TEXT,      -- 'pdf' or 'text'
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS quiz_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT,
                question TEXT,
                chosen_option TEXT,
                correct_option TEXT,
                is_correct INTEGER,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (document_id) REFERENCES documents(id)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS preferences (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS vector_store (
                id TEXT PRIMARY KEY,
                document_id TEXT,
                chunk_text TEXT,
                embedding TEXT,
                FOREIGN KEY (document_id) REFERENCES documents(id)
            )
        """)


def save_document(document_id: str, title: str, source_type: str):
    with get_connection() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO documents (id, title, source_type) VALUES (?, ?, ?)",
            (document_id, title, source_type),
        )


def log_quiz_attempt(document_id: str, question: str, chosen: str, correct: str):
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO quiz_attempts
               (document_id, question, chosen_option, correct_option, is_correct)
               VALUES (?, ?, ?, ?, ?)""",
            (document_id, question, chosen, correct, int(chosen == correct)),
        )


def get_accuracy_for_document(document_id: str) -> float:
    with get_connection() as conn:
        row = conn.execute(
            """SELECT AVG(is_correct) as accuracy FROM quiz_attempts
               WHERE document_id = ?""",
            (document_id,),
        ).fetchone()
        return row["accuracy"] if row and row["accuracy"] is not None else 0.0


def get_all_documents() -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT d.id, d.title, d.source_type, d.created_at,
               AVG(qa.is_correct) as accuracy,
               COUNT(qa.id) as total_answers
               FROM documents d
               LEFT JOIN quiz_attempts qa ON d.id = qa.document_id
               GROUP BY d.id
               ORDER BY d.created_at DESC"""
        ).fetchall()
        return [dict(r) for r in rows]
