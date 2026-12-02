
import sqlite3
from pathlib import Path
from datetime import datetime

DB_PATH = Path("data/sentinel_history.db")
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def get_connection():
    return sqlite3.connect(DB_PATH)


def initialize_database():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS detection_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                prompt TEXT NOT NULL,
                decision TEXT NOT NULL,
                risk_score INTEGER,
                ml_prediction TEXT,
                ml_confidence REAL
            )
        """)


def save_detection(result):

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO detection_history (
                timestamp,
                prompt,
                decision,
                risk_score,
                ml_prediction,
                ml_confidence
            )
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            datetime.now().isoformat(timespec="seconds"),
            result["prompt"],
            result["decision"],
            result["risk_score"],
            result["ml_prediction"],
            result["ml_confidence"]
        ))


def get_history():

    with get_connection() as conn:

        return conn.execute("""
            SELECT
                id,
                timestamp,
                prompt,
                decision,
                risk_score,
                ml_prediction,
                ml_confidence
            FROM detection_history
            ORDER BY id DESC
        """).fetchall()


def clear_history():

    with get_connection() as conn:
        conn.execute("DELETE FROM detection_history")


# Initialize database automatically
initialize_database()
