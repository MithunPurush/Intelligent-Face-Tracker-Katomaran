import sqlite3
import os
from datetime import datetime


class FaceDatabase:
    """Handles all database operations for faces and visit logs."""

    def __init__(self, db_path="visitors.db"):
        self.db_path = db_path
        self._ensure_database()

    def _connect(self):
        """Create a database connection."""
        return sqlite3.connect(self.db_path)

    def _ensure_database(self):
        """Ensure database tables exist."""
        conn = self._connect()
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                embedding BLOB NOT NULL,
                registered_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS visits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                face_id INTEGER,
                entry_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(face_id) REFERENCES faces(id)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS exits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                face_id INTEGER,
                exit_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(face_id) REFERENCES faces(id)
            )
        """)

        conn.commit()
        conn.close()

    def add_face(self, embedding_bytes):
        """Add a new unique face embedding and return its ID."""
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute("INSERT INTO faces (embedding) VALUES (?)", (embedding_bytes,))
        conn.commit()
        face_id = cursor.lastrowid
        conn.close()
        return face_id

    def add_visit(self, face_id):
        """Log a face entry event."""
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute("INSERT INTO visits (face_id) VALUES (?)", (face_id,))
        conn.commit()
        conn.close()

    def add_exit(self, face_id):
        """Log a face exit event."""
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute("INSERT INTO exits (face_id) VALUES (?)", (face_id,))
        conn.commit()
        conn.close()

    def get_all_faces(self):
        """Retrieve all faces and embeddings from database."""
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute("SELECT id, embedding, registered_at FROM faces")
        rows = cursor.fetchall()
        conn.close()
        return rows

    def get_face_count(self):
        """Return the number of unique registered faces."""
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM faces")
        count = cursor.fetchone()[0]
        conn.close()
        return count

    def get_today_stats(self):
        """Return today's visitor statistics."""
        conn = self._connect()
        cursor = conn.cursor()

        cursor.execute("SELECT COUNT(DISTINCT face_id) FROM visits;")
        total_visitors = cursor.fetchone()[0] or 0

        cursor.execute("""
            SELECT COUNT(*) FROM visits
            WHERE DATE(entry_time) = DATE('now', 'localtime');
        """)
        entries_today = cursor.fetchone()[0] or 0

        cursor.execute("""
            SELECT COUNT(*) FROM exits
            WHERE DATE(exit_time) = DATE('now', 'localtime');
        """)
        exits_today = cursor.fetchone()[0] or 0

        conn.close()

        return {
            "unique_visitors": total_visitors,
            "entries_today": entries_today,
            "exits_today": exits_today
        }

    def get_next_face_id(self):
        """Get the next available face ID for consistent numbering."""
        conn = self._connect()
        cursor = conn.cursor()
        cursor.execute("SELECT MAX(id) FROM faces")
        result = cursor.fetchone()
        conn.close()
        return (result[0] or 0) + 1
