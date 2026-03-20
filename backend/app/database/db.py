"""
SQLite database setup và quản lý kết nối.
"""
import sqlite3
from contextlib import contextmanager
from app.config import DATABASE_PATH


def init_db():
    """Khởi tạo database và tạo các bảng cần thiết."""
    conn = sqlite3.connect(str(DATABASE_PATH))
    cursor = conn.cursor()

    # Bảng bệnh nhân
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            date_of_birth TEXT,
            gender TEXT,
            citizen_id TEXT,
            phone TEXT,
            address TEXT,
            insurance_id TEXT,
            insurance_expiry TEXT,
            insurance_coverage TEXT,
            department TEXT,
            symptoms TEXT,
            queue_number TEXT,
            registration_date TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Bảng số thứ tự
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS queue_numbers (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            department_code TEXT NOT NULL,
            date TEXT NOT NULL,
            sequence_number INTEGER NOT NULL,
            patient_id INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (patient_id) REFERENCES patients(id),
            UNIQUE(department_code, date, sequence_number)
        )
    """)

    conn.commit()
    conn.close()


@contextmanager
def get_db():
    """Context manager để lấy kết nối SQLite."""
    conn = sqlite3.connect(str(DATABASE_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()
