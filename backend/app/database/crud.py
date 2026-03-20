"""
CRUD operations cho database.
"""
from datetime import datetime
from app.database.db import get_db


def create_patient(patient_data: dict) -> int:
    """Tạo bản ghi bệnh nhân mới, trả về patient_id."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO patients 
            (full_name, date_of_birth, gender, citizen_id, phone, address,
             insurance_id, insurance_expiry, insurance_coverage,
             department, symptoms, queue_number, registration_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            patient_data.get("full_name"),
            patient_data.get("date_of_birth"),
            patient_data.get("gender"),
            patient_data.get("citizen_id"),
            patient_data.get("phone"),
            patient_data.get("address"),
            patient_data.get("insurance_id"),
            patient_data.get("insurance_expiry"),
            patient_data.get("insurance_coverage"),
            patient_data.get("department"),
            patient_data.get("symptoms"),
            patient_data.get("queue_number"),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ))
        conn.commit()
        return cursor.lastrowid


def get_patient(patient_id: int) -> dict | None:
    """Lấy thông tin bệnh nhân theo ID."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM patients WHERE id = ?", (patient_id,))
        row = cursor.fetchone()
        return dict(row) if row else None


def get_next_queue_number(department_code: str, date: str) -> int:
    """Lấy số thứ tự tiếp theo cho khoa trong ngày."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT COALESCE(MAX(sequence_number), 0) + 1
            FROM queue_numbers
            WHERE department_code = ? AND date = ?
        """, (department_code, date))
        return cursor.fetchone()[0]


def create_queue_number(department_code: str, date: str, 
                        sequence_number: int, patient_id: int) -> str:
    """Tạo số thứ tự mới, trả về mã số thứ tự đầy đủ."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO queue_numbers (department_code, date, sequence_number, patient_id)
            VALUES (?, ?, ?, ?)
        """, (department_code, date, sequence_number, patient_id))
        conn.commit()
    
    return f"{department_code}-{date.replace('-', '')}-{sequence_number:03d}"


def get_waiting_count(department_code: str, date: str) -> int:
    """Đếm số người đang chờ khám tại khoa trong ngày."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT COUNT(*) FROM queue_numbers
            WHERE department_code = ? AND date = ?
        """, (department_code, date))
        return cursor.fetchone()[0]
