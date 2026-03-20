"""
Registration Service - Xử lý logic đăng ký khám bệnh.
Kết hợp CRUD database + Queue number generation.
"""
from datetime import datetime
from app.config import DEPARTMENT_CODES
from app.database.crud import (
    create_patient, get_next_queue_number, create_queue_number,
    get_waiting_count, get_patient
)


def register_patient(
    full_name: str,
    date_of_birth: str,
    symptoms: str,
    department: str,
    gender: str = None,
    citizen_id: str = None,
    phone: str = None,
    address: str = None,
    insurance_id: str = None,
    insurance_expiry: str = None,
    insurance_coverage: str = None,
) -> dict:
    """
    Đăng ký khám bệnh hoàn chỉnh: tạo patient → sinh queue number.

    Returns:
        Dict chứa toàn bộ thông tin đăng ký bao gồm:
        patient_id, queue_number, department, waiting_count, registration_time
    """
    today = datetime.now().strftime("%Y-%m-%d")
    dept_code = DEPARTMENT_CODES.get(department, "NOI")

    # 1. Lấy số thứ tự tiếp theo cho khoa trong ngày
    seq = get_next_queue_number(dept_code, today)

    # 2. Tạo patient record
    patient_data = {
        "full_name": full_name,
        "date_of_birth": date_of_birth,
        "gender": gender,
        "citizen_id": citizen_id,
        "phone": phone,
        "address": address,
        "insurance_id": insurance_id,
        "insurance_expiry": insurance_expiry,
        "insurance_coverage": insurance_coverage,
        "department": department,
        "symptoms": symptoms,
        "queue_number": None,  # Sẽ update sau
    }
    patient_id = create_patient(patient_data)

    # 3. Tạo queue number
    queue_str = create_queue_number(dept_code, today, seq, patient_id)

    # 4. Đếm số người đang chờ
    waiting = get_waiting_count(dept_code, today)

    registration_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    return {
        "patient_id": patient_id,
        "full_name": full_name,
        "date_of_birth": date_of_birth,
        "gender": gender,
        "symptoms": symptoms,
        "department": department,
        "department_code": dept_code,
        "queue_number": queue_str,
        "sequence_number": seq,
        "waiting_count": waiting,
        "registration_time": registration_time,
        "registration_date": today,
    }


def get_registration_info(patient_id: int) -> dict | None:
    """Lấy thông tin đăng ký của bệnh nhân theo ID."""
    return get_patient(patient_id)
