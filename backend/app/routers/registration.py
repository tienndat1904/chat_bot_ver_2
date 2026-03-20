"""
Registration API Router - Endpoints đăng ký khám bệnh và xuất PDF.
"""
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from app.models.schemas import PatientInfo, RegistrationResult
from app.services.registration_service import register_patient, get_registration_info
from app.services.pdf_service import generate_registration_slip_pdf

router = APIRouter(prefix="/api/registration", tags=["Registration"])


@router.post("/", response_model=RegistrationResult)
async def create_registration(patient: PatientInfo):
    """
    Đăng ký khám bệnh trực tiếp (không qua chatbot).
    Nhận thông tin bệnh nhân → tạo patient + queue number → trả kết quả.
    """
    if not patient.full_name or not patient.symptoms or not patient.department:
        raise HTTPException(
            status_code=400,
            detail="Thiếu thông tin bắt buộc: full_name, symptoms, department."
        )

    result = register_patient(
        full_name=patient.full_name,
        date_of_birth=patient.date_of_birth,
        symptoms=patient.symptoms,
        department=patient.department,
        gender=patient.gender,
        citizen_id=patient.citizen_id,
        phone=patient.phone,
        address=patient.address,
        insurance_id=patient.insurance_id,
        insurance_expiry=patient.insurance_expiry,
        insurance_coverage=patient.insurance_coverage,
    )

    return RegistrationResult(
        patient_id=result["patient_id"],
        queue_number=result["queue_number"],
        department=result["department"],
        waiting_count=result["waiting_count"],
        registration_time=result["registration_time"],
        message=f"Đăng ký thành công! Số thứ tự: {result['queue_number']}. "
                f"Vui lòng đến {result['department']} và chờ gọi số.",
    )


@router.get("/{patient_id}")
async def get_registration(patient_id: int):
    """Xem thông tin đăng ký của bệnh nhân."""
    info = get_registration_info(patient_id)
    if not info:
        raise HTTPException(status_code=404, detail="Không tìm thấy bệnh nhân.")
    return info


@router.get("/{patient_id}/pdf")
async def download_registration_pdf(patient_id: int):
    """
    Tải phiếu đăng ký khám bệnh dạng PDF.
    """
    info = get_registration_info(patient_id)
    if not info:
        raise HTTPException(status_code=404, detail="Không tìm thấy bệnh nhân.")

    # Build registration_data cho PDF service
    registration_data = {
        "patient_id": info["id"],
        "full_name": info["full_name"],
        "date_of_birth": info.get("date_of_birth", ""),
        "symptoms": info.get("symptoms", ""),
        "department": info.get("department", ""),
        "queue_number": info.get("queue_number", "N/A"),
        "waiting_count": 0,
        "registration_time": info.get("created_at", ""),
    }

    try:
        pdf_path = generate_registration_slip_pdf(registration_data)
        return FileResponse(
            path=pdf_path,
            media_type="application/pdf",
            filename=f"phieu_kham_{patient_id}.pdf",
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Lỗi tạo PDF: {str(e)}"
        )


@router.get("/health")
async def health_check():
    """Kiểm tra module registration hoạt động."""
    return {"status": "ok", "module": "registration"}
