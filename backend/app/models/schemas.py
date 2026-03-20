"""
Pydantic models (schemas) cho request/response.
"""
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


# ===================== CHAT =====================
class ChatMessage(BaseModel):
    """Một tin nhắn trong cuộc hội thoại."""
    role: str = Field(..., description="'user' hoặc 'assistant'")
    content: str


class ChatRequest(BaseModel):
    """Request gửi tin nhắn chat."""
    message: str = Field(..., description="Nội dung tin nhắn của bệnh nhân")
    session_id: str = Field(..., description="ID phiên hội thoại")


class ChatResponse(BaseModel):
    """Response trả về từ chatbot."""
    reply: str
    session_id: str
    state: Optional[str] = None
    is_complete: bool = False
    registration_slip: Optional[dict] = None


# ===================== PATIENT =====================
class PatientInfo(BaseModel):
    """Thông tin đăng ký khám bệnh."""
    full_name: Optional[str] = None
    date_of_birth: Optional[str] = None
    gender: Optional[str] = None
    citizen_id: Optional[str] = None
    phone: Optional[str] = None
    address: Optional[str] = None
    insurance_id: Optional[str] = None
    insurance_expiry: Optional[str] = None
    insurance_coverage: Optional[str] = None
    department: Optional[str] = None
    symptoms: Optional[str] = None


class RegistrationResult(BaseModel):
    """Kết quả đăng ký khám bệnh."""
    patient_id: int
    queue_number: str
    department: str
    waiting_count: int
    registration_time: str
    message: str
