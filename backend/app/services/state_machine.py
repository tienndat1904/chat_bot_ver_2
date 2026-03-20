"""
State Machine - Quản lý trạng thái hội thoại đăng ký khám bệnh.
Workflow 5 bước:
1. GREETING     → Chào hỏi, hỏi lý do khám
2. ASK_SYMPTOMS → Thu thập triệu chứng
3. ROUTE_DEPT   → Gợi ý khoa khám phù hợp, xác nhận với bệnh nhân
4. COLLECT_INFO → Thu thập họ tên, năm sinh
5. CONFIRM_SLIP → Xác nhận và xuất phiếu đăng ký
"""
from enum import Enum
from typing import Optional
from dataclasses import dataclass, field


class ConversationState(str, Enum):
    GREETING = "GREETING"
    ASK_SYMPTOMS = "ASK_SYMPTOMS"
    ROUTE_DEPT = "ROUTE_DEPT"
    COLLECT_INFO = "COLLECT_INFO"
    CONFIRM_SLIP = "CONFIRM_SLIP"
    COMPLETED = "COMPLETED"


@dataclass
class PatientData:
    """Dữ liệu bệnh nhân thu thập trong quá trình hội thoại."""
    full_name: Optional[str] = None
    date_of_birth: Optional[str] = None
    symptoms: Optional[str] = None
    department: Optional[str] = None
    queue_number: Optional[str] = None


@dataclass
class Session:
    """Một phiên hội thoại với trạng thái và dữ liệu bệnh nhân."""
    session_id: str
    state: ConversationState = ConversationState.GREETING
    patient: PatientData = field(default_factory=PatientData)
    messages: list = field(default_factory=list)
    department_suggested: bool = False  # Đã gợi ý khoa chưa
    info_attempts: int = 0  # Số lần hỏi thông tin


# ===================== SESSION STORE =====================
_sessions: dict[str, Session] = {}


def get_session(session_id: str) -> Session:
    """Lấy hoặc tạo session mới."""
    if session_id not in _sessions:
        _sessions[session_id] = Session(session_id=session_id)
    return _sessions[session_id]


def clear_session(session_id: str):
    """Xóa session."""
    _sessions.pop(session_id, None)


def advance_state(session: Session, extracted: dict) -> str:
    """
    Xử lý state transition dựa trên entities đã extract được.
    
    Args:
        session: Session hiện tại
        extracted: Dict chứa entities trích xuất từ tin nhắn
                   {"symptoms", "department_confirm", "full_name", "date_of_birth", "confirm_slip"}
    
    Returns:
        Instruction cho LLM biết cần trả lời gì ở bước tiếp theo.
    """
    state = session.state

    # ── GREETING → ASK_SYMPTOMS ──
    if state == ConversationState.GREETING:
        # Nếu user đã nói triệu chứng ngay từ đầu
        if extracted.get("symptoms"):
            session.patient.symptoms = extracted["symptoms"]
            session.state = ConversationState.ROUTE_DEPT
            return _instruction_route_dept(session)
        else:
            session.state = ConversationState.ASK_SYMPTOMS
            return _instruction_ask_symptoms()

    # ── ASK_SYMPTOMS → ROUTE_DEPT ──
    elif state == ConversationState.ASK_SYMPTOMS:
        if extracted.get("symptoms"):
            session.patient.symptoms = extracted["symptoms"]
            session.state = ConversationState.ROUTE_DEPT
            return _instruction_route_dept(session)
        else:
            return _instruction_ask_symptoms()

    # ── ROUTE_DEPT → COLLECT_INFO ──
    elif state == ConversationState.ROUTE_DEPT:
        if extracted.get("department"):
            session.patient.department = extracted["department"]
        
        if extracted.get("department_confirm") in ("yes", "đồng ý", True):
            session.state = ConversationState.COLLECT_INFO
            return _instruction_collect_info(session)
        elif extracted.get("department_confirm") in ("no", "không", False):
            # Bệnh nhân không đồng ý khoa gợi ý → hỏi lại triệu chứng
            session.patient.symptoms = None
            session.patient.department = None
            session.state = ConversationState.ASK_SYMPTOMS
            return _instruction_ask_symptoms_again()
        else:
            # Chưa xác nhận → nhắc lại
            if session.patient.department and not session.department_suggested:
                session.department_suggested = True
                return _instruction_suggest_dept(session)
            elif not session.patient.department:
                # Chưa có department → cần route
                return _instruction_route_dept(session)
            else:
                return _instruction_confirm_dept(session)

    # ── COLLECT_INFO → CONFIRM_SLIP ──
    elif state == ConversationState.COLLECT_INFO:
        # Cập nhật data nếu có
        if extracted.get("full_name"):
            session.patient.full_name = extracted["full_name"]
        if extracted.get("date_of_birth"):
            session.patient.date_of_birth = extracted["date_of_birth"]

        session.info_attempts += 1

        # Kiểm tra đã đủ thông tin chưa
        if session.patient.full_name and session.patient.date_of_birth:
            session.state = ConversationState.CONFIRM_SLIP
            return _instruction_confirm_slip(session)
        else:
            return _instruction_collect_info(session)

    # ── CONFIRM_SLIP → COMPLETED ──
    elif state == ConversationState.CONFIRM_SLIP:
        if extracted.get("confirm_slip") in ("yes", "đồng ý", "xác nhận", True):
            session.state = ConversationState.COMPLETED
            return "REGISTER_PATIENT"  # Signal đặc biệt để router thực hiện đăng ký
        elif extracted.get("confirm_slip") in ("no", "không", "sửa", False):
            # Quay lại COLLECT_INFO để sửa
            session.state = ConversationState.COLLECT_INFO
            session.info_attempts = 0
            return _instruction_edit_info()
        else:
            return _instruction_confirm_slip(session)

    # ── COMPLETED ──
    elif state == ConversationState.COMPLETED:
        return _instruction_completed()

    return ""


# ===================== INSTRUCTION BUILDERS =====================

def _instruction_ask_symptoms() -> str:
    return (
        "[CHỈ DẪN NỘI BỘ - KHÔNG hiển thị cho bệnh nhân]\n"
        "Hãy chào bệnh nhân thân thiện và hỏi họ đang có triệu chứng gì "
        "hoặc muốn khám gì. Chỉ hỏi DUY NHẤT câu này."
    )


def _instruction_ask_symptoms_again() -> str:
    return (
        "[CHỈ DẪN NỘI BỘ - KHÔNG hiển thị cho bệnh nhân]\n"
        "Bệnh nhân không đồng ý với khoa được gợi ý. "
        "Hãy nhẹ nhàng hỏi lại triệu chứng hoặc lý do khám cụ thể hơn."
    )


def _instruction_route_dept(session: Session) -> str:
    return (
        f"[CHỈ DẪN NỘI BỘ - KHÔNG hiển thị cho bệnh nhân]\n"
        f"Triệu chứng bệnh nhân: \"{session.patient.symptoms}\"\n"
        f"Dựa trên triệu chứng, hãy gợi ý khoa khám phù hợp nhất từ danh sách khoa trong hệ thống. "
        f"Sau đó HỎI bệnh nhân xác nhận có đồng ý khám tại khoa đó không."
    )


def _instruction_suggest_dept(session: Session) -> str:
    return (
        f"[CHỈ DẪN NỘI BỘ - KHÔNG hiển thị cho bệnh nhân]\n"
        f"Đã gợi ý khoa: {session.patient.department}. "
        f"Hãy hỏi bệnh nhân xác nhận có đồng ý khám tại khoa này không."
    )


def _instruction_confirm_dept(session: Session) -> str:
    return (
        f"[CHỈ DẪN NỘI BỘ - KHÔNG hiển thị cho bệnh nhân]\n"
        f"Khoa gợi ý: {session.patient.department}. "
        f"Bệnh nhân chưa xác nhận rõ ràng. Hãy hỏi lại một cách lịch sự: "
        f"\"Bạn có đồng ý khám tại {session.patient.department} không ạ?\""
    )


def _instruction_collect_info(session: Session) -> str:
    missing = []
    if not session.patient.full_name:
        missing.append("họ và tên đầy đủ")
    if not session.patient.date_of_birth:
        missing.append("năm sinh (hoặc ngày tháng năm sinh)")
    
    if not missing:
        return _instruction_confirm_slip(session)
    
    missing_str = " và ".join(missing)
    return (
        f"[CHỈ DẪN NỘI BỘ - KHÔNG hiển thị cho bệnh nhân]\n"
        f"Cần thu thập thêm: {missing_str}.\n"
        f"Hãy lịch sự hỏi bệnh nhân cung cấp {missing_str} để hoàn tất đăng ký. "
        f"Hỏi ngắn gọn, TỪNG thông tin một."
    )


def _instruction_confirm_slip(session: Session) -> str:
    p = session.patient
    return (
        f"[CHỈ DẪN NỘI BỘ - KHÔNG hiển thị cho bệnh nhân]\n"
        f"Đã thu thập đủ thông tin. Hãy xác nhận lại với bệnh nhân:\n"
        f"- Họ tên: {p.full_name}\n"
        f"- Năm sinh: {p.date_of_birth}\n"
        f"- Triệu chứng: {p.symptoms}\n"
        f"- Khoa khám: {p.department}\n"
        f"Hỏi bệnh nhân: \"Thông tin trên đã chính xác chưa ạ? "
        f"Nếu đúng, em sẽ tiến hành đăng ký và cấp số thứ tự cho anh/chị.\""
    )


def _instruction_edit_info() -> str:
    return (
        "[CHỈ DẪN NỘI BỘ - KHÔNG hiển thị cho bệnh nhân]\n"
        "Bệnh nhân muốn sửa thông tin. Hãy hỏi họ muốn sửa thông tin nào "
        "(họ tên, năm sinh, triệu chứng)."
    )


def _instruction_completed() -> str:
    return (
        "[CHỈ DẪN NỘI BỘ - KHÔNG hiển thị cho bệnh nhân]\n"
        "Đăng ký đã hoàn tất. Nếu bệnh nhân hỏi thêm, hãy nhắc họ "
        "mang phiếu đăng ký đến khoa khám và chờ gọi số thứ tự. "
        "KHÔNG trả lời câu hỏi ngoài phạm vi tiếp tân."
    )
