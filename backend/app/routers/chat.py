"""
Chat API Router - Endpoint xử lý hội thoại chatbot.
Tích hợp State Machine để quản lý luồng đăng ký khám bệnh.
"""
import re
from datetime import datetime
from fastapi import APIRouter
from app.models.schemas import ChatRequest, ChatResponse
from app.services import llm_service
from app.services.state_machine import (
    get_session, clear_session, advance_state, ConversationState
)
from app.config import SYSTEM_PROMPT, DEPARTMENT_CODES
from app.database.crud import (
    create_patient, get_next_queue_number, create_queue_number, get_waiting_count
)
from app.services.rag_service import retrieve_context, get_department_from_rag

# Tên khoa hợp lệ để trích xuất từ response
_VALID_DEPARTMENTS = set(DEPARTMENT_CODES.keys())


def _extract_department_from_reply(reply: str) -> str | None:
    """Trích xuất tên khoa từ câu trả lời của bot (thường in đậm **Khoa X**)."""
    # Tìm pattern **Khoa ...** trong reply
    matches = re.findall(r'\*\*([^*]*Khoa[^*]*)\*\*', reply)
    for m in matches:
        m = m.strip()
        # Thêm "Khoa " nếu chỉ có tên ngắn (e.g. "Khoa Hô Hấp" vs "Hô Hấp")
        if not m.startswith("Khoa "):
            m = "Khoa " + m
        if m in _VALID_DEPARTMENTS:
            return m
    return None

router = APIRouter(prefix="/api/chat", tags=["Chat"])


@router.post("/", response_model=ChatResponse)
async def send_message(request: ChatRequest):
    """
    Gửi tin nhắn và nhận phản hồi từ chatbot.
    Luồng: trích xuất entity → state transition → RAG retrieval → gọi LLM → trả response.
    """
    session = get_session(request.session_id)

    # ── Bước 1: Trích xuất entity từ tin nhắn ──
    extracted = llm_service.extract_entities(
        request.message,
        current_state=session.state.value,
    )

    # ── Bước 2: State transition ──
    prev_state = session.state
    instruction = advance_state(session, extracted)

    # ── Bước 2b: Nếu vừa chuyển sang ROUTE_DEPT, route department ngay bằng RAG ──
    # Dùng tin nhắn gốc (có thể có dấu) thay vì extracted symptoms (có thể mất dấu)
    if (session.state == ConversationState.ROUTE_DEPT
            and not session.patient.department):
        dept = get_department_from_rag(request.message)
        if not dept and session.patient.symptoms:
            dept = get_department_from_rag(session.patient.symptoms)
        if not dept:
            dept = llm_service.route_department(
                session.patient.symptoms or request.message)
        session.patient.department = dept

    # ── Bước 4: Kiểm tra nếu cần đăng ký ──
    if instruction == "REGISTER_PATIENT":
        return _handle_registration(session, request.session_id)

    # ── Bước 5: Thêm user message vào history & gọi LLM ──
    session.messages.append({"role": "user", "content": request.message})

    # RAG: chỉ lấy context khi cần (hỏi triệu chứng / gợi ý khoa)
    rag_context = ""
    if session.state in (ConversationState.GREETING, ConversationState.ASK_SYMPTOMS,
                         ConversationState.ROUTE_DEPT):
        rag_context = retrieve_context(request.message)

    # Build messages cho LLM (system prompt + history)
    llm_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + session.messages

    reply = llm_service.chat(
        session_id=request.session_id,
        messages=llm_messages,
        instruction=instruction,
        context=rag_context if rag_context else None,
    )

    # Lưu reply vào history
    session.messages.append({"role": "assistant", "content": reply})

    # Nếu bot vừa gợi ý khoa trong ROUTE_DEPT, trích xuất từ reply để đảm bảo nhất quán
    if session.state == ConversationState.ROUTE_DEPT:
        dept_from_reply = _extract_department_from_reply(reply)
        if dept_from_reply:
            session.patient.department = dept_from_reply

    # Giữ history ngắn gọn (max 20 messages)
    if len(session.messages) > 20:
        session.messages = session.messages[-20:]

    return ChatResponse(
        reply=reply,
        session_id=request.session_id,
        state=session.state.value,
        is_complete=False,
    )


def _handle_registration(session, session_id: str) -> ChatResponse:
    """Xử lý đăng ký bệnh nhân khi state machine báo REGISTER_PATIENT."""
    patient = session.patient
    today = datetime.now().strftime("%Y-%m-%d")
    dept_code = DEPARTMENT_CODES.get(patient.department, "NOI")

    # Lấy số thứ tự tiếp theo
    seq = get_next_queue_number(dept_code, today)

    # Tạo patient record
    patient_data = {
        "full_name": patient.full_name,
        "date_of_birth": patient.date_of_birth,
        "department": patient.department,
        "symptoms": patient.symptoms,
    }
    patient_id = create_patient(patient_data)

    # Tạo queue number
    queue_str = create_queue_number(dept_code, today, seq, patient_id)
    patient.queue_number = queue_str

    # Đếm số người chờ
    waiting = get_waiting_count(dept_code, today)

    # Tạo phiếu đăng ký dạng text
    slip = {
        "patient_id": patient_id,
        "full_name": patient.full_name,
        "date_of_birth": patient.date_of_birth,
        "symptoms": patient.symptoms,
        "department": patient.department,
        "queue_number": queue_str,
        "waiting_count": waiting,
        "registration_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    reply = (
        f"✅ **Đăng ký khám bệnh thành công!**\n\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"🏥 **PHIẾU ĐĂNG KÝ KHÁM BỆNH**\n"
        f"Trung tâm Y tế TP Cao Lãnh\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"👤 Họ tên: **{patient.full_name}**\n"
        f"📅 Năm sinh: {patient.date_of_birth}\n"
        f"🩺 Triệu chứng: {patient.symptoms}\n"
        f"🏢 Khoa khám: **{patient.department}**\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"🔢 Số thứ tự: **{queue_str}**\n"
        f"👥 Số người đang chờ: {waiting}\n"
        f"🕐 Thời gian: {slip['registration_time']}\n"
        f"━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        f"Vui lòng đến **{patient.department}** và chờ gọi số thứ tự ạ. "
        f"Chúc anh/chị sức khỏe! 🙏"
    )

    session.messages.append({"role": "assistant", "content": reply})

    return ChatResponse(
        reply=reply,
        session_id=session_id,
        state=session.state.value,
        is_complete=True,
        registration_slip=slip,
    )


@router.delete("/{session_id}")
async def clear_session_endpoint(session_id: str):
    """Xóa lịch sử hội thoại & state của một session."""
    clear_session(session_id)
    return {"message": f"Session {session_id} đã được xóa."}
