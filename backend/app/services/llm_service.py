"""
LLM Service - Giao tiếp với Ollama API.
Quản lý conversation history, entity extraction, và department routing.
"""
from typing import Optional
import json
import re
import httpx
from app.config import OLLAMA_BASE_URL, OLLAMA_MODEL, SYSTEM_PROMPT, DEPARTMENT_CODES


# HTTP client với timeout dài cho CPU inference
_http_client = httpx.Client(timeout=httpx.Timeout(600.0))


# ===================== HELPER =====================

def _extract_reply(content: str) -> str:
    """
    Trích xuất phần trả lời thực từ output Qwen3.
    Qwen3 mặc định sinh <think>...</think> block trước khi trả lời.
    """
    if not content:
        return ""
    
    # Trường hợp 1: Có cặp <think>...</think> đầy đủ
    if "<think>" in content and "</think>" in content:
        parts = content.split("</think>")
        reply = parts[-1].strip()
        return reply
    
    # Trường hợp 2: Có <think> nhưng chưa đóng
    if "<think>" in content and "</think>" not in content:
        return "Xin lỗi, hệ thống đang xử lý. Vui lòng thử lại ạ."
    
    # Trường hợp 3: Không có thinking tags
    return content.strip()


def _call_ollama(messages: list, temperature: float = 0.3,
                 num_predict: int = 1024, think: bool = True,
                 json_format: bool = False) -> str:
    """Gọi Ollama API chung, trả về raw content."""
    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": 0.9,
            "num_predict": num_predict,
        },
    }
    # Qwen3: tắt thinking khi chỉ cần JSON output
    if not think:
        payload["think"] = False
    # Ollama format=json: ép model trả về JSON hợp lệ
    if json_format:
        payload["format"] = "json"
    response = _http_client.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json=payload,
    )
    response.raise_for_status()
    result = response.json()
    return result["message"].get("content", "")


# ===================== ENTITY EXTRACTION =====================

ENTITY_EXTRACTION_PROMPT = """Extract info from patient message into JSON. IMPORTANT: Always add Vietnamese diacritics to symptoms (e.g. "dau dau" → "đau đầu", "ho kho tho" → "ho, khó thở"). If patient gives age (e.g. "21 tuoi"), convert to birth year (current year minus age).

Fields:
- "symptoms": symptom description WITH Vietnamese diacritics, or null
- "full_name": patient full name or null
- "date_of_birth": birth year (4 digits) or null. Convert age to year: 21 tuoi in 2026 → "2005"
- "department_confirm": "yes"/"no"/null
- "confirm_slip": "yes"/"no"/null

Examples:
"Toi bi dau dau" → {"symptoms":"đau đầu","full_name":null,"date_of_birth":null,"department_confirm":null,"confirm_slip":null}
"toi bi ho va kho tho" → {"symptoms":"ho và khó thở","full_name":null,"date_of_birth":null,"department_confirm":null,"confirm_slip":null}
"Nguyen Van An, 1990" → {"symptoms":null,"full_name":"Nguyễn Văn An","date_of_birth":"1990","department_confirm":null,"confirm_slip":null}
"Hoang Tien Dat, 21 tuoi" → {"symptoms":null,"full_name":"Hoàng Tiến Đạt","date_of_birth":"2005","department_confirm":null,"confirm_slip":null}
"""


def extract_entities(user_message: str, current_state: str = "") -> dict:
    """
    Trích xuất entities từ tin nhắn bệnh nhân bằng Qwen3.
    
    Args:
        user_message: Tin nhắn gốc của bệnh nhân
        current_state: Trạng thái hiện tại (để model hiểu context)
    
    Returns:
        Dict chứa các entity được trích xuất
    """
    default = {
        "symptoms": None, "full_name": None, "date_of_birth": None,
        "department_confirm": None, "confirm_slip": None
    }

    # Rule-based: xác nhận ngắn gọn (tránh gọi LLM không cần thiết)
    msg_lower = user_message.strip().lower()
    _YES = {"co", "có", "dong y", "đồng ý", "duoc", "được", "ok", "oke",
            "vang", "vâng", "u", "ừ", "uh", "yes", "dung", "đúng",
            "dung roi", "đúng rồi", "dung vay", "đúng vậy",
            "xac nhan", "xác nhận", "chac chan", "chắc chắn",
            "di", "đi", "roi", "rồi", "chiu", "chịu"}
    _NO = {"khong", "không", "ko", "k", "no", "chua", "chưa",
           "doi khoa", "đổi khoa", "sua", "sửa", "thoi", "thôi"}
    if msg_lower in _YES:
        if current_state in ("ROUTE_DEPT",):
            default["department_confirm"] = "yes"
        elif current_state in ("CONFIRM_SLIP",):
            default["confirm_slip"] = "yes"
        else:
            default["department_confirm"] = "yes"
            default["confirm_slip"] = "yes"
        return default
    if msg_lower in _NO:
        if current_state in ("ROUTE_DEPT",):
            default["department_confirm"] = "no"
        elif current_state in ("CONFIRM_SLIP",):
            default["confirm_slip"] = "no"
        else:
            default["department_confirm"] = "no"
            default["confirm_slip"] = "no"
        return default

    try:
        state_hint = f"\nCurrent state: {current_state}" if current_state else ""

        messages = [
            {"role": "system", "content": ENTITY_EXTRACTION_PROMPT + state_hint},
            {"role": "user", "content": user_message}
        ]

        raw = _call_ollama(messages, temperature=0.0, num_predict=256,
                          think=False, json_format=True)

        # format=json đảm bảo output là JSON hợp lệ
        json_match = re.search(r'\{[^{}]*\}', raw, re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group())
            # Merge với default để đảm bảo đủ keys
            for key in default:
                if key in parsed and parsed[key]:
                    default[key] = parsed[key]

        return default
        
    except Exception as e:
        print(f"[Entity Extraction Error] {e}")
        return default


# ===================== DEPARTMENT ROUTING =====================

DEPARTMENT_ROUTING_PROMPT = """Given symptoms, return JSON with the best matching department.

Departments:
Khoa Nội (fever, fatigue, diabetes, blood pressure), Khoa Ngoại (injury, surgery, tumor),
Khoa Nhi (children <16), Khoa Sản (pregnancy, gynecology), Khoa Mắt (eye problems),
Khoa Tai Mũi Họng (throat, ear, nose), Khoa Da Liễu (skin, allergy, rash),
Khoa Răng Hàm Mặt (dental), Khoa Tim Mạch (chest pain, heart),
Khoa Xương Khớp (joint, back, bone), Khoa Thần Kinh (headache, dizziness, numbness),
Khoa Hô Hấp (cough, breathing), Khoa Tiêu Hóa (stomach, diarrhea, constipation),
Khoa Tiết Niệu (urinary)

Return: {"department": "Khoa ..."}
"""


def route_department(symptoms: str) -> str:
    """
    Phân loại triệu chứng → khoa khám phù hợp.

    Returns:
        Tên khoa (ví dụ: "Khoa Thần Kinh")
    """
    valid_departments = set(DEPARTMENT_CODES.keys())

    try:
        messages = [
            {"role": "system", "content": DEPARTMENT_ROUTING_PROMPT},
            {"role": "user", "content": f"Symptoms: {symptoms}"}
        ]

        raw = _call_ollama(messages, temperature=0.0, num_predict=64,
                           think=False, json_format=True)

        # Parse JSON response
        json_match = re.search(r'\{[^{}]*\}', raw, re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group())
            dept = parsed.get("department", "").strip()
            if dept in valid_departments:
                return dept
            # Fuzzy match
            for valid_dept in valid_departments:
                if valid_dept in dept or dept in valid_dept:
                    return valid_dept

        return "Khoa Nội"  # Mặc định

    except Exception as e:
        print(f"[Department Routing Error] {e}")
        return "Khoa Nội"


# ===================== CHAT (STATE-AWARE) =====================

def chat(session_id: str, messages: list, instruction: Optional[str] = None,
         context: Optional[str] = None) -> str:
    """
    Gửi tin nhắn đến Ollama và nhận phản hồi (state-aware).
    
    Args:
        session_id: ID phiên hội thoại
        messages: Lịch sử hội thoại (đã bao gồm system prompt)
        instruction: Chỉ dẫn nội bộ từ state machine
        context: Context từ RAG pipeline
    
    Returns:
        Câu trả lời từ model
    """
    # Tạo bản sao messages để không ảnh hưởng original
    send_messages = list(messages)
    
    # Thêm instruction từ state machine
    if instruction:
        send_messages.append({
            "role": "system",
            "content": instruction
        })
    
    # Thêm RAG context nếu có
    if context:
        send_messages.append({
            "role": "system",
            "content": (
                f"[THÔNG TIN THAM KHẢO TỪ CƠ SỞ DỮ LIỆU]\n{context}\n\n"
                f"Hãy trả lời CHỈ DỰA TRÊN thông tin tham khảo ở trên."
            )
        })
    
    try:
        raw_content = _call_ollama(send_messages, temperature=0.3, num_predict=2048)
        assistant_reply = _extract_reply(raw_content)

        # Nếu content rỗng (thinking dùng hết token), retry không thinking
        if not assistant_reply:
            raw_content = _call_ollama(
                send_messages, temperature=0.3, num_predict=512, think=False)
            assistant_reply = raw_content.strip()

        if not assistant_reply:
            assistant_reply = (
                "Xin lỗi, vui lòng nhắc lại câu hỏi của bạn ạ."
            )

        return assistant_reply
        
    except httpx.TimeoutException:
        return "Xin lỗi, hệ thống đang xử lý chậm. Vui lòng thử lại sau giây lát ạ."
    except Exception as e:
        return (
            f"Xin lỗi, hệ thống đang gặp sự cố. "
            f"Vui lòng thử lại hoặc liên hệ quầy tiếp tân. (Lỗi: {str(e)})"
        )
