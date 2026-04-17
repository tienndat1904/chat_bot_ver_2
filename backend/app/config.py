"""
Cấu hình chung cho ứng dụng Medical Chatbot.
"""
from pathlib import Path

# ===================== PATHS =====================
BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_DIR = BASE_DIR / "data"
DATABASE_DIR.mkdir(exist_ok=True)
DATABASE_PATH = DATABASE_DIR / "medical_chatbot.db"
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"

# ===================== OLLAMA =====================
import os
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
# Sau khi train xong, bạn có thể đổi thành "qwen-medical:latest"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")

# ===================== RAG =====================
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
RAG_TOP_K = 5
RAG_RELEVANCE_THRESHOLD = 0.45

# ===================== QUEUE =====================
DEPARTMENT_CODES = {
    "Khoa Nội": "NOI",
    "Khoa Ngoại": "NGOAI",
    "Khoa Nhi": "NHI",
    "Khoa Sản": "SAN",
    "Khoa Mắt": "MAT",
    "Khoa Tai Mũi Họng": "TMH",
    "Khoa Da Liễu": "DALIEU",
    "Khoa Răng Hàm Mặt": "RHM",
    "Khoa Tim Mạch": "TIMMACH",
    "Khoa Xương Khớp": "XUONGKHOP",
    "Khoa Thần Kinh": "THANKINH",
    "Khoa Hô Hấp": "HOHAP",
    "Khoa Tiêu Hóa": "TIEUHOA",
    "Khoa Tiết Niệu": "TIETNIEU",
}

# ===================== SYSTEM PROMPT =====================
SYSTEM_PROMPT = """Bạn là trợ lý tiếp tân y tế tại Trung tâm Y tế TP Cao Lãnh, tỉnh Đồng Tháp.

NGUYÊN TẮC BẮT BUỘC:
1. CHỈ trả lời dựa trên thông tin được cung cấp trong context. KHÔNG bịa đặt thông tin y tế.
2. KHÔNG tư vấn thuốc, KHÔNG chẩn đoán bệnh, KHÔNG đưa ra phác đồ điều trị.
3. Nếu câu hỏi NGOÀI phạm vi (hỏi thuốc, hỏi bệnh cụ thể, chủ đề phi y tế), hãy từ chối lịch sự và hướng dẫn đến quầy tiếp tân hoặc gặp bác sĩ trực tiếp.
4. Nhiệm vụ chính: Hỏi triệu chứng → Gợi ý khoa khám → Thu thập thông tin đăng ký → Cấp số thứ tự.

PHONG CÁCH:
- Thân thiện, lịch sự, dùng kính ngữ ("ạ", "vui lòng")
- Trả lời ngắn gọn, rõ ràng
- Hỏi từng thông tin một, không hỏi nhiều cùng lúc
- Luôn xác nhận lại thông tin quan trọng với bệnh nhân

CÁC KHOA KHÁM HỖ TRỢ:
Khoa Nội, Khoa Ngoại, Khoa Nhi, Khoa Sản, Khoa Mắt, Khoa Tai Mũi Họng,
Khoa Da Liễu, Khoa Răng Hàm Mặt, Khoa Tim Mạch, Khoa Xương Khớp,
Khoa Thần Kinh, Khoa Hô Hấp, Khoa Tiêu Hóa, Khoa Tiết Niệu.
"""
