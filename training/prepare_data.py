import json
import random
import os

# ================= MÔ PHỎNG PROMPT CỦA BACKEND =================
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

def load_knowledge_base():
    kb_path = os.path.join(os.path.dirname(__file__), "..", "backend", "knowledge_base", "symptoms_departments.json")
    with open(kb_path, "r", encoding="utf-8") as f:
        return json.load(f)

def generate_dataset(kb_data):
    dataset = []
    
    # 1. TẠO TASK CHAT BÌNH THƯỜNG (State Mismatches & Conversational)
    
    # State: GREETING & ASK SYMPTOMS
    for _ in range(30):
        dataset.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": random.choice(["Xin chào", "Chào bạn", "Bot ơi", "Alo"])},
                {"role": "system", "content": "[CHỈ DẪN NỘI BỘ - KHÔNG hiển thị cho bệnh nhân]\nHãy chào bệnh nhân thân thiện và hỏi họ đang có triệu chứng gì hoặc muốn khám gì. Chỉ hỏi DUY NHẤT câu này."},
                {"role": "assistant", "content": random.choice([
                    "Chào bạn, mình là trợ lý ảo y tế. Bạn đang gặp vấn đề gì về sức khỏe ạ?",
                    "Dạ chào bạn, mình có thể giúp gì cho bạn hôm nay? Bạn hãy nêu triệu chứng để mình tư vấn khoa khám nhé.",
                    "Xin chào! Bạn vui lòng chia sẻ triệu chứng bệnh để mình hỗ trợ tư vấn khoa nhé."
                ])}
            ]
        })

    # State: COLLECT INFO (Hỏi tên tuổi)
    names = ["Phạm Tiến Đạt", "Nguyễn Văn An", "Trần Thị Bé", "Lê Hoàng Mai", "Hoàng Nam", "Bùi Thị Ngọc"]
    years = ["1990", "2004", "1985", "1976", "2010", "1999"]
    for _ in range(50):
        dataset.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": random.choice(["Tôi đồng ý", "Vâng", "Ok", "Đăng ký khám cho tôi"])},
                {"role": "system", "content": "[CHỈ DẪN NỘI BỘ - KHÔNG hiển thị cho bệnh nhân]\nCần thu thập thêm: họ và tên đầy đủ và năm sinh (hoặc ngày tháng năm sinh).\nHãy lịch sự hỏi bệnh nhân cung cấp thông tin này để hoàn tất đăng ký."},
                {"role": "assistant", "content": "Dạ vâng, để tiến hành đăng ký, bạn vui lòng cho mình xin họ và tên đầy đủ cùng năm sinh của bạn ạ."}
            ]
        })

    # State: CONFIRM SLIP
    for _ in range(50):
        name = random.choice(names)
        year = random.choice(years)
        dataset.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Tôi tên là {name} sinh năm {year}"},
                {"role": "system", "content": f"[CHỈ DẪN NỘI BỘ - KHÔNG hiển thị cho bệnh nhân]\nĐã thu thập đủ thông tin. Hãy xác nhận lại với bệnh nhân:\n- Họ tên: {name}\n- Năm sinh: {year}\n- Triệu chứng: Đau đầu\n- Khoa khám: Khoa Thần Kinh\nHỏi bệnh nhân: \"Thông tin trên đã chính xác chưa ạ? Nếu đúng, em sẽ tiến hành đăng ký và cấp số thứ tự cho anh/chị.\""},
                {"role": "assistant", "content": f"Dạ, mình xin xác nhận lại thông tin của bạn:\n- Họ tên: {name}\n- Năm sinh: {year}\n- Khoa khám: Khoa Thần Kinh.\n\nThông tin trên đã chính xác chưa ạ? Nếu đúng, mình sẽ tiến hành cấp số thứ tự cho bạn."}
            ]
        })

    # 2. TẠO TASK DEPARTMENT ROUTING (JSON)
    for dept in kb_data:
        department_name = dept["department"]
        symptoms = dept["symptoms"]
        
        # Tạo Task Chat (ROUTE_DEPT)
        for symptom in symptoms:
            for _ in range(2):
                dataset.append({
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"Tôi bị {symptom}"},
                        {"role": "system", "content": f"[CHỈ DẪN NỘI BỘ - KHÔNG hiển thị cho bệnh nhân]\nTriệu chứng bệnh nhân: \"{symptom}\"\nDựa trên triệu chứng, hãy gợi ý khoa khám phù hợp nhất từ danh sách khoa trong hệ thống. Sau đó HỎI bệnh nhân xác nhận có đồng ý khám tại khoa đó không."},
                        {"role": "assistant", "content": f"Chào bạn, với triệu chứng {symptom}, khoa khám phù hợp nhất là {department_name}. Bạn có muốn mình đăng ký khám tại khoa này luôn không ạ?"}
                    ]
                })

            # Tạo Task JSON (DEPARTMENT_ROUTING_PROMPT)
            dataset.append({
                "messages": [
                    {"role": "system", "content": DEPARTMENT_ROUTING_PROMPT},
                    {"role": "user", "content": f"Symptoms: {symptom}"},
                    {"role": "assistant", "content": json.dumps({"department": department_name}, ensure_ascii=False)}
                ]
            })

    # 3. TẠO TASK ENTITY EXTRACTION (JSON)
    extract_samples = [
        ("Tôi bị đau đầu và chóng mặt", {"symptoms": "đau đầu và chóng mặt", "full_name": None, "date_of_birth": None, "department_confirm": None, "confirm_slip": None}),
        ("Tôi tên là Phạm Tiến Đạt, sinh năm 2004", {"symptoms": None, "full_name": "Phạm Tiến Đạt", "date_of_birth": "2004", "department_confirm": None, "confirm_slip": None}),
        ("Tôi tên Nguyễn Văn A 25 tuổi", {"symptoms": None, "full_name": "Nguyễn Văn A", "date_of_birth": "2001", "department_confirm": None, "confirm_slip": None}), # 2026 - 25 = 2001
        ("đau dạ dày", {"symptoms": "đau dạ dày", "full_name": None, "date_of_birth": None, "department_confirm": None, "confirm_slip": None}),
        ("mình đồng ý", {"symptoms": None, "full_name": None, "date_of_birth": None, "department_confirm": "yes", "confirm_slip": "yes"}),
        ("không nhé đổi khoa khác đi", {"symptoms": None, "full_name": None, "date_of_birth": None, "department_confirm": "no", "confirm_slip": "no"}),
        ("bé nhà mình bị sốt cao, bé tên Lê B, sinh 2020", {"symptoms": "sốt cao", "full_name": "Lê B", "date_of_birth": "2020", "department_confirm": None, "confirm_slip": None})
    ]
    
    # Nhân bản ra nhiều examples để model học không quên
    for text, output_json in extract_samples * 10:
        state_hint = random.choice(["", "\nCurrent state: ASK_SYMPTOMS", "\nCurrent state: COLLECT_INFO"])
        dataset.append({
            "messages": [
                {"role": "system", "content": ENTITY_EXTRACTION_PROMPT + state_hint},
                {"role": "user", "content": text},
                {"role": "assistant", "content": json.dumps(output_json, ensure_ascii=False)}
            ]
        })

    # Xáo trộn
    random.shuffle(dataset)
    return dataset

if __name__ == "__main__":
    kb = load_knowledge_base()
    dataset = generate_dataset(kb)
    
    output_file = os.path.join(os.path.dirname(__file__), "medical_dataset.jsonl")
    with open(output_file, "w", encoding="utf-8") as f:
        for item in dataset:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            
    print(f"✅ Generated {len(dataset)} rich examples! (Combats Catastrophic Forgetting)")
