"""
Medical Chatbot - FastAPI Application Entry Point
Chatbot Tiếp Tân Y Tế - Trung tâm Y tế TP Cao Lãnh
"""
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import RedirectResponse, FileResponse
from app.database.db import init_db
from app.routers import chat, registration

# ===================== APP =====================
app = FastAPI(
    title="Medical Chatbot API",
    description="API cho Chatbot Tiếp Tân Y Tế - Hybrid RAG + Fine-tuned Qwen3",
    version="1.0.0",
)

# ===================== CORS =====================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Cho phép tất cả origin trong development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===================== ROUTERS =====================
app.include_router(chat.router)
app.include_router(registration.router)


# ===================== STARTUP =====================
@app.on_event("startup")
async def startup_event():
    """Khởi tạo database và knowledge base khi app chạy."""
    print("[INFO] Medical Chatbot API dang khoi dong...")
    init_db()
    print("[INFO] Database da duoc khoi tao.")

    # Nạp knowledge base vào ChromaDB
    from app.services.rag_service import load_knowledge_base
    try:
        load_knowledge_base()
        print("[INFO] Knowledge base da san sang.")
    except Exception as e:
        print(f"[WARN] Loi nap knowledge base: {e}")

    print("[INFO] San sang phuc vu benh nhan!")


# ===================== ROOT =====================
@app.get("/")
async def root():
    """Redirect trang chủ sang giao diện chat."""
    return RedirectResponse(url="/chat")


@app.get("/chat")
async def chat_page():
    """Trả về giao diện chat frontend."""
    frontend_path = Path(__file__).resolve().parent.parent.parent / "frontend" / "index.html"
    return FileResponse(str(frontend_path), media_type="text/html")


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "medical-chatbot"}

