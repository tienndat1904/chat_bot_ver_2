import sys
import httpx
sys.path.append('.')

from app.config import OLLAMA_BASE_URL
from app.services.llm_service import extract_entities, route_department, chat

import app.config
app.config.OLLAMA_MODEL = "qwen3:8b"
from app.services import llm_service
llm_service.OLLAMA_MODEL = "qwen3:8b"

try:
    print("Testing route_department...")
    print(route_department("Toi bi huong dau dau"))
    print("Testing extract_entities...")
    print(extract_entities("Toi bi dau dau"))
    print("Testing chat...")
    print(chat("session123", [{"role": "user", "content": "Hello"}]))
except Exception as e:
    print("ERROR:", e)
