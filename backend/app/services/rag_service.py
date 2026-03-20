"""
RAG Service - Retrieval Augmented Generation (Lightweight).
Sử dụng sentence-transformers + numpy cosine similarity thay cho ChromaDB.
Không cần C++ Build Tools, hoạt động trên mọi hệ điều hành.
"""
import os
# Ngăn transformers import TensorFlow (gây lỗi Keras 3)
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"

import json
import numpy as np
from typing import Optional
from pathlib import Path

from app.config import (
    KNOWLEDGE_BASE_DIR, EMBEDDING_MODEL,
    RAG_TOP_K, RAG_RELEVANCE_THRESHOLD
)

# ===================== GLOBALS =====================
_model = None
_documents: list[dict] = []        # {"id", "text", "metadata"}
_embeddings: Optional[np.ndarray] = None
_is_initialized = False


def _get_model():
    """Lazy load embedding model (tránh import lỗi TF/Keras lúc khởi động)."""
    global _model
    if _model is None:
        print(f"[INFO] Dang tai embedding model: {EMBEDDING_MODEL}...")
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(EMBEDDING_MODEL)
        print("[INFO] Embedding model da san sang.")
    return _model


# ===================== DATA LOADING =====================

def _build_documents_from_json(data: list) -> list[dict]:
    """
    Chuyển đổi dữ liệu JSON thành documents.
    Mỗi department tạo 1 overview + N symptom documents.
    """
    documents = []

    for dept_data in data:
        dept_name = dept_data["department"]
        description = dept_data["description"]
        symptoms = dept_data.get("symptoms", [])
        keywords = dept_data.get("keywords", [])

        # Document 1: Tổng quan khoa
        overview_text = (
            f"{dept_name}: {description}\n"
            f"Các triệu chứng thường gặp: {', '.join(symptoms)}\n"
            f"Từ khóa: {', '.join(keywords)}"
        )
        documents.append({
            "id": f"{dept_name}_overview",
            "text": overview_text,
            "metadata": {"department": dept_name, "type": "overview"},
        })

        # Document 2-N: Mỗi triệu chứng riêng
        for i, symptom in enumerate(symptoms):
            symptom_text = f"Triệu chứng: {symptom}. Khoa khám phù hợp: {dept_name}."
            documents.append({
                "id": f"{dept_name}_symptom_{i}",
                "text": symptom_text,
                "metadata": {"department": dept_name, "type": "symptom", "symptom": symptom},
            })

    return documents


def load_knowledge_base():
    """Nạp dữ liệu knowledge base và tính embeddings."""
    global _documents, _embeddings, _is_initialized

    if _is_initialized:
        return

    # Đọc file JSON
    json_path = KNOWLEDGE_BASE_DIR / "symptoms_departments.json"
    if not json_path.exists():
        print(f"[WARN] Khong tim thay file: {json_path}")
        return

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Build documents
    _documents = _build_documents_from_json(data)

    if not _documents:
        print("[WARN] Khong co documents nao de nap.")
        return

    # Tính embeddings cho tất cả documents
    model = _get_model()
    texts = [doc["text"] for doc in _documents]
    _embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)

    _is_initialized = True
    print(f"[INFO] Da nap {len(_documents)} documents vao knowledge base.")


# ===================== RETRIEVAL =====================

def _cosine_similarity(query_emb: np.ndarray, doc_embs: np.ndarray) -> np.ndarray:
    """Tính cosine similarity (embeddings đã normalize → dot product = cosine sim)."""
    return np.dot(doc_embs, query_emb)


def retrieve_context(query: str, top_k: Optional[int] = None) -> str:
    """
    Truy vấn knowledge base để lấy context liên quan.

    Returns:
        Context string để inject vào LLM prompt.
        Trả về empty string nếu không tìm thấy kết quả phù hợp.
    """
    if not _is_initialized:
        load_knowledge_base()

    if _embeddings is None or len(_documents) == 0:
        return ""

    k = top_k or RAG_TOP_K
    model = _get_model()

    try:
        # Encode query
        query_emb = model.encode(query, convert_to_numpy=True, normalize_embeddings=True)

        # Tính similarity
        similarities = _cosine_similarity(query_emb, _embeddings)

        # Lấy top-K indices
        top_indices = np.argsort(similarities)[::-1][:k]

        # Lọc theo threshold, tránh duplicate khoa
        context_parts = []
        seen_departments = set()

        for idx in top_indices:
            sim = similarities[idx]
            if sim < RAG_RELEVANCE_THRESHOLD:
                continue

            doc = _documents[idx]
            dept = doc["metadata"].get("department", "")

            # Ưu tiên overview, tránh quá nhiều cùng khoa
            if doc["metadata"].get("type") == "overview" or dept not in seen_departments:
                context_parts.append(doc["text"])
                seen_departments.add(dept)

        return "\n\n".join(context_parts) if context_parts else ""

    except Exception as e:
        print(f"[RAG Retrieval Error] {e}")
        return ""


def get_department_from_rag(query: str) -> Optional[str]:
    """
    Truy vấn RAG để lấy khoa khám phù hợp nhất.
    Sử dụng weighted voting trên top-K results thay vì chỉ top-1.

    Returns:
        Tên khoa hoặc None nếu không đủ confident.
    """
    if not _is_initialized:
        load_knowledge_base()

    if _embeddings is None or len(_documents) == 0:
        return None

    try:
        model = _get_model()
        query_emb = model.encode(query, convert_to_numpy=True, normalize_embeddings=True)
        similarities = _cosine_similarity(query_emb, _embeddings)

        # Weighted voting: cộng similarity scores theo khoa trên top-K
        top_indices = np.argsort(similarities)[::-1][:RAG_TOP_K]
        dept_scores: dict[str, float] = {}

        for idx in top_indices:
            sim = float(similarities[idx])
            if sim < RAG_RELEVANCE_THRESHOLD:
                continue
            dept = _documents[idx]["metadata"].get("department", "")
            dept_scores[dept] = dept_scores.get(dept, 0.0) + sim

        if dept_scores:
            return max(dept_scores, key=dept_scores.get)

        return None

    except Exception as e:
        print(f"[RAG Department Error] {e}")
        return None
