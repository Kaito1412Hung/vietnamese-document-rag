"""
rag_engine.py - RAG Engine
- Model: llama3.1:8b (chính xác hơn llama3.2:3b với tiếng Việt)
- Hybrid retrieval: semantic + ưu tiên trang bìa cho câu hỏi metadata
- Prompt cực kỳ chặt chẽ: không hallucinate
"""

import json
import urllib.request
import urllib.error
import streamlit as st
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# ──────────────────────────────────────────────────────────────
# CẤU HÌNH
# ──────────────────────────────────────────────────────────────
CHROMA_DB_PATH  = "./chroma_db"
COLLECTION_NAME = "rag_documents"
OLLAMA_MODEL    = "gemma4:e4b"       # Google Gemma 4 Efficient - tốt cho tiếng Việt
OLLAMA_BASE_URL = "http://localhost:11434"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

K_NORMAL  = 10
K_SUMMARY = 20

# Từ khoá → câu hỏi tóm tắt
SUMMARY_KEYWORDS = [
    "tóm tắt", "tổng quan", "toàn bộ", "tổng hợp", "nội dung chính",
    "giới thiệu", "mô tả", "khái quát", "overview", "summary",
    "nói về gì", "về chủ đề gì", "chủ đề"
]

# Từ khoá → câu hỏi về metadata/trang bìa
COVER_KEYWORDS = [
    "tên đề tài", "đề tài", "tên báo cáo", "tiêu đề",
    "sinh viên", "họ tên", "tên sinh viên", "tác giả",
    "mã số sinh viên", "mssv", "mã sinh viên",
    "giáo viên hướng dẫn", "gvhd", "giảng viên",
    "lớp", "khoá", "trường", "khoa", "ngành",
    "năm", "ngày", "tháng", "thực hiện"
]

# Từ khoá → câu hỏi liệt kê toàn bộ kho
INVENTORY_KEYWORDS = [
    "kho có", "trong kho", "những đề tài", "danh sách",
    "liệt kê", "tất cả", "bao nhiêu tài liệu", "có những",
    "có gì", "đề tài nào", "tài liệu nào", "mỗi dự án",
    "mỗi tài liệu", "mỗi đề tài", "các đề tài",
]

# ──────────────────────────────────────────────────────────────
# CACHE
# ──────────────────────────────────────────────────────────────

@st.cache_resource
def get_embeddings():
    print(f"[RAG] Tải embedding: {EMBEDDING_MODEL}...")
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

@st.cache_resource
def get_vectorstore():
    print(f"[RAG] Kết nối ChromaDB: {CHROMA_DB_PATH}...")
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_DB_PATH
    )

# ──────────────────────────────────────────────────────────────
# GỌI OLLAMA
# ──────────────────────────────────────────────────────────────

def _call_ollama(prompt: str, system: str = "") -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = json.dumps({
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": 0.0,      # 0 = deterministic, bám sát văn bản nhất
            "top_p": 0.9,
            "repeat_penalty": 1.1,
            "num_ctx": 4096          # Context window lớn hơn
        }
    }).encode("utf-8")

    req = urllib.request.Request(
        f"{OLLAMA_BASE_URL}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))["message"]["content"]

# ──────────────────────────────────────────────────────────────
# PHÁT HIỆN LOẠI CÂU HỎI
# ──────────────────────────────────────────────────────────────

def _detect_query_type(question: str) -> str:
    q = question.lower()
    if any(kw in q for kw in INVENTORY_KEYWORDS):
        return "inventory"  # Hỏi về toàn bộ kho
    if any(kw in q for kw in SUMMARY_KEYWORDS):
        return "summary"
    if any(kw in q for kw in COVER_KEYWORDS):
        return "cover"
    return "normal"

# ──────────────────────────────────────────────────────────────
# LẤY CHUNKS TRANG ĐẦU (trang bìa)
# ──────────────────────────────────────────────────────────────

def _get_all_docs_cover_chunks(vs) -> list:
    """
    Lấy chunk trang bìa (page 0-1) từ TẤT CẢ tài liệu trong kho.
    Dùng cho câu hỏi inventory: 'kho có những đề tài gì?'
    Đảm bảo mỗi tài liệu đều có đại diện trong context.
    """
    from langchain_core.documents import Document
    try:
        # Lấy tất cả chunks từ trang 0 và 1
        result = vs.get(
            where={"page": {"$in": [0, 1]}},
            include=["documents", "metadatas"]
        )
        ids    = result.get("ids", [])
        texts  = result.get("documents", [])
        metas  = result.get("metadatas", [])

        if not ids:
            # Nếu không có page metadata, lấy chunk đầu theo từng doc_id
            all_data = vs.get(include=["documents", "metadatas"])
            seen_docs = set()
            merged    = []
            for text, meta in zip(all_data.get("documents", []),
                                   all_data.get("metadatas", [])):
                if not meta: continue
                did = meta.get("doc_id", "")
                if did and did not in seen_docs:
                    seen_docs.add(did)
                    merged.append(Document(page_content=text, metadata=meta))
            return merged

        # Group theo doc_id — lấy tối đa 3 chunk/tài liệu
        doc_groups = {}
        for text, meta in zip(texts, metas):
            if not meta: continue
            did = meta.get("doc_id", "")
            if did not in doc_groups:
                doc_groups[did] = []
            if len(doc_groups[did]) < 3:
                doc_groups[did].append(Document(page_content=text, metadata=meta))

        # Flatten: 3 chunk đầu của mỗi tài liệu
        all_cover = []
        for chunks in doc_groups.values():
            all_cover.extend(chunks)
        return all_cover

    except Exception as e:
        print(f"[RAG] Lỗi lấy cover chunks: {e}")
        return []


def _get_cover_chunks(vs, k: int = 6) -> list:
    """
    Lấy các chunks từ trang 0 và 1 (trang bìa) —
    nơi chứa tên đề tài, sinh viên, GVHD, mã số...
    """
    try:
        result = vs.get(
            where={"page": {"$in": [0, 1]}},
            include=["documents", "metadatas"]
        )
        ids    = result.get("ids", [])
        docs_  = result.get("documents", [])
        metas  = result.get("metadatas", [])

        if not ids:
            return []

        # Tạo Document objects giả để dùng chung với similarity_search
        from langchain_core.documents import Document
        cover_docs = []
        for doc_text, meta in zip(docs_, metas):
            cover_docs.append(Document(page_content=doc_text, metadata=meta or {}))

        return cover_docs[:k]
    except Exception as e:
        print(f"[RAG] Không lấy được cover chunks: {e}")
        return []

# ──────────────────────────────────────────────────────────────
# QUERY RAG CHÍNH
# ──────────────────────────────────────────────────────────────

def query_rag(question: str, k: int = None) -> tuple:
    """
    Pipeline RAG:
    1. Phát hiện loại câu hỏi
    2. Lấy chunks phù hợp (semantic + cover page nếu cần)
    3. Gọi Ollama với prompt nghiêm ngặt
    """
    try:
        vs = get_vectorstore()
        query_type = _detect_query_type(question)

        if k is None:
            k = K_SUMMARY if query_type == "summary" else K_NORMAL

        print(f"[RAG] Loại: {query_type} | k={k}")

        # ── Bước 1: Lấy chunks theo loại câu hỏi ──
        if query_type == "inventory":
            # Lấy trang bìa từ TẤT CẢ tài liệu — đảm bảo không bỏ sót
            cover_all  = _get_all_docs_cover_chunks(vs)
            # Thêm semantic search để bổ sung nếu cần
            semantic   = vs.similarity_search(question, k=6)
            seen_keys  = set()
            docs       = []
            for doc in (cover_all + semantic):
                key = doc.page_content[:80]
                if key not in seen_keys:
                    seen_keys.add(key)
                    docs.append(doc)

        elif query_type == "cover":
            cover_docs = _get_cover_chunks(vs, k=6)
            semantic_docs = vs.similarity_search(question, k=k)
            seen_content = set()
            merged = []
            for doc in (cover_docs + semantic_docs):
                key = doc.page_content[:80]
                if key not in seen_content:
                    seen_content.add(key)
                    merged.append(doc)
            docs = merged[:k + 4]

        else:
            docs = vs.similarity_search(question, k=k)

        if not docs:
            return (
                "Không tìm thấy thông tin liên quan. "
                "Hãy kiểm tra tài liệu đã upload trong sidebar.",
                []
            )

        # ── Bước 2: Xây context ──
        context_parts = []
        for i, doc in enumerate(docs, 1):
            src  = doc.metadata.get("source", "?")
            page = doc.metadata.get("page", "")
            pg   = f" | Trang {int(page)+1}" if page != "" else ""
            context_parts.append(
                f"[Đoạn {i}{pg}]\n{doc.page_content}"
            )
        context = "\n\n---\n\n".join(context_parts)

        # ── Bước 3: Prompt theo loại câu hỏi ──
        if query_type == "inventory":
            instruction = (
                f"Câu hỏi: {question}\n\n"
                "Dựa trên các đoạn trích từ NHIỀU TÀI LIỆU KHÁC NHAU trong kho, "
                "hãy liệt kê đầy đủ TẤT CẢ tài liệu, gồm: tên đề tài, tên tác giả/sinh viên, "
                "công ty/đơn vị thực tập (nếu có). "
                "Mỗi tài liệu trình bày thành 1 mục riêng. "
                "SAO CHÉP NGUYÊN VĂN tên từ tài liệu, không được rút gọn hay đổi tên."
            )
        elif query_type == "summary":
            instruction = (
                f"Dựa trên {len(docs)} đoạn trích sau đây, "
                "hãy tóm tắt nội dung chính của tài liệu theo cấu trúc rõ ràng."
            )
        elif query_type == "cover":
            instruction = (
                f"Câu hỏi: {question}\n\n"
                "Hãy tìm CHÍNH XÁC thông tin được hỏi trong các đoạn trích. "
                "SAO CHÉP NGUYÊN VĂN từ tài liệu, không được thay đổi một ký tự nào."
            )
        else:
            instruction = (
                f"Câu hỏi: {question}\n\n"
                "Hãy trả lời dựa trên các đoạn trích. "
                "Trích dẫn chính xác các tên, số liệu từ tài liệu."
            )

        prompt = f"""Dưới đây là các đoạn trích từ tài liệu:

{context}

---
{instruction}

QUY TẮC:
- Chỉ dùng thông tin trong đoạn trích. KHÔNG thêm bất kỳ thông tin nào từ bên ngoài.
- Tên người, tổ chức, số liệu: PHẢI sao chép y nguyên từ văn bản.
- Nếu không có thông tin → trả lời: "Thông tin này không có trong tài liệu."

Trả lời (bằng tiếng Việt):"""

        system_msg = (
            "Bạn là trợ lý đọc hiểu tài liệu tiếng Việt cực kỳ chính xác. "
            "Bạn CHỈ được phép sử dụng thông tin trong đoạn trích được cung cấp. "
            "Với tên người, tên tổ chức, số liệu: bạn PHẢI sao chép y nguyên từng ký tự, "
            "không được tự sửa, thêm, bớt hay diễn giải lại bất kỳ điều gì."
        )

        answer = _call_ollama(prompt, system=system_msg)
        return answer, docs

    except urllib.error.URLError:
        return "Không kết nối được Ollama. Chạy `ollama serve`.", []
    except Exception as e:
        return f"Lỗi: {str(e)}", []

# ──────────────────────────────────────────────────────────────
# THỐNG KÊ & KIỂM TRA
# ──────────────────────────────────────────────────────────────

def get_vectorstore_stats() -> dict:
    try:
        data = get_vectorstore().get()
        return {"total_chunks": len(data.get("ids", []))}
    except Exception as e:
        return {"total_chunks": 0, "error": str(e)}


def check_ollama_connection() -> tuple:
    try:
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/tags",
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        models = data.get("models", [])
        names  = [m.get("name", m.get("model", "")) for m in models]
        found  = any(OLLAMA_MODEL in n for n in names)

        if found:
            return True, f"Ollama đang hoạt động · {OLLAMA_MODEL}"
        else:
            lst = ", ".join(names) if names else "chưa có model nào"
            return False, (
                f"Model **{OLLAMA_MODEL}** chưa được cài.\n\n"
                f"Models hiện có: `{lst}`\n\n"
                f"Chạy lệnh: `ollama pull {OLLAMA_MODEL}`"
            )
    except urllib.error.URLError:
        return False, "Ollama chưa khởi động. Chạy `ollama serve`."
    except Exception as e:
        return False, f"Lỗi: {str(e)}"
