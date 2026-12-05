"""
document_manager.py - Quản lý tài liệu động
Chunk nhỏ hơn + overlap lớn hơn để không mất thông tin ở ranh giới
"""

import os
from datetime import datetime
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document as LCDocument
from langchain.text_splitter import RecursiveCharacterTextSplitter
from rag_engine import get_vectorstore

# ──────────────────────────────────────────────────────────────
# CẤU HÌNH CHUNKING
# Chunk nhỏ hơn (300) + overlap lớn hơn (80) →
# bắt được thông tin ngắn ở trang bìa, không mất context ở ranh giới
# ──────────────────────────────────────────────────────────────
CHUNK_SIZE    = 300
CHUNK_OVERLAP = 80


def _load_pdf_pdfplumber(file_path: str) -> list:
    """
    Đọc PDF bằng pdfplumber — xử lý tiếng Việt tốt hơn PyPDFLoader,
    đặc biệt với các PDF dùng font nhúng không chuẩn Unicode.
    Trả về list LCDocument (mỗi item = 1 trang), hoặc [] nếu lỗi.
    """
    try:
        import pdfplumber
        docs = []
        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                text = page.extract_text(x_tolerance=2, y_tolerance=2)
                if text and text.strip():
                    docs.append(LCDocument(
                        page_content=text,
                        metadata={"page": page_num, "source": file_path}
                    ))
        print(f"[DocManager] pdfplumber: đọc {len(docs)} trang từ {file_path}")
        return docs
    except Exception as e:
        print(f"[DocManager] pdfplumber thất bại ({e}), dùng PyPDFLoader fallback")
        return []


# ──────────────────────────────────────────────────────────────
# THÊM TÀI LIỆU
# ──────────────────────────────────────────────────────────────

def add_document(file_path: str, doc_id: str, original_filename: str = None) -> int:
    """
    Load, chunk và lưu tài liệu vào ChromaDB.

    Args:
        file_path: Đường dẫn file (có thể là file tạm)
        doc_id: Mã định danh tài liệu
        original_filename: Tên file gốc của người dùng (để lưu metadata đúng)

    Returns:
        Số chunks đã lập chỉ mục
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Không tìm thấy file: {file_path}")

    ext = Path(file_path).suffix.lower()

    if ext == ".pdf":
        # Thử pdfplumber trước — đọc tiếng Việt tốt hơn PyPDFLoader
        pages = _load_pdf_pdfplumber(file_path)
        if not pages:
            # Fallback sang PyPDFLoader nếu pdfplumber thất bại
            try:
                pages = PyPDFLoader(file_path).load()
            except Exception as e:
                raise RuntimeError(f"Không đọc được PDF: {e}")
    elif ext == ".txt":
        try:
            pages = TextLoader(file_path, encoding="utf-8").load()
        except Exception as e:
            raise RuntimeError(f"Không đọc được TXT: {e}")
    else:
        raise ValueError(f"Định dạng '{ext}' chưa được hỗ trợ. Dùng .pdf hoặc .txt")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""]
    )
    chunks = splitter.split_documents(pages)

    if not chunks:
        return 0

    # Dùng tên file gốc, không dùng tên file tạm
    display_name = original_filename if original_filename else Path(file_path).name
    timestamp    = datetime.now().isoformat()

    for i, chunk in enumerate(chunks):
        chunk.metadata.update({
            "doc_id":       doc_id,
            "source":       display_name,
            "added_at":     timestamp,
            "chunk_index":  i,
            "total_chunks": len(chunks),
        })

    vs = get_vectorstore()
    vs.add_documents(chunks)
    try:
        vs.persist()
    except Exception:
        pass  # Một số phiên bản ChromaDB tự persist

    print(f"[DocManager] Đã thêm {len(chunks)} chunks — '{display_name}' (id: {doc_id})")
    return len(chunks)


# ──────────────────────────────────────────────────────────────
# XOÁ TÀI LIỆU
# ──────────────────────────────────────────────────────────────

def delete_document(doc_id: str) -> int:
    """Xoá toàn bộ chunks có doc_id này khỏi ChromaDB."""
    vs     = get_vectorstore()
    result = vs.get(where={"doc_id": doc_id})
    ids    = result.get("ids", [])

    if not ids:
        return 0

    vs.delete(ids=ids)
    try:
        vs.persist()
    except Exception:
        pass

    print(f"[DocManager] Đã xoá {len(ids)} chunks (doc_id: {doc_id})")
    return len(ids)


# ──────────────────────────────────────────────────────────────
# LIỆT KÊ TÀI LIỆU
# ──────────────────────────────────────────────────────────────

def list_documents() -> list:
    """Trả về danh sách tài liệu đang có trong kho."""
    vs       = get_vectorstore()
    all_data = vs.get(include=["metadatas"])
    metas    = all_data.get("metadatas", [])

    groups = {}
    for m in metas:
        if not m:
            continue
        did = m.get("doc_id", "unknown")
        if did not in groups:
            groups[did] = {
                "doc_id":      did,
                "source":      m.get("source", "?"),
                "added_at":    m.get("added_at", ""),
                "chunk_count": 0,
            }
        groups[did]["chunk_count"] += 1

    return sorted(groups.values(), key=lambda x: x["added_at"], reverse=True)


# ──────────────────────────────────────────────────────────────
# CẬP NHẬT TÀI LIỆU
# ──────────────────────────────────────────────────────────────

def update_document(file_path: str, doc_id: str, original_filename: str = None) -> dict:
    """Xoá bản cũ rồi thêm bản mới (Delete + Re-add)."""
    deleted = delete_document(doc_id)
    added   = add_document(file_path, doc_id, original_filename)
    return {"deleted_chunks": deleted, "added_chunks": added, "doc_id": doc_id}


# ──────────────────────────────────────────────────────────────
# KIỂM TRA DOC_ID TỒN TẠI
# ──────────────────────────────────────────────────────────────

def document_exists(doc_id: str) -> bool:
    vs     = get_vectorstore()
    result = vs.get(where={"doc_id": doc_id})
    return len(result.get("ids", [])) > 0
