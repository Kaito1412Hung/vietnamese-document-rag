"""
app.py - RAG Chatbot
"""

import os
import tempfile
import streamlit as st
from datetime import datetime

from rag_engine import query_rag, get_vectorstore_stats, check_ollama_connection, OLLAMA_MODEL
from document_manager import (
    add_document, delete_document,
    list_documents, update_document, document_exists
)

# ──────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG · Trợ lý Tri thức",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "messages" not in st.session_state:
    st.session_state.messages = []

# ──────────────────────────────────────────────────────────────
# CSS
# LƯU Ý: KHÔNG ẩn header/footer bằng visibility:hidden
#        vì sẽ ẩn luôn nút Rerun và sidebar toggle
# ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, sans-serif;
    -webkit-font-smoothing: antialiased;
}

/* Ẩn đúng phần tử — KHÔNG dùng header/footer */
#MainMenu { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }

/* Nền app */
.stApp { background: #ECEEF5; }

/* ══════════════════════
   SIDEBAR
══════════════════════ */
section[data-testid="stSidebar"] {
    background-color: #13141F !important;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1rem !important;
}

/* ── Nút thu gọn sidebar (mũi tên <<) ── */
[data-testid="stSidebarCollapseButton"] button {
    color: #ffffff !important;
    background: transparent !important;
    border: none !important;
}
[data-testid="stSidebarCollapseButton"] button span,
[data-testid="stSidebarCollapseButton"] button span span {
    color: #ffffff !important;
}
[data-testid="stSidebarCollapseButton"] button:hover {
    background: #252840 !important;
}

/* ── Toàn bộ text trong sidebar — trắng, to ── */
section[data-testid="stSidebar"] * {
    color: #ffffff !important;
    font-size: 0.95rem !important;
}

/* Label */
section[data-testid="stSidebar"] label {
    color: #ffffff !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
}

/* Caption & markdown text */
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] small {
    color: #ffffff !important;
    font-size: 0.92rem !important;
    line-height: 1.6 !important;
}

/* Tên file uploader (‣ filename · size) */
section[data-testid="stSidebar"] [data-testid="stFileUploaderFileName"],
section[data-testid="stSidebar"] [data-testid="stFileUploaderFileData"],
section[data-testid="stSidebar"] [data-testid="stFileUploader"] *,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] *,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] p,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] span {
    color: #ffffff !important;
    font-size: 0.92rem !important;
}

/* File chip — tên file sau khi chọn */
section[data-testid="stSidebar"] [data-testid="stFileChip"] {
    background: #252840 !important;
    border: 1px solid #3A3D5C !important;
    border-radius: 8px !important;
}
/* Tên file trong chip */
section[data-testid="stSidebar"] [data-testid="stFileChipName"] {
    color: #ffffff !important;
    font-size: 0.92rem !important;
    font-weight: 600 !important;
}
/* Dung lượng file (2.9MB) */
section[data-testid="stSidebar"] [data-testid="stFileChip"] > div > div > div:last-child,
section[data-testid="stSidebar"] [data-testid="stFileChip"] div[class*="e1dmul8p8"],
section[data-testid="stSidebar"] [data-testid="stFileChip"] div:not([data-testid]) {
    color: #C0C4DC !important;
    font-size: 0.85rem !important;
}
/* Icon file svg */
section[data-testid="stSidebar"] [data-testid="stFileChip"] svg {
    fill: #A29BFE !important;
    color: #A29BFE !important;
}
/* Nút X xoá file */
section[data-testid="stSidebar"] [data-testid="stFileChipDeleteBtn"] button svg {
    fill: #ffffff !important;
}
section[data-testid="stSidebar"] [data-testid="stFileChipDeleteBtn"] button {
    background: transparent !important;
    border: none !important;
}
/* Fallback — bắt tất cả text còn sót trong chip */
section[data-testid="stSidebar"] [data-testid="stFileChip"] * {
    color: #ffffff !important;
}

/* Text input */
section[data-testid="stSidebar"] input[type="text"] {
    background: #1C1E30 !important;
    border: 1px solid #3A3D5C !important;
    border-radius: 8px !important;
    color: #ffffff !important;
    font-size: 0.95rem !important;
}

/* File uploader vùng drop */
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: #1C1E30 !important;
    border: 1.5px dashed #3A3D5C !important;
    border-radius: 10px !important;
}

/* Nút sidebar — mặc định */
section[data-testid="stSidebar"] .stButton button {
    background: #1C1E30 !important;
    border: 1px solid #3A3D5C !important;
    color: #ffffff !important;
    border-radius: 8px !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
}
section[data-testid="stSidebar"] .stButton button:hover {
    background: #252840 !important;
    border-color: #6C5CE7 !important;
    color: #ffffff !important;
}

/* Nút sidebar — primary */
section[data-testid="stSidebar"] .stButton button[kind="primary"] {
    background: linear-gradient(135deg, #6C5CE7, #8B7CF8) !important;
    border: none !important;
    color: #fff !important;
    box-shadow: 0 3px 12px rgba(108,92,231,0.4) !important;
}
section[data-testid="stSidebar"] .stButton button[kind="primary"]:hover {
    background: linear-gradient(135deg, #5A4BD1, #7A6AE8) !important;
}

/* ── Brand header ── */
.sb-brand {
    display: flex; align-items: center; gap: 12px;
    padding: 16px 4px 16px 4px;
    border-bottom: 1px solid #1C1E2E;
    margin-bottom: 14px;
}
.sb-logo {
    width: 38px; height: 38px;
    background: linear-gradient(135deg, #6C5CE7, #A29BFE);
    border-radius: 11px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.1rem; color: #fff; flex-shrink: 0;
    box-shadow: 0 4px 12px rgba(108,92,231,0.4);
}
.sb-title  { font-size: 1.1rem; font-weight: 700; color: #ffffff !important; }
.sb-sub    { font-size: 0.78rem; color: #8890AA !important; text-transform: uppercase;
             letter-spacing: 0.06em; margin-top: 3px; }

/* ── Trạng thái Ollama ── */
.pill-on {
    display: flex; align-items: center; gap: 8px;
    background: #0D2018; border: 1px solid #174D30;
    border-radius: 9px; padding: 9px 12px; margin-bottom: 8px;
    font-size: 0.82rem; font-weight: 500; color: #2ECC71;
}
.pill-on-dot {
    width: 8px; height: 8px; background: #2ECC71; border-radius: 50%;
    box-shadow: 0 0 7px rgba(46,204,113,0.6); flex-shrink: 0;
    animation: blink 2s ease-in-out infinite;
}
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.3} }
.pill-off {
    display: flex; align-items: center; gap: 8px;
    background: #1F0D0D; border: 1px solid #4D1717;
    border-radius: 9px; padding: 9px 12px; margin-bottom: 8px;
    font-size: 0.82rem; font-weight: 500; color: #E74C3C;
}
.pill-off-dot {
    width: 8px; height: 8px; background: #E74C3C;
    border-radius: 50%; flex-shrink: 0;
}

/* ── Section heading ── */
.sb-sec {
    font-size: 0.82rem; font-weight: 700;
    letter-spacing: 0.08em; text-transform: uppercase;
    color: #ffffff !important; padding: 14px 0 8px 0;
    display: flex; align-items: center; gap: 7px;
}
.sb-ico { font-size: 1rem; color: #A29BFE !important; }

/* ── Divider sidebar ── */
.sb-hr { height: 1px; background: #1C1E2E; margin: 10px 0; }

/* ── Doc card ── */
.doc-card {
    background: #1C1E30; border: 1px solid #252840;
    border-radius: 10px; padding: 11px 13px; margin-bottom: 7px;
    transition: border-color 0.2s;
}
.doc-card:hover { border-color: #6C5CE7; }
.doc-name {
    font-size: 0.95rem; font-weight: 600; color: #ffffff !important;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.doc-meta { display: flex; gap: 6px; margin-top: 6px; }
.doc-chip {
    background: #252840; border-radius: 5px;
    padding: 3px 9px; font-size: 0.8rem;
    color: #ffffff !important; font-weight: 500;
}

/* ── Stat cards ── */
.stat-row { display: flex; gap: 8px; margin-top: 4px; }
.stat-box {
    flex: 1; background: #1C1E30; border: 1px solid #252840;
    border-radius: 10px; padding: 14px 10px; text-align: center;
    transition: border-color 0.2s;
}
.stat-box:hover { border-color: #6C5CE7; }
.stat-n {
    font-size: 2rem; font-weight: 700; line-height: 1;
    background: linear-gradient(135deg, #6C5CE7, #A29BFE);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.stat-l { font-size: 0.82rem; color: #ffffff !important; margin-top: 5px; }

/* ══════════════════════
   MAIN CHAT
══════════════════════ */
.chat-header {
    background: #fff; border-radius: 16px;
    padding: 20px 26px; margin-bottom: 18px;
    border: 1px solid #DDE0EE;
    display: flex; align-items: center; gap: 16px;
    box-shadow: 0 1px 6px rgba(0,0,0,0.05);
}
.chat-badge {
    width: 46px; height: 46px; flex-shrink: 0;
    background: linear-gradient(135deg, #6C5CE7, #A29BFE);
    border-radius: 13px;
    display: flex; align-items: center; justify-content: center;
    font-size: 1.4rem; color: #fff;
    box-shadow: 0 4px 14px rgba(108,92,231,0.35);
}
.chat-title {
    font-size: 1.5rem; font-weight: 700;
    color: #0D0E1C; letter-spacing: -0.01em;
}
.chat-sub { font-size: 0.91rem; color: #7478A0; margin-top: 3px; }

.warn-bar {
    background: #FFFCEB; border: 1px solid #FAE07A;
    border-left: 4px solid #F5A623; border-radius: 10px;
    padding: 12px 18px; font-size: 0.91rem; color: #7A4A0E;
    margin-bottom: 16px;
}

[data-testid="stChatMessage"] {
    background: #fff; border: 1px solid #E4E7F2;
    border-radius: 14px; padding: 15px 20px; margin-bottom: 10px;
    box-shadow: 0 1px 5px rgba(0,0,0,0.04);
}

p, .stMarkdown p {
    font-size: 0.97rem !important;
    line-height: 1.75 !important;
    color: #1A1C30 !important;
}

[data-testid="stChatInput"] textarea {
    font-size: 0.96rem !important; border-radius: 14px !important;
    background: #fff !important; border: 1.5px solid #DDE0EE !important;
    padding: 14px 18px !important;
}
[data-testid="stChatInput"] textarea:focus {
    border-color: #6C5CE7 !important;
    box-shadow: 0 0 0 3px rgba(108,92,231,0.1) !important;
}

.streamlit-expanderHeader {
    font-size: 0.84rem !important; font-weight: 600 !important;
    color: #6B7090 !important; background: #F6F7FC !important;
    border-radius: 8px !important;
}
[data-testid="stTextArea"] textarea {
    font-size: 0.84rem !important; background: #F6F7FC !important;
    border-color: #E4E7F2 !important; border-radius: 8px !important;
    color: #4A4E70 !important;
}

.src-lbl {
    display: flex; align-items: center; gap: 7px;
    font-size: 0.83rem; font-weight: 600;
    color: #3A3D58; padding: 5px 0 2px;
}
.src-dot {
    width: 7px; height: 7px; background: #6C5CE7;
    border-radius: 50%; flex-shrink: 0;
}

.stButton button {
    border-radius: 9px !important;
    font-size: 0.9rem !important;
    font-weight: 600 !important;
}

hr {
    border: none !important;
    border-top: 1px solid #DDE0EE !important;
    margin: 1.3rem 0 !important;
}
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-thumb { background: #C0C3D8; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────────────────────
# OLLAMA CHECK
# ──────────────────────────────────────────────────────────────
@st.cache_data(ttl=30)
def _check_ollama():
    return check_ollama_connection()

ollama_running, _ = _check_ollama()

# ──────────────────────────────────────────────────────────────
# SIDEBAR
# ──────────────────────────────────────────────────────────────
with st.sidebar:

    st.markdown("""
    <div class="sb-brand">
        <div class="sb-logo">◈</div>
        <div>
            <div class="sb-title">Kho Tri Thức</div>
            <div class="sb-sub">RAG · NLP Project</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Trạng thái Ollama
    if ollama_running:
        st.markdown("""
        <div class="pill-on">
            <div class="pill-on-dot"></div>
            Ollama đang hoạt động &nbsp;·&nbsp; {OLLAMA_MODEL}
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="pill-off">
            <div class="pill-off-dot"></div>
            Ollama chưa khởi động
        </div>""", unsafe_allow_html=True)
        st.caption("Mở terminal → chạy: `ollama serve`")

    # ── Thêm tài liệu ──
    st.markdown('<div class="sb-sec"><span class="sb-ico">⊕</span> Thêm tài liệu</div>',
                unsafe_allow_html=True)

    uploaded = st.file_uploader("Chọn file PDF hoặc TXT",
                                type=["pdf","txt"], key="uploader",
                                label_visibility="collapsed")
    if uploaded:
        doc_id = st.text_input(
            "Mã tài liệu",
            value=os.path.splitext(uploaded.name)[0].replace(" ","_"),
            placeholder="vd: bao_cao_nlp"
        )
        exists = False
        if doc_id:
            try: exists = document_exists(doc_id)
            except: pass
        if exists:
            st.markdown('<p style="color:#FFA07A;font-size:0.9rem;margin:4px 0">⚑ Mã đã tồn tại — dùng Cập nhật.</p>', unsafe_allow_html=True)

        ca, cu = st.columns(2)
        with ca:
            add_btn = st.button("⊕  Thêm vào", use_container_width=True,
                                disabled=exists, type="primary", key="b_add")
        with cu:
            upd_btn = st.button("↺  Cập nhật", use_container_width=True,
                                disabled=not exists, key="b_upd")

        def _save_tmp(f):
            t = tempfile.NamedTemporaryFile(
                delete=False, suffix=os.path.splitext(f.name)[1])
            t.write(f.getvalue()); t.close(); return t.name

        if add_btn and doc_id:
            p = _save_tmp(uploaded)
            try:
                with st.spinner("Đang xử lý..."):
                    n = add_document(p, doc_id, original_filename=uploaded.name)
                st.success(f"Đã thêm — {n} đoạn lập chỉ mục")
                st.rerun()
            except Exception as e: st.error(str(e))
            finally:
                if os.path.exists(p): os.unlink(p)

        if upd_btn and doc_id:
            p = _save_tmp(uploaded)
            try:
                with st.spinner("Đang cập nhật..."):
                    r = update_document(p, doc_id, original_filename=uploaded.name)
                st.success(f"Cập nhật xong — {r['added_chunks']} đoạn mới")
                st.rerun()
            except Exception as e: st.error(str(e))
            finally:
                if os.path.exists(p): os.unlink(p)

    # ── Danh sách tài liệu ──
    st.markdown('<div class="sb-hr"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-sec"><span class="sb-ico">◧</span> Tài liệu trong kho</div>',
                unsafe_allow_html=True)

    try:
        docs = list_documents()
        if not docs:
            st.caption("Chưa có tài liệu nào. Hãy tải file lên.")
        else:
            for doc in docs:
                try: dt = datetime.fromisoformat(doc['added_at']).strftime("%d/%m/%Y")
                except: dt = "—"
                ci, cd = st.columns([5,1])
                with ci:
                    st.markdown(f"""
                    <div class="doc-card">
                        <div class="doc-name">{doc['source']}</div>
                        <div class="doc-meta">
                            <span class="doc-chip">{doc['chunk_count']} đoạn</span>
                            <span class="doc-chip">{dt}</span>
                        </div>
                    </div>""", unsafe_allow_html=True)
                with cd:
                    st.write(""); st.write("")
                    if st.button("✕", key=f"del_{doc['doc_id']}", help="Xoá"):
                        try: delete_document(doc['doc_id']); st.rerun()
                        except Exception as e: st.error(str(e))
    except Exception as e:
        st.error(str(e))

    # ── Thống kê ──
    st.markdown('<div class="sb-hr"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-sec"><span class="sb-ico">◫</span> Thống kê</div>',
                unsafe_allow_html=True)
    try:
        stats = get_vectorstore_stats()
        docs2 = list_documents()
        st.markdown(f"""
        <div class="stat-row">
            <div class="stat-box">
                <div class="stat-n">{stats.get("total_chunks",0)}</div>
                <div class="stat-l">Đoạn<br>lập chỉ mục</div>
            </div>
            <div class="stat-box">
                <div class="stat-n">{len(docs2)}</div>
                <div class="stat-l">Tài liệu<br>trong kho</div>
            </div>
        </div>""", unsafe_allow_html=True)
    except Exception as e:
        st.error(str(e))

    st.markdown('<div class="sb-hr"></div>', unsafe_allow_html=True)

    # ── Nút Tải lại trang ──
    if st.button("↺  Tải lại trang", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


# ──────────────────────────────────────────────────────────────
# MAIN — CHAT
# ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="chat-header">
    <div class="chat-badge">◫</div>
    <div>
        <div class="chat-title">Trợ lý Tri thức</div>
        <div class="chat-sub">
            Đặt câu hỏi về tài liệu đã tải lên —
            hệ thống tìm kiếm ngữ nghĩa và trả lời dựa trên nội dung thực.
        </div>
    </div>
</div>""", unsafe_allow_html=True)

if not ollama_running:
    st.markdown("""
    <div class="warn-bar">
        ⚑ &nbsp; Ollama chưa khởi động — chat chưa khả dụng.
        Chạy <code>ollama serve</code> rồi nhấn <b>Tải lại trang</b> ở sidebar.
    </div>""", unsafe_allow_html=True)

# Lịch sử hội thoại
for msg_idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander(f"Nguồn tham chiếu · {len(msg['sources'])} đoạn văn"):
                for i, s in enumerate(msg["sources"], 1):
                    st.markdown(
                        f'<div class="src-lbl"><div class="src-dot"></div>'
                        f'{i}. {s.get("source","—")}</div>',
                        unsafe_allow_html=True)
                    st.text_area("", value=s.get("content",""), height=88,
                                 disabled=True, label_visibility="collapsed",
                                 key=f"hs_{msg_idx}_{i}")
                    if i < len(msg["sources"]): st.divider()

# Chat input
question = st.chat_input("Nhập câu hỏi về tài liệu của bạn...",
                          disabled=not ollama_running)
if question:
    st.session_state.messages.append({"role":"user","content":question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Đang tìm kiếm trong kho tri thức..."):
            answer, source_docs = query_rag(question)
        st.markdown(answer)
        if source_docs:
            new_msg_idx = len(st.session_state.messages)
            with st.expander(f"Nguồn tham chiếu · {len(source_docs)} đoạn văn"):
                for i, doc in enumerate(source_docs, 1):
                    st.markdown(
                        f'<div class="src-lbl"><div class="src-dot"></div>'
                        f'{i}. {doc.metadata.get("source","—")}</div>',
                        unsafe_allow_html=True)
                    st.text_area("", value=doc.page_content, height=88,
                                 disabled=True, label_visibility="collapsed",
                                 key=f"ns_{new_msg_idx}_{i}")
                    if i < len(source_docs): st.divider()

    st.session_state.messages.append({
        "role": "assistant", "content": answer,
        "sources": [{"source": d.metadata.get("source","—"),
                     "doc_id": d.metadata.get("doc_id",""),
                     "content": d.page_content} for d in source_docs]
    })

# Xoá lịch sử
if st.session_state.messages:
    st.markdown("<hr>", unsafe_allow_html=True)
    _, c2, _ = st.columns([3.5, 1.5, 3.5])
    with c2:
        if st.button("Xoá hội thoại", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
