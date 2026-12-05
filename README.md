# Vietnamese Document Q&A with RAG

![Python](https://img.shields.io/badge/Python-3.10–3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3-1C3C3C?logo=langchain&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-FF6F00)
![Ollama](https://img.shields.io/badge/Ollama-Gemma%204-000000?logo=ollama&logoColor=white)
![Runs locally](https://img.shields.io/badge/runs-100%25%20local-2E7D32)

> **Hỏi đáp tài liệu tiếng Việt bằng RAG, chạy hoàn toàn trên máy.** Tải lên PDF hoặc TXT, đặt câu hỏi bằng tiếng Việt, xem từng đoạn văn mà câu trả lời dựa vào, và cập nhật tài liệu ngay khi app đang chạy.

A local Vietnamese document assistant built for an NLP course. Upload PDF or TXT files, ask questions in Vietnamese, and inspect the passages retrieved for each answer. Update a document under the same ID to make the new version available to subsequent queries without restarting the app or retraining the model.

No API keys and no cloud calls: embeddings, the vector index, and the language model all run on your machine.

[Quick start](#quick-start) · [Try the demo](#try-the-demo) · [Architecture](#architecture) · [Configuration](#configuration) · [Troubleshooting](#troubleshooting) · [Current scope](#current-scope)

## What the app does

- **Document-grounded Q&A** — embeds the question, retrieves relevant passages from ChromaDB, and sends the question and retrieved context to Gemma 4 via Ollama.
- **Live document management** — add, replace, and remove documents from the Streamlit sidebar. The sidebar shows the indexed documents and chunk counts.
- **Retrieval tuned to the question** — use semantic search for general questions, a larger retrieval set for summaries, and early PDF pages for cover details and collection overviews.
- **Inspectable evidence** — expand **Nguồn tham chiếu** under an answer to see the original filenames and retrieved text. The passages show what the model received as context.
- **Local inference and storage** — embeddings run on the CPU, Ollama serves the generation model locally, and ChromaDB stores the index on disk between runs.

## Quick start

Use Python 3.12 (3.10 and 3.11 also work; LangChain is pinned to the 0.3 line for compatibility) and a current Ollama installation. The first setup needs internet access for Python packages and model downloads, plus disk space for the Python environment and the multi-gigabyte Gemma model. [Ollama installation guide](https://docs.ollama.com/quickstart) · [Gemma 4 E4B model](https://ollama.com/library/gemma4:e4b)

### 1. Get the code

```sh
git clone https://github.com/Kaito1412Hung/vietnamese-document-rag.git
cd vietnamese-document-rag
```

### 2. Start Ollama and download the model

On Windows, the Ollama desktop app normally starts the local server in the background. If the server is stopped, run `ollama serve` in a separate terminal and leave it open. [Ollama on Windows](https://docs.ollama.com/windows) · [Ollama CLI reference](https://docs.ollama.com/cli)

```sh
ollama pull gemma4:e4b
ollama ls
```

Check that `gemma4:e4b` appears in the list. The app connects to Ollama at `http://localhost:11434`.

### 3. Install dependencies and launch Streamlit

Run these commands from the project directory, where `app.py` and `requirements.txt` are located.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS or Linux**

```sh
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m streamlit run app.py
```

Open [the local Streamlit app](http://localhost:8501). On first use, the embedding model may download from Hugging Face before the document list or chat is ready. The app reads its defaults from Python constants. See [configuration](#configuration) to change them.

## Try the demo

### Ask a question and check the source

1. Upload the [included Vietnamese NLP sample](data/sample.txt) in the sidebar. Keep the suggested ID `sample` and click **Thêm vào**. If `sample` is already indexed, click **Cập nhật**.
2. Ask one of the questions below.
3. Expand **Nguồn tham chiếu** and find the excerpt from `sample.txt` that supports the answer.

| Question to ask | What to look for in the document |
| --- | --- |
| `RAG hoạt động như thế nào?` | The passage that describes retrieving external information before generating a response. |
| `Cơ sở dữ liệu vector được dùng để làm gì trong RAG?` | The passage about representing text as vectors for semantic search. |
| `Thủ đô của Iceland là gì?` | The sample has no supporting passage. With only the sample indexed, the intended answer is `Thông tin này không có trong tài liệu.` |

### Demonstrate a live update

1. Create a UTF-8 file called `lumen.txt` with the sentence `Mã phiên bản hiện tại của dự án Lumen là LUM-101.` Upload it with the ID `demo_lumen` and click **Thêm vào**.
2. Ask `Mã phiên bản hiện tại của dự án Lumen là gì?` and check that the answer reports `LUM-101` and a retrieved excerpt supports it.
3. Change `LUM-101` to `LUM-202` in the file. Upload it with the same ID and click **Cập nhật**. Ask the same question again and check for `LUM-202` in both the answer and the retrieved excerpt.
4. Click **✕** next to `lumen.txt` to remove it. Ask the question again and verify that new responses exclude excerpts from `lumen.txt`.

## Architecture

```mermaid
flowchart LR
    Upload["PDF or UTF-8 TXT upload"] --> Parse["Extract text and split into chunks"]
    Parse --> Embed["MiniLM document embeddings"]
    Embed --> Store[("Persistent ChromaDB index")]
    Question["Vietnamese question"] --> Route["Keyword routing and query embedding"]
    Route --> Store
    Store --> Context["Retrieved passages and prompt"]
    Context --> Model["Gemma 4 via local Ollama"]
    Model --> Chat["Streamlit answer and source excerpts"]
    Context --> Chat
```

### Ingestion and document updates

1. **Extract text.** PDFs are processed page by page with `pdfplumber`, with LangChain's `PyPDFLoader` as a fallback when `pdfplumber` returns no readable pages. TXT files are read as UTF-8.
2. **Chunk and index.** A recursive character splitter targets 300 characters with an 80-character overlap. The CPU embedding model produces normalized vectors. ChromaDB stores the chunks with their document ID, original filename, indexing timestamp, chunk position, and PDF page number where available.
3. **Replace or remove by ID.** Deletion filters ChromaDB records by `doc_id`. Updating deletes the chunks under that ID and then indexes the replacement file. New questions retrieve from the updated index.

### Query routing and generation

The engine checks query keywords in the order **inventory → summary → cover → general**. The selected route controls retrieval and the prompt instructions.

| Route | Example query | Retrieval behavior |
| --- | --- | --- |
| General Q&A | `RAG hoạt động như thế nào?` | Retrieves up to 10 passages by vector similarity. |
| Summary | `Tóm tắt nội dung chính của tài liệu.` | Retrieves up to 20 passages and asks the model for a structured summary. |
| Cover details | `Tác giả của báo cáo là ai?` | Gives priority to chunks from the first two PDF pages and supplements them with semantic results. |
| Collection overview | `Kho có những tài liệu nào?` | Gathers up to three early-page chunks per matching document and adds up to six semantic matches. If the index has no early-page chunks, it falls back to one chunk per document ID. |

The engine labels the retrieved passages, adds PDF page numbers when available, and calls Ollama's `/api/chat` endpoint. The prompt asks Gemma to answer in Vietnamese from the supplied passages, preserve names and figures as written, and acknowledge missing evidence. Streamlit keeps chat turns visible for the session. Each model request uses the current question and its retrieved context.

## Configuration

The current code reads these settings from `rag_engine.py` and `document_manager.py`. `.env.example` is a reference file. The app does not load it at runtime.

| Setting | Default | Source |
| --- | --- | --- |
| Generation model | `gemma4:e4b` | [rag_engine.py](rag_engine.py) |
| Ollama base URL | `http://localhost:11434` | [rag_engine.py](rag_engine.py) |
| Ollama context setting (`num_ctx`) | `4096` tokens | [rag_engine.py](rag_engine.py) |
| Embedding model | `all-MiniLM-L6-v2` on CPU | [rag_engine.py](rag_engine.py) |
| ChromaDB directory and collection | `./chroma_db` and `rag_documents` | [rag_engine.py](rag_engine.py) |
| Retrieval depth | `10` for general Q&A, `20` for summaries | [rag_engine.py](rag_engine.py) |
| Chunk size and overlap | `300` and `80` characters | [document_manager.py](document_manager.py) |

If you change the embedding model, use a separate ChromaDB directory or collection and re-upload the documents so that stored and query vectors come from the same model.

## Project layout

```text
rag_nlp_project/
├── app.py               # Streamlit chat, upload controls, and source excerpts
├── document_manager.py  # Text extraction, chunking, and document management
├── rag_engine.py        # Embeddings, query routing, retrieval, and Ollama requests
├── requirements.txt     # Python dependencies
├── .env.example         # Configuration reference (not loaded at runtime)
├── rag_project_guide.docx  # Project write-up for the course
├── data/
│   └── sample.txt       # Vietnamese demo document
└── chroma_db/           # Local index, created on first run (not tracked in git)
```

A fresh clone starts with an empty index. Upload `data/sample.txt` (or your own files) from the sidebar to build it.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Chat input is disabled | Run `ollama ls` and confirm that the server responds and lists `gemma4:e4b`. Start Ollama or pull the model as needed, then click **Tải lại trang** in the sidebar. |
| The first run is slow | The app initializes the embedding model when it first opens the index. Check the terminal for download progress and allow time for Ollama to load Gemma on its first request. |
| An upload produces zero chunks | Check that text is selectable in the PDF or that the TXT file is UTF-8 and contains text. Image-only PDFs need OCR before upload. |
| The document list looks different after restarting | Launch Streamlit from the same project directory each time. `./chroma_db` is relative to the directory from which the app is started. |

## Current scope

- **Retrieval quality.** The embedding model card labels `all-MiniLM-L6-v2` as English. Vietnamese retrieval quality is a candidate for evaluation against a multilingual embedding model using a labeled set of questions and passages. [Embedding model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- **Answer and summary coverage.** Answer quality depends on the retrieved passages. Summary and inventory prompts use the retrieved excerpts within the model's context budget. Inspect the sources for exact names, dates, and figures.
- **Updates.** Replacement is a delete-then-index operation. If indexing the new file fails, the previous chunks may already have been removed.

## References

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401)
- [Streamlit command-line documentation](https://docs.streamlit.io/develop/api-reference/cli/run)

