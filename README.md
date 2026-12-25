# Hỏi đáp tài liệu tiếng Việt với RAG

![Python](https://img.shields.io/badge/Python-3.10–3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3-1C3C3C?logo=langchain&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-FF6F00)
![Ollama](https://img.shields.io/badge/Ollama-Gemma%204-000000?logo=ollama&logoColor=white)
![Chạy cục bộ](https://img.shields.io/badge/ch%E1%BA%A1y-100%25%20c%E1%BB%A5c%20b%E1%BB%99-2E7D32)

> **Trợ lý hỏi đáp tài liệu tiếng Việt, chạy hoàn toàn trên máy.** Tải lên PDF hoặc TXT, đặt câu hỏi bằng tiếng Việt, xem từng đoạn văn mà câu trả lời dựa vào, và cập nhật tài liệu ngay khi app đang chạy.

Đồ án môn Xử lý ngôn ngữ tự nhiên (NLP). Khi cập nhật một tài liệu dưới cùng mã (ID), các câu hỏi tiếp theo sẽ dùng ngay phiên bản mới, không cần khởi động lại app hay huấn luyện lại mô hình.

Không cần API key, không gọi lên cloud: embedding, chỉ mục vector và mô hình ngôn ngữ đều chạy trên máy của bạn.

[Bắt đầu nhanh](#bắt-đầu-nhanh) · [Chạy thử](#chạy-thử) · [Kiến trúc](#kiến-trúc) · [Cấu hình](#cấu-hình) · [Xử lý sự cố](#xử-lý-sự-cố) · [Giới hạn hiện tại](#giới-hạn-hiện-tại)

## Tính năng

- **Hỏi đáp dựa trên tài liệu** — nhúng (embed) câu hỏi, tìm các đoạn liên quan trong ChromaDB, rồi gửi câu hỏi cùng ngữ cảnh đó cho Gemma 4 qua Ollama.
- **Quản lý tài liệu trực tiếp** — thêm, thay thế và xoá tài liệu ngay ở sidebar Streamlit. Sidebar hiển thị danh sách tài liệu đã lập chỉ mục và số đoạn (chunk) của mỗi tài liệu.
- **Truy xuất theo loại câu hỏi** — tìm kiếm ngữ nghĩa cho câu hỏi thông thường, lấy nhiều đoạn hơn khi cần tóm tắt, và ưu tiên các trang đầu PDF khi hỏi về thông tin bìa hoặc tổng quan kho tài liệu.
- **Kiểm chứng được nguồn** — mở mục **Nguồn tham chiếu** dưới mỗi câu trả lời để xem tên file gốc và đoạn văn đã truy xuất. Đó chính là ngữ cảnh mô hình nhận được.
- **Suy luận và lưu trữ cục bộ** — embedding chạy trên CPU, Ollama phục vụ mô hình sinh văn bản tại máy, ChromaDB lưu chỉ mục xuống đĩa để dùng lại giữa các lần chạy.

## Bắt đầu nhanh

Cần Python 3.12 (3.10 và 3.11 cũng chạy được; LangChain được ghim ở bản 0.3 để tương thích) và Ollama bản mới. Lần cài đầu tiên cần internet để tải thư viện Python và mô hình, cùng vài GB dung lượng trống cho môi trường Python và mô hình Gemma. [Hướng dẫn cài Ollama](https://docs.ollama.com/quickstart) · [Mô hình Gemma 4 E4B](https://ollama.com/library/gemma4:e4b)

### 1. Tải mã nguồn

```sh
git clone https://github.com/Kaito1412Hung/vietnamese-document-rag.git
cd vietnamese-document-rag
```

### 2. Khởi động Ollama và tải mô hình

Trên Windows, app Ollama thường tự chạy server ở chế độ nền. Nếu server chưa chạy, mở một terminal khác, chạy `ollama serve` và để nguyên cửa sổ đó. [Ollama trên Windows](https://docs.ollama.com/windows) · [Tài liệu lệnh Ollama](https://docs.ollama.com/cli)

```sh
ollama pull gemma4:e4b
ollama ls
```

Kiểm tra `gemma4:e4b` có trong danh sách. App kết nối tới Ollama tại `http://localhost:11434`.

### 3. Cài thư viện và chạy Streamlit

Chạy các lệnh sau trong thư mục dự án (nơi có `app.py` và `requirements.txt`).

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS hoặc Linux**

```sh
python3.12 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m streamlit run app.py
```

Mở [app Streamlit trên máy](http://localhost:8501). Lần đầu sử dụng, mô hình embedding có thể phải tải từ Hugging Face trước khi danh sách tài liệu và khung chat sẵn sàng. Các giá trị mặc định nằm trong hằng số Python, xem phần [cấu hình](#cấu-hình) để thay đổi.

## Chạy thử

### Đặt câu hỏi và kiểm tra nguồn

1. Tải [tài liệu mẫu về NLP tiếng Việt](data/sample.txt) lên ở sidebar. Giữ mã gợi ý `sample` và bấm **Thêm vào**. Nếu `sample` đã có trong kho, bấm **Cập nhật**.
2. Hỏi một trong các câu dưới đây.
3. Mở **Nguồn tham chiếu** và tìm đoạn trích từ `sample.txt` làm căn cứ cho câu trả lời.

| Câu hỏi | Cần tìm gì trong tài liệu |
| --- | --- |
| `RAG hoạt động như thế nào?` | Đoạn mô tả việc truy xuất thông tin bên ngoài trước khi sinh câu trả lời. |
| `Cơ sở dữ liệu vector được dùng để làm gì trong RAG?` | Đoạn nói về việc biểu diễn văn bản thành vector để tìm kiếm ngữ nghĩa. |
| `Kể tên ba ứng dụng phổ biến của NLP.` | Ba ứng dụng trong đoạn “Các ứng dụng phổ biến của NLP”, chẳng hạn như phân tích cảm xúc, dịch máy và tóm tắt văn bản. |
| `Thủ đô của Iceland là gì?` | Tài liệu mẫu không có thông tin này. Khi kho chỉ có tài liệu mẫu, câu trả lời mong đợi là `Thông tin này không có trong tài liệu.` |

### Thử cập nhật tài liệu trực tiếp

1. Tạo file UTF-8 tên `lumen.txt` với nội dung `Mã phiên bản hiện tại của dự án Lumen là LUM-101.` Tải lên với mã `demo_lumen` và bấm **Thêm vào**.
2. Hỏi `Mã phiên bản hiện tại của dự án Lumen là gì?` và kiểm tra câu trả lời là `LUM-101`, có đoạn trích làm căn cứ.
3. Sửa `LUM-101` thành `LUM-202` trong file. Tải lên lại với cùng mã và bấm **Cập nhật**. Hỏi lại câu cũ và kiểm tra `LUM-202` xuất hiện ở cả câu trả lời lẫn đoạn trích.
4. Bấm **✕** cạnh `lumen.txt` để xoá. Hỏi lại lần nữa và kiểm tra câu trả lời mới không còn đoạn trích nào từ `lumen.txt`.

## Kiến trúc

```mermaid
flowchart LR
    Upload["Tải lên PDF hoặc TXT UTF-8"] --> Parse["Trích văn bản và chia đoạn"]
    Parse --> Embed["Embedding tài liệu bằng MiniLM"]
    Embed --> Store[("Chỉ mục ChromaDB lưu trên đĩa")]
    Question["Câu hỏi tiếng Việt"] --> Route["Phân loại theo từ khoá và embedding câu hỏi"]
    Route --> Store
    Store --> Context["Đoạn văn truy xuất và prompt"]
    Context --> Model["Gemma 4 qua Ollama cục bộ"]
    Model --> Chat["Câu trả lời và đoạn trích nguồn trên Streamlit"]
    Context --> Chat
```

### Nạp và cập nhật tài liệu

1. **Trích văn bản.** PDF được xử lý từng trang bằng `pdfplumber`; nếu `pdfplumber` không đọc được trang nào thì dùng `PyPDFLoader` của LangChain thay thế. File TXT được đọc theo mã hoá UTF-8.
2. **Chia đoạn và lập chỉ mục.** Bộ chia đệ quy theo ký tự nhắm tới đoạn dài 300 ký tự, chồng lấp 80 ký tự. Mô hình embedding chạy trên CPU tạo vector đã chuẩn hoá. ChromaDB lưu mỗi đoạn kèm mã tài liệu, tên file gốc, thời điểm lập chỉ mục, vị trí đoạn và số trang PDF (nếu có).
3. **Thay thế hoặc xoá theo mã.** Xoá là lọc các bản ghi ChromaDB theo `doc_id`. Cập nhật là xoá các đoạn của mã đó rồi lập chỉ mục file mới. Câu hỏi sau đó sẽ truy xuất từ chỉ mục đã cập nhật.

### Phân loại câu hỏi và sinh câu trả lời

Engine kiểm tra từ khoá trong câu hỏi theo thứ tự **tổng quan kho → tóm tắt → thông tin bìa → thông thường**. Loại được chọn quyết định cách truy xuất và chỉ dẫn trong prompt.

| Loại | Ví dụ | Cách truy xuất |
| --- | --- | --- |
| Hỏi đáp thông thường | `RAG hoạt động như thế nào?` | Lấy tối đa 10 đoạn theo độ tương đồng vector. |
| Tóm tắt | `Tóm tắt nội dung chính của tài liệu.` | Lấy tối đa 20 đoạn và yêu cầu mô hình tóm tắt có cấu trúc. |
| Thông tin bìa | `Tác giả của báo cáo là ai?` | Ưu tiên các đoạn từ hai trang PDF đầu tiên, bổ sung thêm kết quả tìm kiếm ngữ nghĩa. |
| Tổng quan kho | `Kho có những tài liệu nào?` | Gom tối đa ba đoạn trang đầu cho mỗi tài liệu phù hợp và thêm tối đa sáu kết quả ngữ nghĩa. Nếu chỉ mục không có đoạn trang đầu nào, lấy một đoạn cho mỗi mã tài liệu. |

Engine đánh nhãn các đoạn truy xuất, ghi số trang PDF khi có, rồi gọi endpoint `/api/chat` của Ollama. Prompt yêu cầu Gemma trả lời bằng tiếng Việt dựa trên các đoạn được cung cấp, giữ nguyên tên riêng và số liệu, và nói rõ khi tài liệu không có thông tin. Streamlit giữ lịch sử chat trong phiên làm việc, nhưng mỗi lần gọi mô hình chỉ dùng câu hỏi hiện tại và ngữ cảnh truy xuất cho câu đó.

## Cấu hình

Code hiện đọc các thiết lập sau từ `rag_engine.py` và `document_manager.py`. File `.env.example` chỉ để tham khảo, app không nạp file này khi chạy.

| Thiết lập | Mặc định | Nằm ở |
| --- | --- | --- |
| Mô hình sinh văn bản | `gemma4:e4b` | [rag_engine.py](rag_engine.py) |
| Địa chỉ Ollama | `http://localhost:11434` | [rag_engine.py](rag_engine.py) |
| Cửa sổ ngữ cảnh Ollama (`num_ctx`) | `4096` token | [rag_engine.py](rag_engine.py) |
| Mô hình embedding | `all-MiniLM-L6-v2` trên CPU | [rag_engine.py](rag_engine.py) |
| Thư mục và collection ChromaDB | `./chroma_db` và `rag_documents` | [rag_engine.py](rag_engine.py) |
| Số đoạn truy xuất | `10` cho hỏi đáp, `20` cho tóm tắt | [rag_engine.py](rag_engine.py) |
| Kích thước và độ chồng lấp đoạn | `300` và `80` ký tự | [document_manager.py](document_manager.py) |

Nếu đổi mô hình embedding, hãy dùng thư mục hoặc collection ChromaDB riêng và tải lại tài liệu, để vector đã lưu và vector câu hỏi được tạo từ cùng một mô hình.

## Cấu trúc thư mục

```text
rag_nlp_project/
├── app.py                  # Giao diện chat Streamlit, nút tải lên và đoạn trích nguồn
├── document_manager.py     # Trích văn bản, chia đoạn và quản lý tài liệu
├── rag_engine.py           # Embedding, phân loại câu hỏi, truy xuất và gọi Ollama
├── requirements.txt        # Thư viện Python
├── .env.example            # Tham khảo cấu hình (không được nạp khi chạy)
├── rag_project_guide.docx  # Báo cáo đồ án
├── data/
│   └── sample.txt          # Tài liệu tiếng Việt để chạy thử
└── chroma_db/              # Chỉ mục cục bộ, tự tạo khi chạy lần đầu (không đưa lên git)
```

Bản clone mới bắt đầu với kho trống. Hãy tải `data/sample.txt` (hoặc tài liệu của bạn) lên ở sidebar để tạo chỉ mục.

## Xử lý sự cố

| Hiện tượng | Cần kiểm tra |
| --- | --- |
| Ô nhập câu hỏi bị khoá | Chạy `ollama ls` và xác nhận server phản hồi và có `gemma4:e4b`. Bật Ollama hoặc tải mô hình nếu cần, rồi bấm **Tải lại trang** ở sidebar. |
| Lần chạy đầu rất chậm | App khởi tạo mô hình embedding khi mở chỉ mục lần đầu. Xem tiến độ tải trong terminal, và chờ Ollama nạp Gemma ở câu hỏi đầu tiên. |
| Tải lên mà không ra đoạn nào | Kiểm tra PDF có chữ chọn được (không phải ảnh scan), hoặc file TXT là UTF-8 và có nội dung. PDF chỉ chứa ảnh cần OCR trước khi tải lên. |
| Danh sách tài liệu khác đi sau khi khởi động lại | Luôn chạy Streamlit từ cùng thư mục dự án. `./chroma_db` là đường dẫn tương đối theo thư mục bạn khởi chạy app. |

## Giới hạn hiện tại

- **Chất lượng truy xuất.** Trang mô hình `all-MiniLM-L6-v2` ghi đây là mô hình tiếng Anh. Có thể đánh giá thêm chất lượng truy xuất tiếng Việt bằng cách so với một mô hình embedding đa ngôn ngữ trên bộ câu hỏi và đoạn văn có gán nhãn. [Trang mô hình embedding](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- **Độ bao phủ của câu trả lời và tóm tắt.** Chất lượng câu trả lời phụ thuộc vào các đoạn truy xuất được. Prompt tóm tắt và tổng quan kho chỉ dùng các đoạn trích nằm trong giới hạn ngữ cảnh của mô hình. Hãy kiểm tra nguồn với tên riêng, ngày tháng và số liệu cụ thể.
- **Cập nhật tài liệu.** Cập nhật là thao tác xoá rồi lập chỉ mục lại. Nếu lập chỉ mục file mới bị lỗi, các đoạn cũ có thể đã bị xoá.

## Tài liệu tham khảo

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (Lewis và cộng sự, 2020)](https://arxiv.org/abs/2005.11401)
- [Tài liệu dòng lệnh Streamlit](https://docs.streamlit.io/develop/api-reference/cli/run)
