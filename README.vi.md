# [Personal-AI-Companion](https://github.com/Thon-g/Personal-AI-Companion)

[English](README.md) | **Tiếng Việt**

Nền tảng **3D AI Companion** hoạt động theo trạng thái hội thoại, kết hợp FastAPI, LangGraph, mô hình đánh giá cảm xúc **Laya**, bộ nhớ dài hạn & RAG trên **pgvector**, công cụ **Model Context Protocol (MCP)**, giao tiếp giọng nói thời gian thực qua **WebRTC**, và giao diện **React + Three.js VRM** tối giản, responsive đa thiết bị sẵn sàng đóng gói **Tauri v2**.

---

## Video Demo

[![Xem trước Personal-AI-Companion Demo](assets/demo-preview.gif)](assets/demo.mp4)

> Bấm vào ảnh xem trước phía trên hoặc mở [`assets/demo.mp4`](assets/demo.mp4) (`720p`, `~8.1 MB`, có âm thanh) để xem toàn bộ video demo dài 61 giây.  
> *Mẹo: Khi chỉnh sửa trên trình duyệt GitHub, bạn có thể kéo-thả trực tiếp [`assets/demo.mp4`](assets/demo.mp4) vào trình soạn thảo Markdown để hiển thị trình phát video inline.*

---

## Công nghệ & Thư viện sử dụng

| Lớp hệ thống | Công nghệ | Chi tiết |
|---|---|---|
| **Backend Runtime** | Python 3.12, FastAPI, Uvicorn | Async REST API, SSE streaming, cấu hình qua Pydantic |
| **Điều phối Agent** | LangGraph, LangChain Core | Luồng xử lý nhiều bước có lưu trạng thái và vòng gọi công cụ |
| **Nhà cung cấp LLM** | Ollama, Google Gemini | Chuyển đổi model linh hoạt (ví dụ: `qwen3-4b-instruct-2507`, `gemini-2.5-flash`) |
| **Đánh giá cảm xúc** | Laya (`laya>=0.4.31`), PyTorch, Transformers | Phân loại nhanh cảm xúc, thái độ, mục tiêu, ý định và chọn lọc công cụ |
| **Database & Vector Store** | PostgreSQL 16 + `pgvector`, `asyncpg` | Lưu lịch sử hội thoại, checkpoint, ký ức dài hạn và vector tài liệu RAG |
| **Embeddings & RAG** | Ollama Embeddings (`nomic-embed-text`), `pypdf` | Tìm kiếm ngữ nghĩa vector 768 chiều cho tài liệu `.pdf`, `.txt`, `.md` |
| **Tích hợp công cụ** | Model Context Protocol (`mcp`) | Tool tích hợp sẵn (giờ, tính toán, tìm tài liệu, web) + MCP server bên ngoài |
| **Voice thời gian thực** | WebRTC (`aiortc`), Silero VAD, `soxr` | Audio song công, khử vọng và hỗ trợ ngắt lời tự nhiên |
| **Giọng nói (STT & TTS)** | `Qwen3-ASR` / `faster-whisper`, `VieNeu-TTS` / `edge-tts` | Nhận dạng tiếng nói streaming và tổng hợp giọng nói tiếng Việt/đa ngôn ngữ |
| **Giao diện 3D** | React 19, TypeScript, Vite, Three.js, `@pixiv/three-vrm` | Hiển thị VRM avatar, animation `.fbx`/`.vrma`, biểu cảm khuôn mặt và lip-sync |
| **Đóng gói Desktop** | Tauri v2 (`@tauri-apps/cli`) | Ứng dụng desktop WebView hỗ trợ resize cửa sổ trên nhiều độ phân giải |
| **Kiểm thử & CI** | Python `unittest`, GitHub Actions | Tự động chạy kiểm thử backend và build kiểm tra TypeScript/Vite frontend |

---

## Kiến trúc hệ thống

Backend được xây dựng theo **Clean Architecture** (tách biệt tầng API, logic xử lý và kết nối hạ tầng), còn Frontend tách rõ phần dựng hình 3D, WebRTC voice và giao diện người dùng:

```
Personal-AI-Companion/
├── assets/                   <- Video demo và ảnh GIF xem trước
├── backend/
│   ├── src/
│   │   ├── presentation/     <- API endpoint (REST/SSE/WebRTC) và schema dữ liệu
│   │   ├── core/             <- Interface trừu tượng, policy cảm xúc/thiện cảm và use case
│   │   ├── domain/           <- Mô hình dữ liệu cốt lõi (cảm xúc, thái độ, phiên chat, voice)
│   │   ├── agent/            <- Đồ thị LangGraph, các bước xử lý và prompt nhân vật
│   │   ├── infrastructure/   <- Kết nối ngoài (Postgres, pgvector, Laya, LLM, MCP, WebRTC/STT/TTS)
│   │   ├── di/               <- Khởi tạo và tiêm phụ thuộc (DI container)
│   │   └── config/           <- Cấu hình biến môi trường
│   └── tests/                <- Bộ kiểm thử tự động backend
├── desktop/
│   ├── src/
│   │   ├── api/              <- Client giao tiếp HTTP và SSE với backend
│   │   ├── avatar/           <- Dựng cảnh 3D Three.js, animation, nháy mắt, nhìn theo camera và biểu cảm
│   │   ├── voice/            <- Kết nối WebRTC và đồng bộ khẩu hình miệng theo âm thanh
│   │   └── components/       <- Các màn hình chính (Chat, Character, Knowledge, Tools, Settings)
│   ├── public/               <- File model .vrm và thư mục animation 3D
│   └── src-tauri/            <- Cấu hình ứng dụng desktop Tauri v2
└── docker-compose.yml        <- Dịch vụ PostgreSQL 16 tích hợp pgvector
```

### Các nguyên tắc kiến trúc

1. **Tách biệt rõ từng tầng:** Nghiệp vụ cốt lõi chỉ phụ thuộc vào interface trừu tượng, giúp thay đổi LLM, database, STT/TTS hay MCP server dễ dàng mà không ảnh hưởng luồng chính.
2. **Tách riêng Cảm xúc và Thái độ:** Cảm xúc cá nhân của người dùng (buồn, vui, bực mình) được tách khỏi thái độ đối xử với AI (khen, góp ý, xúc phạm), tránh trừ điểm thiện cảm oan khi người dùng than vãn lỗi code hay chuyện bên ngoài.
3. **Nạp tài nguyên động từ thư mục:** Animation 3D và mẫu giọng tham chiếu TTS được tự động quét từ thư mục thay vì khai báo cứng trong code.
4. **Đồng bộ chung qua mọi chế độ chat:** Nhắn tin văn bản và trò chuyện giọng nói thời gian thực dùng chung lịch sử hội thoại, ký ức dài hạn, điểm thiện cảm và phản ứng 3D.

---

## Tổng quan API & Endpoints

Toàn bộ API chạy mặc định tại **`http://localhost:8000`** (Vite dev server cổng `1420` tự động proxy `/api` và `/health`).

### 1. Companion Agent (`/api/agent`, `/health`)
| Phương thức | Endpoint | Mô tả |
|---|---|---|
| `GET` | `/health` | Kiểm tra trạng thái sống của backend |
| `POST` | `/api/agent/chat` | Chạy một lượt hội thoại đồng bộ, trả về câu trả lời, mood, điểm thiện cảm và animation |
| `POST` | `/api/agent/stream` | Stream nội dung trả lời, cập nhật cảm xúc, trạng thái tool và animation qua SSE |
| `DELETE` | `/api/agent/threads/{thread_id}` | Xóa trạng thái hội thoại và ký ức của một thread |
| `GET` | `/api/agent/tools` | Xem trạng thái kết nối các MCP server và danh sách tool khả dụng |
| `GET` | `/api/agent/config` | Lấy danh sách provider, animation hiện có và cấu hình thiện cảm |
| `GET` | `/api/agent/animations/file/{asset_path:path}` | Tải file animation `.fbx`/`.vrma` an toàn |

### 2. Chat & Phiên hội thoại (`/api/chat`)
| Phương thức | Endpoint | Mô tả |
|---|---|---|
| `POST` | `/api/chat/generate` | Gọi LLM trực tiếp không qua luồng memory & judge |
| `POST` | `/api/chat/stream` | Stream văn bản thuần trực tiếp từ LLM |
| `GET` | `/api/chat/status` | Kiểm tra provider và model chat đang cấu hình |
| `GET` | `/api/chat/sessions` | Lấy danh sách các phiên trò chuyện đã lưu |
| `POST` | `/api/chat/sessions` | Tạo phiên trò chuyện mới |
| `POST` | `/api/chat/sessions/migrate` | Chuyển các tin nhắn tạm của khách vào phiên lưu trữ |
| `PATCH` | `/api/chat/sessions/{session_id}` | Đổi tên hoặc cập nhật trạng thái phiên |
| `GET` | `/api/chat/sessions/{session_id}/messages` | Lấy lịch sử tin nhắn phân trang kèm metadata |
| `DELETE` | `/api/chat/sessions/{session_id}` | Xóa phiên chat cùng dữ liệu hội thoại và ký ức liên quan |

### 3. Cơ sở tri thức / RAG (`/api/knowledge`)
| Phương thức | Endpoint | Mô tả |
|---|---|---|
| `POST` | `/api/knowledge/upload` | Tải lên file `.pdf`, `.txt`, `.md` để tách đoạn, tạo vector và lưu chỉ mục |
| `GET` | `/api/knowledge/` | Liệt kê các tài liệu đã nạp |
| `GET` | `/api/knowledge/search` | Tìm kiếm các đoạn tài liệu liên quan theo ngữ nghĩa |
| `DELETE` | `/api/knowledge/{document_id}` | Xóa tài liệu và các đoạn vector liên quan |

### 4. Voice thời gian thực (`/api/voice`)
| Phương thức | Endpoint | Mô tả |
|---|---|---|
| `GET` | `/api/voice/status` | Kiểm tra cấu hình Voice, STT/TTS và số phiên đang kết nối |
| `GET` | `/api/voice/references` | Liệt kê danh sách mẫu giọng clone tham chiếu |
| `POST` | `/api/voice/offer` | Thiết lập kết nối WebRTC audio + DataChannel qua SDP offer/answer |
| `DELETE` | `/api/voice/sessions/{session_id}` | Đóng một phiên WebRTC Voice |

---

## Luồng xử lý chính

### 1. Luồng xử lý mỗi lượt trò chuyện
Mỗi tin nhắn đi qua 4 bước liên tiếp:
1. **Nhớ lại ngữ cảnh:** Tìm kiếm các ký ức hội thoại trước đó và đoạn tài liệu RAG liên quan đến câu hỏi.
2. **Đánh giá cảm xúc & thái độ:** Phân tích cảm xúc người dùng, thái độ hướng tới AI, ý định và độ tin cậy để cập nhật tâm trạng, thiện cảm, biểu cảm khuôn mặt và animation.
3. **Sinh phản hồi & Gọi công cụ:** Gửi ngữ cảnh, nhân cách và danh sách MCP tool đã lọc cho LLM xử lý; tự động gọi lặp tool nếu cần tra cứu dữ liệu thực tế hoặc tài liệu.
4. **Tóm tắt ký ức:** Khi lịch sử trò chuyện dài vượt ngưỡng, các tin nhắn cũ được tóm tắt lưu vào bộ nhớ dài hạn để giữ tốc độ phản hồi ổn định.

### 2. Cơ chế Cảm xúc, Tâm trạng & Thiện cảm
Thay vì gom tất cả vào một điểm cảm tính duy nhất, hệ thống chia làm hai hướng xử lý:

```
Tin nhắn người dùng -> Laya Judge
  ├── Nhánh Cảm xúc ──> Tâm trạng nhân vật ──> Biểu cảm khuôn mặt & Animation 3D
  └── Nhánh Thái độ ──> Cổng kiểm tra & Streak ──> Điểm thiện cảm & Giọng điệu trả lời
```

- **Không trừ điểm oan:** Khi người dùng than mệt vì bug, công việc hay góp ý chuyên môn, hệ thống không trừ thiện cảm mà chuyển sang tâm trạng đồng cảm, hỗ trợ.
- **Cổng kiểm tra 2 lớp:** Điểm thiện cảm chỉ thay đổi khi thái độ hướng trực tiếp vào AI với độ tin cậy cao (`>= 0.80`), mức tăng/giảm nhẹ (`+1/+2` khi thân thiện/khen, `-1/-2` khi thô lỗ/công kích).
- **Chống khuếch đại lỗi:** Các lượt độ tin cậy thấp, trung tính hoặc góp ý không tăng chuỗi phạt; chuỗi tiêu cực tự giảm dần khi hội thoại quay lại trạng thái bình thường.
- **Tách trình diễn 3D khỏi điểm thiện cảm:** Biểu cảm khuôn mặt và animation bám theo tâm trạng thực tế của câu chuyện (không bị khóa bởi điểm quan hệ thấp), kèm ngưỡng cường độ và thời gian nghỉ giữa các động tác để cử động tự nhiên.

### 3. Chọn lọc MCP Tool động
- Hỗ trợ sẵn bộ công cụ cơ bản (xem giờ, tính toán, tìm tài liệu nội bộ, tìm kiếm và đọc trang web) cùng khả năng gắn thêm MCP server bên ngoài qua cấu hình JSON.
- Trước khi gọi LLM chính, bộ định tuyến kiểm tra nhanh xem câu hỏi có cần tool không và chỉ nạp các tool phù hợp nhất cho lượt đó.

### 4. Luồng Voice thời gian thực & Lip-Sync 3D
1. **Phát hiện giọng nói (VAD):** Micro thu âm có khử vọng gửi qua WebRTC; Silero VAD nhận diện lúc người dùng nói và tự động ngắt tiếng AI nếu người dùng ngắt lời.
2. **Nhận dạng tiếng nói streaming:** Bộ STT xuất bản nháp câu nói theo thời gian thực trước khi chuyển bản hoàn chỉnh sang agent xử lý.
3. **Tổng hợp tiếng nói theo câu:** Khi LLM stream chữ ra, hệ thống ngắt theo câu/mệnh đề để đọc TTS ngay lập tức và truyền âm thanh về frontend.
4. **Đồng bộ nhân vật 3D:** Biểu cảm khuôn mặt, animation và biên độ âm thanh được đồng bộ trực tiếp để khẩu hình miệng (`visemes`) và động tác khớp với giọng nói.

---

## Hướng dẫn cài đặt & Chạy thử

### Yêu cầu môi trường
- **Python 3.12**
- **Node.js 22+** và **npm**
- **Docker & Docker Compose** (chạy PostgreSQL 16 + `pgvector`)
- **Ollama** (tạo embedding / chạy model cục bộ) và/hoặc **Google Gemini API key**
- **Rust toolchain** *(tùy chọn, chỉ cần khi muốn chạy hoặc đóng gói ứng dụng desktop native Tauri v2)*

### Khởi động Database
```bash
docker compose up -d
```

### Cấu hình môi trường & Persona
```bash
cp backend/.env.example backend/.env
cp backend/src/agent/prompts/persona.example.txt backend/src/agent/prompts/persona.txt
```

Các cấu hình chính trong `backend/.env`:
```env
HOST=0.0.0.0
PORT=8000

# LLM Provider (ollama | gemini)
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=kamekichi128/qwen3-4b-instruct-2507:latest
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash

# Judge & Vector DB
JUDGE_PROVIDER=laya
LAYA_MODEL=convaiinnovations/laya
LAYA_SUBFOLDER=multilingual
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/vtuber_assistant
EMBEDDING_MODEL=nomic-embed-text:latest

# Voice Pipeline
VOICE_ENABLED=true
STT_PROVIDER=qwen3_asr
STT_MODEL=Qwen/Qwen3-ASR-0.6B-hf
TTS_PROVIDER=vieneu
```

### Khởi chạy Backend & Frontend

**1. Backend:**
```bash
cd backend
pip install -r requirements.txt
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```

**2. Giao diện Web / Desktop:**
```bash
cd desktop
npm install
npm run dev
```

*(Tùy chọn — chạy dưới dạng cửa sổ Desktop native bằng **Tauri v2**):*
```bash
cd desktop
npm run tauri dev
```

---

## Kiểm thử & Xác minh

- **Chạy Unit Test Backend:**
  ```bash
  cd backend
  python -m unittest discover -s tests -p "test_*.py" -v
  ```
- **Kiểm tra TypeScript & Build Frontend:**
  ```bash
  cd desktop
  npm run build
  ```
- **CI tự động:** Cấu hình tại [`.github/workflows/ci.yml`](.github/workflows/ci.yml) để kiểm tra logging sạch, chạy unittest Python và build kiểm tra frontend khi push hoặc tạo pull request.
