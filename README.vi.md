# [Personal-AI-Companion](https://github.com/Thon-g/Personal-AI-Companion)

[English](README.md) | **Tiếng Việt**

Nền tảng **3D AI Companion** theo kiến trúc module hóa và quản lý trạng thái hội thoại dài hạn, kết hợp backend FastAPI + LangGraph, mô hình đánh giá System-1 phi tự hồi quy (**Laya**), bộ nhớ vector & RAG trên **pgvector**, công cụ **Model Context Protocol (MCP)**, giao tiếp giọng nói song công thời gian thực qua **WebRTC**, và giao diện **React + Three.js VRM** tối giản, responsive đa thiết bị sẵn sàng đóng gói **Tauri v2**.

---

## Video Demo

[![Xem trước Personal-AI-Companion Demo](assets/demo-preview.gif)](assets/demo.mp4)

> Bấm vào ảnh xem trước phía trên hoặc mở [`assets/demo.mp4`](assets/demo.mp4) (`720p`, `~8.1 MB`, có âm thanh giọng nói/TTS) để xem toàn bộ video demo dài 61 giây.  
> *Mẹo: Khi chỉnh sửa trên trình duyệt GitHub, bạn có thể kéo-thả trực tiếp [`assets/demo.mp4`](assets/demo.mp4) vào trình soạn thảo Markdown để GitHub tự tạo trình phát video inline.*

---

## Công nghệ & Thư viện sử dụng

| Lớp hệ thống | Công nghệ | Chi tiết |
|---|---|---|
| **Backend Runtime** | Python 3.12, FastAPI, Uvicorn | Async REST, SSE streaming, Pydantic v2 & `pydantic-settings` |
| **Điều phối Agent** | LangGraph, LangChain Core | `StateGraph` có trạng thái (`memory_recall -> judge -> chat <-> tools -> summarize`) kèm checkpointer |
| **Nhà cung cấp LLM** | Ollama (`langchain-ollama`), Google Gemini (`langchain-google-genai`) | Hỗ trợ chuyển đổi model linh hoạt (ví dụ: `qwen3-4b-instruct-2507`, `gemini-2.5-flash`) |
| **System-1 Judge** | Laya (`laya>=0.4.31`), PyTorch, Transformers | Phân loại phi tự hồi quy tách biệt cảm xúc người dùng, thái độ giao tiếp, mục tiêu, ý định và định tuyến tool |
| **Database & Vector Store** | PostgreSQL 16 + `pgvector`, `asyncpg` | Lưu checkpoint hội thoại, phiên chat/tin nhắn, ký ức dài hạn và các đoạn tài liệu RAG với HNSW cosine index |
| **Embeddings & RAG** | Ollama Embeddings (`nomic-embed-text:latest`), `pypdf` | Tìm kiếm ngữ nghĩa vector 768 chiều cho tài liệu `.pdf`, `.txt`, `.md` với chunk size/overlap cấu hình được |
| **Tích hợp công cụ** | Model Context Protocol (`mcp`, `langchain-mcp-adapters`) | Tích hợp MCP server nội bộ (`time`, `math`, `knowledge`, `web`) và kết nối MCP server bên ngoài qua JSON |
| **Voice thời gian thực** | `aiortc`, `av`, Silero VAD (`onnxruntime`), `soxr` | Audio song công WebRTC + DataChannel, chống vọng AEC, ngắt lời barge-in và streaming theo mệnh đề |
| **Giọng nói (STT & TTS)** | `Qwen3-ASR` / `faster-whisper`, `VieNeu-TTS` / `edge-tts` | Nhận dạng tiếng nói streaming (partial/final transcript) và tổng hợp giọng nói tiếng Việt/đa ngôn ngữ |
| **Giao diện 3D Desktop** | React 19, TypeScript, Vite, Three.js, `@pixiv/three-vrm` | Nạp VRM model, animation Mixamo (`.fbx`) & VRMA (`.vrma`), auto-blink, look-at và nhép môi lip-sync theo âm thanh |
| **Đóng gói Desktop** | Tauri v2 (`@tauri-apps/cli`) | Khung ứng dụng desktop WebView hỗ trợ resize cửa sổ (`desktop/src-tauri/`) và responsive Desktop, Tablet, Mobile |
| **Kiểm thử & CI** | Python `unittest`, GitHub Actions | Kiểm thử đơn vị & tích hợp cho agent, judge, policy, RAG, MCP, PostgreSQL, voice + CI kiểm tra TypeScript/Vite build |

---

## Kiến trúc hệ thống

Mã nguồn backend tuân thủ **Clean Architecture** và frontend được tổ chức tách biệt theo từng module chức năng:

```
Personal-AI-Companion/
├── assets/
│   ├── demo.mp4                 <- Video demo 720p có âm thanh (~8.1 MB)
│   └── demo-preview.gif         <- Ảnh động xem trước tối ưu cho Markdown (~2.8 MB)
├── backend/
│   ├── src/
│   │   ├── presentation/        <- FastAPI routers (REST/SSE/WebRTC) & Pydantic schemas
│   │   ├── core/
│   │   │   ├── interfaces/      <- Các port trừu tượng (LLM, Judge, Embeddings, Memory, MCP, Speech, Animation)
│   │   │   ├── services/        <- Chính sách miền (AffectionPolicy, MoodTransitionPolicy, PresentationPolicy)
│   │   │   └── use_cases/       <- Điều phối ứng dụng (AgentUseCase, ChatUseCase, ChatSessionUseCase, KnowledgeUseCase)
│   │   ├── domain/models/       <- Thực thể và value object thuần (EmotionEvaluation, AttitudeAssessment, Chat, Speech, Memory)
│   │   ├── agent/               <- LangGraph StateGraph, các node xử lý (memory, judge, chat, tools, summarize) và persona prompt
│   │   ├── infrastructure/      <- Adapter kết nối (PostgreSQL/pgvector, Laya judge, Ollama/Gemini, MCP, WebRTC/VAD/STT/TTS, Assets)
│   │   ├── di/                  <- Dependency Injection Container quản lý vòng đời tài nguyên và singleton
│   │   └── config/              <- Cấu hình môi trường Pydantic đọc từ .env
│   └── tests/                   <- Các bộ unittest (agent, judge, policy, memory, RAG, session, MCP, voice)
├── desktop/
│   ├── src/
│   │   ├── api/                 <- HTTP/SSE client hỗ trợ Vite proxy và nhận diện origin Tauri
│   │   ├── avatar/              <- VrmSceneManager, AnimationController, FacialExpressionController, Blink & SmoothLookAt
│   │   ├── voice/               <- WebRTCVoiceClient & AudioLipSyncEngine (điều khiển viseme khẩu hình theo audio)
│   │   ├── components/          <- Các thành phần giao diện (TopBar, AvatarViewport, ChatPanel, CharacterPanel, KnowledgePanel, ToolsPanel, SettingsModal)
│   │   └── types/               <- Định nghĩa interface TypeScript dùng chung
│   ├── public/                  <- Các model .vrm và thư mục animation phân nhóm (POS/, NEU/, NEG/)
│   └── src-tauri/               <- Cấu hình ứng dụng desktop Tauri v2
└── docker-compose.yml           <- Dịch vụ PostgreSQL 16 tích hợp pgvector
```

### Các nguyên tắc kiến trúc được áp dụng

1. **Tách biệt Port & Adapter (`core/interfaces` -> `infrastructure`):** Use case và service miền chỉ phụ thuộc vào lớp trừu tượng (`BaseLLMService`, `BaseJudgeService`, `BaseMemoryRepository`, `BaseKnowledgeRepository`, `BaseToolProvider`, `BaseSTTService`, `BaseTTSService`), toàn bộ khởi tạo cụ thể nằm gọn trong `di/container.py`.
2. **Hệ thống Cảm xúc & Thiện cảm 2 nhánh độc lập:** Tách biệt hoàn toàn **Cảm xúc người dùng** (`User Emotion` -> `MoodTransitionPolicy` -> `PresentationPolicy` điều khiển biểu cảm và animation) khỏi **Thái độ, Mục tiêu, Ý định và Độ tin cậy** (`User Attitude + Target + Intent + Confidence` -> `AffectionPolicy` -> điểm thiện cảm, chuỗi tương tác & `RelationshipTier`).
3. **Nạp tài nguyên động theo thư mục:** Cả danh sách animation 3D (`POS/`, `NEU/`, `NEG/` `.fbx`/`.vrma`) và bộ mẫu giọng tham chiếu TTS đều được quét tự động từ thư mục (`FolderAnimationCatalog`, `FolderVoiceReferenceCatalog`) thay vì hardcode.
4. **Phân tách dữ liệu Hội thoại, Ký ức & Tri thức:** Trạng thái LangGraph (`langgraph_checkpoints`), lịch sử phiên chat (`chat_sessions`, `chat_messages`), ký ức tóm tắt theo ngữ nghĩa (`memories`) và tài liệu RAG (`knowledge_documents`, `knowledge_chunks`) được lưu độc lập và đồng bộ xóa dây chuyền.
5. **Giao diện tối giản sẵn sàng cho Tauri:** Dùng CSS design tokens (`100dvh`, `safe-area-inset`), icon SVG nội bộ không phụ thuộc thư viện UI nặng, hỗ trợ kéo thay đổi tỷ lệ trên desktop, thanh chuyển chế độ trên tablet/mobile và giữ nguyên ngữ cảnh WebGL 3D khi chuyển tab hoặc mở Settings.

---

## Tổng quan API & Endpoints

Toàn bộ API backend chạy mặc định tại **`http://localhost:8000`** (Vite dev server cổng `1420` tự động proxy `/api` và `/health`).

### 1. Hệ thống & Companion Agent (`/api/agent`, `/health`)
| Phương thức | Endpoint | Mô tả |
|---|---|---|
| `GET` | `/health` | Kiểm tra trạng thái hoạt động của backend |
| `POST` | `/api/agent/chat` | Xử lý một lượt hội thoại đồng bộ, trả về nội dung trả lời, đánh giá cảm xúc/thái độ, mood, điểm thiện cảm và metadata |
| `POST` | `/api/agent/stream` | Streaming theo chuẩn Server-Sent Events (`text/event-stream`): `emotion_update`, `play_animation`, `tool_call`, `tool_result`, `text_chunk`, `done`, `error` |
| `DELETE` | `/api/agent/threads/{thread_id}` | Xóa trạng thái checkpointer LangGraph và ký ức vector của một thread |
| `GET` | `/api/agent/tools` | Xem trạng thái kết nối các MCP server (nội bộ & bên ngoài) cùng danh sách tools khả dụng |
| `GET` | `/api/agent/config` | Lấy cấu hình provider/model đang hoạt động, danh sách animation, clip Idle mặc định và giới hạn điểm thiện cảm |
| `GET` | `/api/agent/animations/file/{asset_path:path}` | Phục vụ file `.fbx`/`.vrma` an toàn (có kiểm tra chống path-traversal) |

### 2. Chat & Quản lý phiên hội thoại (`/api/chat`)
| Phương thức | Endpoint | Mô tả |
|---|---|---|
| `POST` | `/api/chat/generate` | Gọi LLM trực tiếp không trạng thái (không qua đồ thị LangGraph) |
| `POST` | `/api/chat/stream` | Streaming văn bản thuần trực tiếp từ LLM |
| `GET` | `/api/chat/status` | Kiểm tra LLM provider và model đang được cấu hình |
| `GET` | `/api/chat/sessions` | Lấy danh sách phiên hội thoại (lọc tùy chọn theo `status`: `active`, `archived`, `closed`), sắp xếp theo cập nhật mới nhất |
| `POST` | `/api/chat/sessions` | Tạo một phiên hội thoại mới được lưu bền vững |
| `POST` | `/api/chat/sessions/migrate` | Chuyển đổi danh sách tin nhắn tạm vào một phiên lưu trữ trong PostgreSQL |
| `PATCH` | `/api/chat/sessions/{session_id}` | Đổi tên phiên hoặc cập nhật trạng thái phiên |
| `GET` | `/api/chat/sessions/{session_id}/messages` | Lấy lịch sử tin nhắn phân trang (`page`, `limit`) kèm metadata cảm xúc và tool |
| `DELETE` | `/api/chat/sessions/{session_id}` | Xóa phiên hội thoại và xóa đồng bộ checkpointer cùng ký ức liên quan |

### 3. Cơ sở tri thức / RAG (`/api/knowledge`)
| Phương thức | Endpoint | Mô tả |
|---|---|---|
| `POST` | `/api/knowledge/upload` | Nạp tài liệu `.pdf`, `.txt`, `.md` (`multipart/form-data`), tách chunk chồng lấn, tạo embedding và lưu vào `pgvector` |
| `GET` | `/api/knowledge/` | Liệt kê toàn bộ tài liệu đã lập chỉ mục kèm số chunk và thời gian tạo |
| `GET` | `/api/knowledge/search` | Tìm kiếm tương đồng ngữ nghĩa vector trên các đoạn tài liệu (`query`, `top_k`) |
| `DELETE` | `/api/knowledge/{document_id}` | Xóa tài liệu và toàn bộ vector chunk tương ứng |

### 4. Đường ống Voice thời gian thực (`/api/voice`)
| Phương thức | Endpoint | Mô tả |
|---|---|---|
| `GET` | `/api/voice/status` | Kiểm tra cấu hình Voice (`enabled`, STT/TTS provider & model, số mẫu giọng tham chiếu, số phiên đang mở) |
| `GET` | `/api/voice/references` | Liệt kê danh sách mẫu giọng clone tham chiếu tìm thấy trong thư mục |
| `POST` | `/api/voice/offer` | Trao đổi WebRTC SDP offer/answer và áp dụng cấu hình phiên (`thread_id`, `provider`, `tts_enabled`, `barge_in_enabled`, `language`) |
| `DELETE` | `/api/voice/sessions/{session_id}` | Đóng và giải phóng tài nguyên một phiên WebRTC Voice |

---

## Luồng xử lý & Quy tắc nghiệp vụ cốt lõi

### 1. Luồng thực thi LangGraph theo từng lượt
Mỗi lượt trò chuyện đi qua một `StateGraph` thống nhất:
1. **`memory_recall` (`MemoryRecallNode`)**: Embedding câu hỏi mới nhất và truy vấn song song ký ức hội thoại dài hạn (`memories`) cùng các đoạn tri thức RAG (`knowledge_chunks`).
2. **`judge` (`JudgeNode`)**: Gọi `LayaJudgeService` (`multilingual`) để phân loại nhanh không sinh token, sau đó đi qua `EmotionPolicy` để tính biến động thiện cảm, chuỗi tương tác, tầng quan hệ, tâm trạng nhân vật, văn phong trả lời, biểu cảm khuôn mặt và animation.
3. **`chat` (`ChatNode`) & `tools` (`AgentToolNode`)**: Đưa persona prompt + ngữ cảnh ký ức + trạng thái cảm xúc vào system prompt, lọc trước bộ MCP tool liên quan qua `LayaToolRouter`, và lặp chu trình `chat <-> tools` tối đa `MCP_MAX_TOOL_ITERATIONS` vòng.
4. **`summarize` (`SummarizeNode`)**: Khi hội thoại chạm ngưỡng `SUMMARIZE_MESSAGE_THRESHOLD`, node tự động tóm tắt các tin nhắn cũ (đảm bảo không tách rời `tool_calls` khỏi `ToolMessage`), chấm điểm mức độ quan trọng qua Laya, lưu vào `memories` và cắt gọn state qua `RemoveMessage`.

### 2. Kiến trúc Cảm xúc, Thái độ & Thiện cảm 2 nhánh
Để tránh tình trạng người dùng than vãn lỗi kỹ thuật hoặc góp ý chuyên môn khiến điểm thiện cảm bị tụt oan hay khóa cứng biểu cảm nhân vật, hệ thống tách làm 2 nhánh độc lập:

```
User Message -> Laya Judge
  ├── Nhánh 1: user_emotion
  │     └── MoodTransitionPolicy (có quán tính cảm xúc, không bị khóa theo Affection Tier)
  │           ├── companion mood
  │           └── PresentationPolicy -> Biểu cảm khuôn mặt & Animation (theo cường độ + cooldown)
  └── Nhánh 2: user_attitude + target + intent + confidence
        └── AffectionPolicy (Cổng kiểm tra 2 lớp + Streak theo độ tin cậy + Decay âm)
              ├── affection_points + RelationshipTier
              └── ResponseStylePolicy (điều chỉnh độ thân mật trong lời thoại LLM)
```

- **Cổng kiểm tra 2 lớp (`AffectionPolicy`)**: Chỉ thay đổi `affection_points` khi `target == "assistant"` và `attitude_confidence >= AFFECTION_ATTITUDE_CONFIDENCE_THRESHOLD` (`0.80`). Thái độ `neutral` và `critical` luôn giữ delta bằng `0` (`critical != rude`, `frustrated != hostile`), mức tăng/giảm nền bảo thủ (`friendly: +1`, `warm: +2`, `rude: -1`, `hostile: -2`).
- **Kiểm soát Streak & Tự suy giảm (`decay`)**: Không cộng dồn streak ở các lượt `critical`, lệch mục tiêu hoặc độ tin cậy thấp; mức cộng dồn giới hạn chậm (`bonus = 0.5`, trần `max_delta = 3`), đồng thời các lượt trung tính áp dụng `negative_streak_decay` (`1` mỗi lượt) để xóa dần quán tính tiêu cực.
- **Tách Mood & Trình diễn khỏi điểm Thiện cảm**: `MoodTransitionPolicy` giữ phản ứng đồng cảm tự nhiên (ví dụ `sad` / `caring` khi người dùng mệt mỏi vì bug bên ngoài) mà không bị `RelationshipTier` khóa cứng. `PresentationPolicy` cho phép `facial_expression` phản hồi linh hoạt (kể cả `curious` khi hỏi thông tin), trong khi animation toàn thân chỉ kích hoạt khi cường độ vượt `ANIMATION_INTENSITY_THRESHOLD` và hết thời gian chờ `ANIMATION_COOLDOWN_TURNS = 2`.

### 3. Định tuyến MCP Tool động
- Tích hợp sẵn FastMCP server với `get_current_time`, `calculate_expression` (an toàn AST), `search_knowledge`, `fetch_webpage` (chống SSRF) và `web_search`, đồng thời hỗ trợ gắn thêm MCP server ngoài qua `MCP_SERVERS_JSON` (có tiền tố tên, whitelist/blacklist và cắt gọn kết quả).
- Trước khi gọi LLM chính, `LayaToolRouter` đánh giá `needs_tool` và xếp hạng các tool phù hợp nhất theo từng lượt (có cache theo turn) để tránh làm phình context LLM.

### 4. Đường ống Voice WebRTC, VAD & Lip-Sync 3D
1. **Thu âm & Tách câu (VAD)**: Frontend gửi luồng micro đã khử vọng (AEC) qua WebRTC tới `VoiceSession`, sử dụng `SpeechUtteranceBuffer` kết hợp Silero VAD để phát hiện câu nói và phát sự kiện `vad_state` (`listening`, `speaking`, `thinking`, `tts`).
2. **Ngắt lời (Barge-In) & Streaming ASR**: Khi phát hiện số khung thoại liên tiếp đạt `VAD_BARGE_IN_FRAMES` lúc AI đang phát tiếng, hệ thống lập tức hủy luồng phát (`stop_audio`). Văn bản nhận dạng streaming từ `Qwen3-ASR` / `faster-whisper` (`partial_transcript` -> `transcript`).
3. **Tách mệnh đề & Tổng hợp tiếng nói**: Khi LLM stream từng token, `StreamingSentenceChunker` tách câu/mệnh đề tự nhiên để đưa qua `VieNeu-TTS` (dùng giọng mẫu theo mood/tier nếu có) hoặc `Edge-TTS`, phát ngược PCM qua `PCMStreamAudioTrack`.
4. **Đồng bộ Avatar 3D**: Kênh DataChannel đẩy đồng bộ `emotion_update`, `facial_expression`, `play_animation` cùng track âm thanh giúp frontend cập nhật biểu cảm `FacialExpressionController`, animation `.fbx`/`.vrma` (tự động hoàn nguyên biểu cảm sau khi kết thúc vòng đời animation) và khẩu hình miệng `AudioLipSyncEngine` (`aa`, `ih`, `ou`, `ee`, `oh`).

---

## Hướng dẫn cài đặt & Chạy thử

### Yêu cầu môi trường
- **Python 3.12** (khuyến nghị dùng Conda hoặc venv; hỗ trợ PyTorch CUDA 12.6 nếu chạy GPU)
- **Node.js 22+** và **npm**
- **Docker & Docker Compose** (cho PostgreSQL 16 + `pgvector`)
- **Ollama** (embedding cục bộ như `nomic-embed-text:latest` và LLM cục bộ) và/hoặc **Google Gemini API key**
- **Rust toolchain** (tùy chọn, chỉ cần nếu muốn chạy hoặc build gói desktop native bằng **Tauri v2**)

### Khởi động hạ tầng Database
Chạy container PostgreSQL 16 kèm extension `pgvector`:
```bash
docker compose up -d
```

### Cấu hình biến môi trường & Persona
Tạo file `backend/.env` từ `backend/.env.example` và sao chép file persona mẫu:

```bash
cp backend/.env.example backend/.env
cp backend/src/agent/prompts/persona.example.txt backend/src/agent/prompts/persona.txt
```

Các biến cấu hình chính trong `backend/.env`:

```env
HOST=0.0.0.0
PORT=8000

# LLM Provider (ollama | gemini)
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=kamekichi128/qwen3-4b-instruct-2507:latest
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash

# Laya System-1 Judge
JUDGE_PROVIDER=laya
LAYA_MODEL=convaiinnovations/laya
LAYA_SUBFOLDER=multilingual
LAYA_DEVICE=auto

# PostgreSQL + pgvector Memory & RAG
DATABASE_URL=postgresql://postgres:postgres@localhost:5432/vtuber_assistant
CHECKPOINTER_PROVIDER=postgres
EMBEDDING_PROVIDER=ollama
EMBEDDING_MODEL=nomic-embed-text:latest
EMBEDDING_DIM=768

# Voice Pipeline (WebRTC)
VOICE_ENABLED=true
STT_PROVIDER=qwen3_asr
STT_MODEL=Qwen/Qwen3-ASR-0.6B-hf
TTS_PROVIDER=vieneu
```

### Cài đặt & Khởi chạy

**1. Khởi chạy Backend:**
```bash
cd backend
pip install -r requirements.txt
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```

**2. Khởi chạy Giao diện Web / Desktop:**
```bash
cd desktop
npm install
npm run dev
```

*(Tùy chọn — chạy dưới dạng cửa sổ Desktop native với **Tauri v2**):*
```bash
cd desktop
npm run tauri dev
```

---

## Kiểm thử & Xác minh

- **Chạy Unit & Integration Tests (Backend):**
  ```bash
  cd backend
  python -m unittest discover -s tests -p "test_*.py" -v
  ```
  Bao phủ toàn bộ luồng LangGraph (`test_agent_graph.py`), REST/SSE API (`test_agent_api.py`, `test_chat_api.py`, `test_chat_sessions.py`, `test_knowledge_api.py`), Laya judge & cổng 2 lớp (`test_laya_judge.py`), chính sách cảm xúc/mood/trình diễn tách nhánh (`test_emotion_policy.py`), định tuyến MCP (`test_mcp_tools.py`, `test_tool_loop.py`), PostgreSQL/pgvector (`test_postgres_adapters.py`, `test_memory_nodes.py`), quét animation động (`test_animation_catalog.py`) và đường ống voice (`test_voice_pipeline.py`).
- **Kiểm tra TypeScript & Production Build (Frontend):**
  ```bash
  cd desktop
  npm run build
  ```
- **Continuous Integration:** Cấu hình tại [`.github/workflows/ci.yml`](.github/workflows/ci.yml), kiểm tra nghiêm cấm `print()` trong `backend/src/`, chạy toàn bộ `unittest` trên PyTorch CPU và kiểm tra `tsc -b && vite build` cho `desktop/`.
