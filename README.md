# [Personal-AI-Companion](https://github.com/Thon-g/Personal-AI-Companion)

**English** | [Tiếng Việt](README.vi.md)

A modular, stateful **3D AI Companion** platform featuring a FastAPI + LangGraph backend, non-autoregressive System-1 affect judgment (**Laya**), **pgvector** long-term memory & RAG, **Model Context Protocol (MCP)** tooling, real-time **WebRTC** full-duplex voice, and a responsive **React + Three.js VRM** desktop interface ready for **Tauri v2**.

---

## Demo

[![Personal-AI-Companion Demo Preview](assets/demo-preview.gif)](assets/demo.mp4)

> Click the preview above or open [`assets/demo.mp4`](assets/demo.mp4) (`720p`, `~8.1 MB`, with audio) to watch the full 61-second walkthrough.  
> *Tip: When editing on GitHub web, you can also drag and drop [`assets/demo.mp4`](assets/demo.mp4) into the Markdown editor to embed an inline GitHub player.*

---

## Tech Stack & Dependencies

| Layer | Technology | Details |
|---|---|---|
| **Backend Runtime** | Python 3.12, FastAPI, Uvicorn | Async REST, SSE event streaming, Pydantic v2 & `pydantic-settings` |
| **Agent Orchestration** | LangGraph, LangChain Core | Stateful `StateGraph` (`memory_recall -> judge -> chat <-> tools -> summarize`) with checkpointer persistence |
| **LLM Providers** | Ollama (`langchain-ollama`), Google Gemini (`langchain-google-genai`) | Pluggable chat models (e.g., `qwen3-4b-instruct-2507`, `gemini-2.5-flash`) |
| **System-1 Judge** | Laya (`laya>=0.4.31`), PyTorch, Transformers | Non-autoregressive classification for user emotion, interpersonal attitude, target, intent, and tool routing |
| **Database & Vector Store** | PostgreSQL 16 + `pgvector`, `asyncpg` | Persistent checkpoints, chat sessions/messages, episodic memories, and RAG chunks with HNSW cosine indexes |
| **Embeddings & RAG** | Ollama Embeddings (`nomic-embed-text:latest`), `pypdf` | 768-dim vector search over `.pdf`, `.txt`, and `.md` documents with configurable chunk size and overlap |
| **Tool Integrations** | Model Context Protocol (`mcp`, `langchain-mcp-adapters`) | Built-in tool server (`time`, `math`, `knowledge`, `web`) plus dynamic external MCP servers via JSON |
| **Real-Time Voice** | `aiortc`, `av`, Silero VAD (`onnxruntime`), `soxr` | Full-duplex WebRTC audio + DataChannel signaling, AEC, barge-in interruption, and clause streaming |
| **Speech (STT & TTS)** | `Qwen3-ASR` / `faster-whisper`, `VieNeu-TTS` / `edge-tts` | Streaming ASR partial transcripts and cloned/preset Vietnamese & multilingual speech synthesis |
| **3D Desktop Frontend** | React 19, TypeScript, Vite, Three.js, `@pixiv/three-vrm` | VRM model loading, Mixamo (`.fbx`) & VRMA (`.vrma`) animation playback, auto-blink, look-at, and audio viseme lip-sync |
| **Desktop Packaging** | Tauri v2 (`@tauri-apps/cli`) | Native resizable WebView shell (`desktop/src-tauri/`) with responsive Desktop, Tablet, and Mobile layouts |
| **Testing & CI** | Python `unittest`, GitHub Actions | Unit/integration test suite across agent, policies, RAG, MCP, PostgreSQL, and voice pipeline + TypeScript/Vite CI checks |

---

## System Architecture

The codebase follows **Clean Architecture** on the backend and a feature-modular component architecture on the frontend:

```
Personal-AI-Companion/
├── assets/
│   ├── demo.mp4                 <- 720p compressed walkthrough video with audio (~8.1 MB)
│   └── demo-preview.gif         <- Lightweight animated preview for Markdown (~2.8 MB)
├── backend/
│   ├── src/
│   │   ├── presentation/        <- FastAPI REST/SSE/WebRTC routers & Pydantic schemas
│   │   ├── core/
│   │   │   ├── interfaces/      <- Abstract ports (LLM, Judge, Embeddings, Memory, MCP, Speech, Animation)
│   │   │   ├── services/        <- Domain policies (AffectionPolicy, MoodTransitionPolicy, PresentationPolicy)
│   │   │   └── use_cases/       <- Application orchestration (AgentUseCase, ChatUseCase, ChatSessionUseCase, KnowledgeUseCase)
│   │   ├── domain/models/       <- Pure domain entities & value objects (EmotionEvaluation, AttitudeAssessment, Chat, Speech, Memory)
│   │   ├── agent/               <- LangGraph StateGraph, node implementations (memory, judge, chat, tools, summarize), and persona templates
│   │   ├── infrastructure/      <- Adapters (PostgreSQL/pgvector, Laya judge, Ollama/Gemini, MCP manager/router, WebRTC/VAD/STT/TTS, File catalogs)
│   │   ├── di/                  <- Dependency injection Container managing lifecycle, singletons, and factories
│   │   └── config/              <- Typed environment settings loaded from .env
│   └── tests/                   <- Automated unittest modules (agent, judge, policies, memory, knowledge, sessions, MCP, voice)
├── desktop/
│   ├── src/
│   │   ├── api/                 <- HTTP/SSE client with Vite proxy & Tauri origin detection
│   │   ├── avatar/              <- VrmSceneManager, AnimationController, FacialExpressionController, Blink & SmoothLookAt
│   │   ├── voice/               <- WebRTCVoiceClient & AudioLipSyncEngine (real-time viseme mouth weights)
│   │   ├── components/          <- Modular UI views (TopBar, AvatarViewport, ChatPanel, CharacterPanel, KnowledgePanel, ToolsPanel, SettingsModal)
│   │   └── types/               <- Shared TypeScript domain & stream event interfaces
│   ├── public/                  <- Local .vrm character models & categorized animations (POS/, NEU/, NEG/)
│   └── src-tauri/               <- Tauri v2 native desktop wrapper configuration
└── docker-compose.yml           <- pgvector PostgreSQL 16 container
```

### Architectural Principles Enforced

1. **Strict Ports & Adapters (`core/interfaces` -> `infrastructure`):** Domain services and application use cases depend only on abstract ABCs (`BaseLLMService`, `BaseJudgeService`, `BaseMemoryRepository`, `BaseKnowledgeRepository`, `BaseToolProvider`, `BaseSTTService`, `BaseTTSService`), with concrete wiring isolated inside `di/container.py`.
2. **Decoupled Dual-Branch Affect System:** Separates **User Emotion** (feeding `MoodTransitionPolicy` -> `PresentationPolicy` for facial expression & animation) from **User Attitude + Target + Intent + Confidence** (feeding `AffectionPolicy` -> affection score, streaks & `RelationshipTier`).
3. **Dynamic Asset Discovery:** Animation clips (`POS/`, `NEU/`, `NEG/` `.fbx`/`.vrma`) and TTS voice references are discovered dynamically from filesystem folders (`FolderAnimationCatalog`, `FolderVoiceReferenceCatalog`) without hardcoded clip tables.
4. **Database & Vector Memory Separation:** LangGraph conversational state checkpoints (`langgraph_checkpoints`), UI chat session logs (`chat_sessions`, `chat_messages`), semantic episodic summaries (`memories`), and user RAG documents (`knowledge_documents`, `knowledge_chunks`) are cleanly persisted and cascading-delete synchronized.
5. **Tauri-Ready Minimal Responsive UI:** Uses pure CSS design tokens (`100dvh`, safe-area insets), self-contained SVG icons, resizable split panes on desktop, adaptive segmented switching on tablet/mobile, and non-destructive Three.js canvas mounting across view transitions.

---

## API Overview & Endpoints

All backend endpoints are served on **`http://localhost:8000`** (proxied cleanly via `/api` and `/health` in the Vite dev server on port `1420`).

### 1. System & Companion Agent (`/api/agent`, `/health`)
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service liveness health check |
| `POST` | `/api/agent/chat` | Synchronous turn execution returning reply text, emotion/attitude evaluation, mood, affection points, and metadata |
| `POST` | `/api/agent/stream` | Server-Sent Events (`text/event-stream`) emitting `emotion_update`, `play_animation`, `tool_call`, `tool_result`, `text_chunk`, `done`, and `error` |
| `DELETE` | `/api/agent/threads/{thread_id}` | Clear LangGraph checkpointer state and vector memories for a thread |
| `GET` | `/api/agent/tools` | Inspect built-in & external MCP server connection status and available tool catalog |
| `GET` | `/api/agent/config` | Return active LLM provider/models, dynamically scanned animations, default Idle clip, and affection bounds |
| `GET` | `/api/agent/animations/file/{asset_path:path}` | Stream static `.fbx`/`.vrma` animation files securely (with path-traversal protection) |

### 2. Chat & Session History (`/api/chat`)
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/chat/generate` | Direct stateless LLM completion without agent graph orchestration |
| `POST` | `/api/chat/stream` | Direct plain-text streaming LLM response |
| `GET` | `/api/chat/status` | Active configured chat LLM provider and model |
| `GET` | `/api/chat/sessions` | List saved sessions filtered optionally by `status` (`active`, `archived`, `closed`), ordered by latest activity |
| `POST` | `/api/chat/sessions` | Create a new persistent conversation session |
| `POST` | `/api/chat/sessions/migrate` | Migrate guest message batches into a persistent PostgreSQL session |
| `PATCH` | `/api/chat/sessions/{session_id}` | Rename a session or update its lifecycle status |
| `GET` | `/api/chat/sessions/{session_id}/messages` | Fetch paginated stored messages (`page`, `limit`) with turn emotion/tool metadata |
| `DELETE` | `/api/chat/sessions/{session_id}` | Delete session history and cascade-clean associated checkpointer state and memories |

### 3. Knowledge Base / RAG (`/api/knowledge`)
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/knowledge/upload` | Ingest `.pdf`, `.txt`, or `.md` (`multipart/form-data`), split overlapping chunks, embed, and store in `pgvector` |
| `GET` | `/api/knowledge/` | List all indexed documents with chunk counts and timestamps |
| `GET` | `/api/knowledge/search` | Semantic vector similarity search across indexed document chunks (`query`, `top_k`) |
| `DELETE` | `/api/knowledge/{document_id}` | Remove a document and cascade-delete its vector chunks |

### 4. Real-Time Voice Pipeline (`/api/voice`)
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/voice/status` | Inspect voice pipeline readiness (`enabled`, active STT/TTS providers/models, reference count, active WebRTC sessions) |
| `GET` | `/api/voice/references` | List discovered voice-cloning reference audio/transcript entries |
| `POST` | `/api/voice/offer` | Exchange WebRTC SDP offer/answer and attach per-session config (`thread_id`, `provider`, `tts_enabled`, `barge_in_enabled`, `language`) |
| `DELETE` | `/api/voice/sessions/{session_id}` | Close and clean up an active WebRTC voice session |

---

## Key Workflows & Core Policies

### 1. Stateful LangGraph Execution Flow
Each companion turn executes through a single compiled `StateGraph`:
1. **`memory_recall` (`MemoryRecallNode`)**: Embeds the latest user query and concurrently queries long-term thread memories (`memories`) and uploaded RAG chunks (`knowledge_chunks`).
2. **`judge` (`JudgeNode`)**: Calls `LayaJudgeService` (`multilingual`) for zero-generation structured classification, then passes results through `EmotionPolicy` to update affection, streaks, relationship tier, companion mood, response style, facial expression, and body animation.
3. **`chat` (`ChatNode`) & `tools` (`AgentToolNode`)**: Injects dynamic persona instructions + recalled context + affect state into the system prompt, shortlists relevant MCP tools via `LayaToolRouter`, and loops `chat <-> tools` cleanly up to `MCP_MAX_TOOL_ITERATIONS`.
4. **`summarize` (`SummarizeNode`)**: When history length reaches `SUMMARIZE_MESSAGE_THRESHOLD`, compresses older messages cleanly (never splitting `tool_calls` from their `ToolMessage` results), scores importance via Laya, stores the summary vector in `memories`, and trims old graph messages via `RemoveMessage`.

### 2. Dual-Branch Emotion, Attitude & Affection Architecture
To prevent emotional venting or technical complaints from wrongly lowering relationship affection or locking the 3D avatar into cold states, the affect pipeline separates user state into two independent branches:

```
User Message -> Laya Judge
  ├── Branch 1: user_emotion
  │     └── MoodTransitionPolicy (inertia-aware, decoupled from affection tier)
  │           ├── companion mood
  │           └── PresentationPolicy -> Facial Expression & Animation (intensity + cooldown gated)
  └── Branch 2: user_attitude + target + intent + confidence
        └── AffectionPolicy (Two-Layer Rule Gate + confidence-gated streaks + negative decay)
              ├── affection points + RelationshipTier
              └── ResponseStylePolicy (modulates conversational closeness in LLM prompt)
```

- **Two-Layer Affection Gate**: Only modifies `affection_points` when `target == "assistant"` and `attitude_confidence >= AFFECTION_ATTITUDE_CONFIDENCE_THRESHOLD` (`0.80`). `neutral` and `critical` attitudes always yield `0` delta (`critical != rude`, `frustrated != hostile`), while baseline deltas remain conservative (`friendly: +1`, `warm: +2`, `rude: -1`, `hostile: -2`).
- **Controlled Streaks & Negative Decay**: Streaks do not escalate on `critical`, off-target, or low-confidence turns; escalation uses capped progression (`bonus = 0.5`, `max_delta = 3`), and ordinary neutral turns apply `negative_streak_decay` (`1` per turn) instead of holding negative momentum indefinitely.
- **Decoupled Mood & Presentation**: `MoodTransitionPolicy` responds naturally (e.g., empathetic `sad` / `caring` when the user vents about external bugs) without locking mood behind `RelationshipTier`. `PresentationPolicy` drives responsive `facial_expression` hints (including `curious` on informational questions) while triggering full-body expressive animations only when mood intensity exceeds `ANIMATION_INTENSITY_THRESHOLD` and cooldown (`ANIMATION_COOLDOWN_TURNS = 2`) has elapsed.

### 3. Dynamic MCP Tool Shortlisting
- Supports a built-in FastMCP server exposing `get_current_time`, AST-safe `calculate_expression`, `search_knowledge`, SSRF-guarded `fetch_webpage`, and `web_search`, alongside arbitrary external stdio/HTTP MCP servers configured via `MCP_SERVERS_JSON` (with optional name prefixing, allowlists, blocklists, and result truncation).
- Before invoking the chat LLM, `LayaToolRouter` evaluates `needs_tool` and ranks top candidate tools (cached per conversation turn) so the LLM only receives relevant tool schemas.

### 4. Real-Time WebRTC Voice, VAD & VRM Lip-Sync Flow
1. **Capture & VAD**: The frontend streams microphone audio (with echo cancellation/noise suppression) over WebRTC to `VoiceSession`, where `SpeechUtteranceBuffer` + Silero VAD detect speech segments and emit `vad_state` updates (`listening`, `speaking`, `thinking`, `tts`).
2. **Barge-In & Streaming ASR**: Consecutive speech frames (`VAD_BARGE_IN_FRAMES`) during active TTS synthesis cancel outgoing audio immediately (`stop_audio`). Partial chunks stream via `Qwen3-ASR` / `faster-whisper` (`partial_transcript` -> `transcript`).
3. **Sentence Chunking & Synthesis**: As LLM text tokens stream out, `StreamingSentenceChunker` slices natural clauses and synthesizes audio via `VieNeu-TTS` (using mood/tier voice references when available) or `Edge-TTS`, pushing PCM frames back through `PCMStreamAudioTrack`.
4. **3D Synchronization**: The frontend DataChannel receives synchronized `emotion_update`, `facial_expression`, `play_animation`, and audio media tracks, driving `FacialExpressionController`, Mixamo/VRMA animations with full-lifecycle expression auto-reset, and `AudioLipSyncEngine` mouth visemes (`aa`, `ih`, `ou`, `ee`, `oh`).

---

## Getting Started

### Prerequisites
- Python **3.12** (recommended via Conda/venv, CUDA 12.6 PyTorch optional for GPU inference)
- **Node.js 22+** and **npm**
- **Docker & Docker Compose** (for PostgreSQL 16 + `pgvector`)
- **Ollama** (local embeddings such as `nomic-embed-text:latest` and optional local LLM) and/or a **Google Gemini API key**
- **Rust toolchain** (optional, only required to run/bundle the native **Tauri v2** desktop shell)

### Infrastructure Startup
Start the `pgvector/pgvector:pg16` PostgreSQL database container:
```bash
docker compose up -d
```

### Environment & Persona Setup
Create `backend/.env` from `backend/.env.example` and copy the sample persona prompt:

```bash
cp backend/.env.example backend/.env
cp backend/src/agent/prompts/persona.example.txt backend/src/agent/prompts/persona.txt
```

Key configuration values in `backend/.env`:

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

### Install & Run

**1. Backend Server:**
```bash
cd backend
pip install -r requirements.txt
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```

**2. Frontend Web / Desktop UI:**
```bash
cd desktop
npm install
npm run dev
```

*(Optional — run as a native **Tauri v2** desktop window):*
```bash
cd desktop
npm run tauri dev
```

---

## Testing & Verification

- **Backend Unit & Integration Tests:**
  ```bash
  cd backend
  python -m unittest discover -s tests -p "test_*.py" -v
  ```
  Covers LangGraph agent execution (`test_agent_graph.py`), REST/SSE APIs (`test_agent_api.py`, `test_chat_api.py`, `test_chat_sessions.py`, `test_knowledge_api.py`), Laya judge schema/gate contracts (`test_laya_judge.py`), decoupled emotion/mood/presentation policies (`test_emotion_policy.py`), MCP routing/tools (`test_mcp_tools.py`, `test_tool_loop.py`), PostgreSQL/pgvector adapters (`test_postgres_adapters.py`, `test_memory_nodes.py`), dynamic animation discovery (`test_animation_catalog.py`), and speech/VAD/WebRTC pipeline (`test_voice_pipeline.py`).
- **Frontend TypeScript & Production Build:**
  ```bash
  cd desktop
  npm run build
  ```
- **Continuous Integration:** Defined in [`.github/workflows/ci.yml`](.github/workflows/ci.yml), enforcing clean logging (no stray `print()` calls in `backend/src/`), full Python `unittest` execution on CPU PyTorch, and `desktop` `tsc -b && vite build`.
