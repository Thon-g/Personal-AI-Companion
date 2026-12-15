# [Personal-AI-Companion](https://github.com/Thon-g/Personal-AI-Companion)

**English** | [Tiếng Việt](README.vi.md)

A modular, stateful **3D AI Companion** platform powered by FastAPI, LangGraph, **Laya** affect judgment, **pgvector** long-term memory & RAG, **Model Context Protocol (MCP)** tools, real-time **WebRTC** voice, and a responsive **React + Three.js VRM** desktop interface ready for **Tauri v2**.

---

## Demo

[![Personal-AI-Companion Demo Preview](assets/demo-preview.gif)](assets/demo.mp4)

> Click the preview above or open [`assets/demo.mp4`](assets/demo.mp4) (`720p`, `~8.1 MB`, with audio) to watch the full 61-second walkthrough.  
> *Tip: When editing on GitHub web, you can drag and drop [`assets/demo.mp4`](assets/demo.mp4) into the Markdown editor to render an inline video player.*

---

## Tech Stack & Dependencies

| Layer | Technology | Details |
|---|---|---|
| **Backend Runtime** | Python 3.12, FastAPI, Uvicorn | Async REST APIs, SSE streaming, Pydantic settings validation |
| **Agent Orchestration** | LangGraph, LangChain Core | Stateful multi-turn workflow with checkpoint persistence and tool loops |
| **LLM Providers** | Ollama, Google Gemini | Pluggable chat models (e.g., `qwen3-4b-instruct-2507`, `gemini-2.5-flash`) |
| **Affect & Intent Judge** | Laya (`laya>=0.4.31`), PyTorch, Transformers | Fast System-1 classification for user emotion, attitude, target, intent, and tool routing |
| **Database & Vector Store** | PostgreSQL 16 + `pgvector`, `asyncpg` | Stores chat history, checkpoints, episodic memories, and RAG vectors |
| **Embeddings & RAG** | Ollama Embeddings (`nomic-embed-text`), `pypdf` | 768-dim semantic search across `.pdf`, `.txt`, and `.md` documents |
| **Tool Integrations** | Model Context Protocol (`mcp`) | Built-in tools (time, calculator, knowledge search, web search/fetch) + external MCP servers |
| **Real-Time Voice** | WebRTC (`aiortc`), Silero VAD, `soxr` | Full-duplex voice streaming, noise/echo cancellation, and barge-in interruption |
| **Speech (STT & TTS)** | `Qwen3-ASR` / `faster-whisper`, `VieNeu-TTS` / `edge-tts` | Streaming transcription and Vietnamese / multilingual voice synthesis |
| **3D Frontend** | React 19, TypeScript, Vite, Three.js, `@pixiv/three-vrm` | Interactive 3D VRM avatar, `.fbx`/`.vrma` animations, facial expressions, and audio lip-sync |
| **Desktop Shell** | Tauri v2 (`@tauri-apps/cli`) | Native resizable desktop window built from the responsive WebView UI |
| **Testing & CI** | Python `unittest`, GitHub Actions | Automated backend unit/integration tests and frontend production build checks |

---

## System Architecture

The backend follows **Clean Architecture** (separating API routes, business rules, and external adapters), while the frontend separates 3D rendering, voice streaming, and UI views:

```
Personal-AI-Companion/
├── assets/                   <- Demo video and preview GIF
├── backend/
│   ├── src/
│   │   ├── presentation/     <- FastAPI endpoints and request/response schemas
│   │   ├── core/             <- Abstract interfaces, emotion/affection policies, and use cases
│   │   ├── domain/           <- Core domain models (emotions, attitudes, sessions, speech)
│   │   ├── agent/            <- LangGraph workflow, nodes, and persona prompt templates
│   │   ├── infrastructure/   <- External integrations (Postgres, pgvector, Laya, LLMs, MCP, WebRTC/STT/TTS)
│   │   ├── di/               <- Dependency wiring container
│   │   └── config/           <- Environment configuration
│   └── tests/                <- Automated backend test suites
├── desktop/
│   ├── src/
│   │   ├── api/              <- HTTP and SSE stream client
│   │   ├── avatar/           <- Three.js 3D scene, animations, blink, look-at, and expressions
│   │   ├── voice/            <- WebRTC client and audio lip-sync engine
│   │   └── components/       <- UI screens (Chat, Character, Knowledge, Tools, Settings)
│   ├── public/               <- Local .vrm character models and animation folders
│   └── src-tauri/            <- Tauri v2 native desktop configuration
└── docker-compose.yml        <- PostgreSQL 16 + pgvector service
```

### Architectural Principles Enforced

1. **Clean Separation of Concerns:** Business logic only depends on abstract interfaces; databases, LLM providers, speech engines, and MCP clients can be swapped without touching core rules.
2. **Emotion vs. Attitude Separation:** User feelings (sad, frustrated, happy) are separated from how the user treats the companion (praise, critique, insult), preventing false relationship drops when venting about external issues.
3. **Dynamic Folder Discovery:** 3D animations and voice-cloning reference samples are loaded dynamically from folders on disk rather than hardcoded lists.
4. **Unified State Across Modes:** Text chat and real-time voice share the same conversation history, long-term memory, emotion state, and relationship progression.

---

## API Overview & Endpoints

Backend endpoints run under **`http://localhost:8000`** (proxied automatically via `/api` and `/health` during Vite dev on port `1420`).

### 1. Companion Agent (`/api/agent`, `/health`)
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/api/agent/chat` | Run one synchronous turn and return reply text, mood, affection, and animation |
| `POST` | `/api/agent/stream` | Stream reply chunks, emotion updates, tool events, and animations via SSE |
| `DELETE` | `/api/agent/threads/{thread_id}` | Clear conversation state and memories for a thread |
| `GET` | `/api/agent/tools` | List active MCP servers and available tools |
| `GET` | `/api/agent/config` | Get active AI providers, discovered animations, and affection bounds |
| `GET` | `/api/agent/animations/file/{asset_path:path}` | Serve `.fbx`/`.vrma` animation files safely |

### 2. Chat & Session Management (`/api/chat`)
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/chat/generate` | Direct stateless LLM response (bypasses memory & judge pipeline) |
| `POST` | `/api/chat/stream` | Direct plain-text LLM streaming |
| `GET` | `/api/chat/status` | Active chat LLM provider and model |
| `GET` | `/api/chat/sessions` | List saved conversation sessions |
| `POST` | `/api/chat/sessions` | Create a new chat session |
| `POST` | `/api/chat/sessions/migrate` | Save temporary guest messages into a persistent session |
| `PATCH` | `/api/chat/sessions/{session_id}` | Rename or update session status |
| `GET` | `/api/chat/sessions/{session_id}/messages` | Get paginated message history with turn metadata |
| `DELETE` | `/api/chat/sessions/{session_id}` | Delete a session along with its agent state and memories |

### 3. Knowledge Base / RAG (`/api/knowledge`)
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/knowledge/upload` | Upload `.pdf`, `.txt`, or `.md` files to chunk, embed, and index |
| `GET` | `/api/knowledge/` | List all indexed documents |
| `GET` | `/api/knowledge/search` | Search relevant document chunks by semantic similarity |
| `DELETE` | `/api/knowledge/{document_id}` | Delete a document and its indexed chunks |

### 4. Real-Time Voice (`/api/voice`)
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/voice/status` | Check voice pipeline status, STT/TTS configuration, and active sessions |
| `GET` | `/api/voice/references` | List available voice reference samples for speech cloning |
| `POST` | `/api/voice/offer` | Establish a WebRTC audio + DataChannel session via SDP offer/answer |
| `DELETE` | `/api/voice/sessions/{session_id}` | Close an active WebRTC voice session |

---

## Key Workflows & Core Policies

### 1. Conversation Turn Flow
Every message moves through a 4-stage pipeline:
1. **Recall Context:** Searches past conversation summaries and uploaded RAG documents relevant to the user's message.
2. **Analyze Emotion & Attitude:** Evaluates how the user feels, their attitude toward the companion, intent, and confidence score to update mood, relationship points, facial expression, and animation.
3. **Generate Reply & Call Tools:** Sends persona context, history, and shortlisted MCP tools to the selected LLM, running tool calls in a loop when real-time data or document lookups are needed.
4. **Summarize Memory:** When conversation history grows past the threshold, older turns are summarized into long-term vector memory to keep context fast and compact.

### 2. Emotion, Mood & Relationship Policy
Instead of changing everything from a single sentiment score, the system separates **Emotion** and **Attitude**:

```
User Message -> Laya Judge
  ├── Emotion Branch  ──> Companion Mood ──> Facial Expression & 3D Animation
  └── Attitude Branch ──> Rule Gate & Streaks ──> Relationship Points & Reply Tone
```

- **No Unfair Penalties:** Venting about external problems (bugs, work, fatigue) or giving constructive critique does not lower affection; empathy (`caring` mood) is triggered instead.
- **Two-Layer Affection Gate:** Relationship points only change when attitude is clearly directed at the companion with high confidence (`>= 0.80`), with gentle deltas (`+1/+2` for warm/friendly, `-1/-2` for rude/hostile).
- **Protected Streaks:** Low-confidence, neutral, or critical messages do not escalate negative streaks, and neutral turns gradually decay any active negative streak.
- **Natural 3D Expression:** Facial expressions and animations follow the companion's mood rather than being locked by relationship tier, while full-body animations respect intensity thresholds and turn cooldowns to stay natural.

### 3. Smart MCP Tool Selection
- Provides built-in tools (current time, safe math evaluation, knowledge search, web search, webpage reader) alongside external MCP servers configured in JSON.
- Before calling the main LLM, a lightweight routing step checks whether tools are actually needed and forwards only the most relevant tools for that turn.

### 4. Real-Time Voice & 3D Lip-Sync Flow
1. **Voice Activity Detection:** Microphone audio streams over WebRTC with echo cancellation; Silero VAD detects speech start/stop and interrupts ongoing AI speech immediately if the user speaks (barge-in).
2. **Streaming Recognition & Reply:** Speech-to-text emits live partial transcripts followed by the final text into the agent pipeline.
3. **Clause-by-Clause TTS:** As the LLM streams text, sentences are synthesized incrementally into audio chunks and streamed back over WebRTC.
4. **Avatar Sync:** Emotion updates, animations, and audio amplitude synchronize on the frontend so mouth movements (`visemes`), facial expressions, and 3D poses stay aligned in real time.

---

## Getting Started

### Prerequisites
- **Python 3.12**
- **Node.js 22+** and **npm**
- **Docker & Docker Compose** (PostgreSQL 16 + `pgvector`)
- **Ollama** (local embeddings / LLM) and/or a **Google Gemini API key**
- **Rust toolchain** *(optional, only needed to run or bundle the native Tauri v2 desktop app)*

### Start Database Infrastructure
```bash
docker compose up -d
```

### Configure Environment & Persona
```bash
cp backend/.env.example backend/.env
cp backend/src/agent/prompts/persona.example.txt backend/src/agent/prompts/persona.txt
```

Main settings in `backend/.env`:
```env
HOST=0.0.0.0
PORT=8000

# LLM Provider (ollama | gemini)
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=kamekichi128/qwen3-4b-instruct-2507:latest
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash

# System-1 Judge & Vector DB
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

### Run Backend & Frontend

**1. Backend:**
```bash
cd backend
pip install -r requirements.txt
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```

**2. Web / Desktop UI:**
```bash
cd desktop
npm install
npm run dev
```

*(Optional — launch native **Tauri v2** desktop app):*
```bash
cd desktop
npm run tauri dev
```

---

## Testing & Verification

- **Backend Tests:**
  ```bash
  cd backend
  python -m unittest discover -s tests -p "test_*.py" -v
  ```
- **Frontend TypeCheck & Production Build:**
  ```bash
  cd desktop
  npm run build
  ```
- **CI Pipeline:** Configured in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) to verify logging hygiene, Python unit tests, and TypeScript/Vite builds on pull requests and pushes.
