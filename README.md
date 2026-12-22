# Ollama AI Auto-Router

An OpenAI-compatible semantic AI Auto-Router built with **FastAPI**, **SentenceTransformers (`all-MiniLM-L6-v2`)**, and **Ollama**. It also includes a native Windows desktop wrapper powered by `pywebview`.

It exposes a single `/v1/chat/completions` endpoint (`"model": "auto"`) that analyzes each prompt and routes it to the best local Ollama model based on:
- **Hard Capability Filters** (vision/image attachments, tool calls, context size)
- **Semantic Routing** (cosine similarity against pre-computed route embeddings in `routes.yaml`)
- **Session Affinity** (`x-session-id` header keeps multi-turn chats on the same model unless complexity jumps)
- **Automatic Failover** (falls back to the route's `fallback` model if the primary Ollama model errors)
- **Semantic Caching** (returns cached answers instantly when cosine similarity >= `0.95`)
- **Warmup & Connection Pooling** (background pre-warm of the default model, configurable `keep_alive`, and cached `/api/tags`)
- **Observability** (SQLite logging in `router_logs.db`, response headers like `x-routed-model` / `x-similarity-scores`, and a built-in dashboard at `/`)

## Default Route Configuration (`routes.yaml`)

| Tier | Model | Fallback | Purpose |
|---|---|---|---|
| `fast_tier` | `qwen3:4b` | `qwen2.5-coder:7b` | Greetings, quick Q&A, translation, short summaries |
| `coding_tier` | `qwen2.5-coder:7b` | `qwen3:4b` | Code generation, debugging, SQL, refactoring |
| `reasoning_tier` | `deepseek-r1:8b` | `qwen3:4b` | Math proofs, complex analysis, multi-step logic |
| `vision_tier` | `minicpm-v:latest` | `qwen3:4b` | Screenshots, diagrams, and image understanding (`vision_only: true`) |

*(Designed for 16 GB RAM machines running Ollama locally. Pull any other model and update `routes.yaml` anytime.)*

## Quick Start

### 1. Pull Ollama Models
```powershell
ollama pull qwen3:4b
ollama pull qwen2.5-coder:7b
ollama pull deepseek-r1:8b
ollama pull minicpm-v
```

### 2. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
For the desktop app and `.exe` build:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-desktop.txt
```

### 3. Run the Server or Desktop App
- **Web API + Dashboard**:
  ```powershell
  .\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
  ```
  Open [http://127.0.0.1:8000](http://127.0.0.1:8000) to test prompts, attach images, inspect similarity scores, and view routing logs.

- **Desktop App (native window)**:
  ```powershell
  .\.venv\Scripts\python.exe desktop_app.py
  ```

- **Build Windows `.exe` (optional)**:
  ```powershell
  .\.venv\Scripts\pyinstaller.exe --noconfirm OllamaAutoRouter.spec
  ```
  Output: `dist\OllamaAutoRouter\OllamaAutoRouter.exe`

## Use with Any OpenAI SDK
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="ollama")
resp = client.chat.completions.create(
    model="auto",
    messages=[{"role": "user", "content": "Write a Python function to merge two sorted lists."}],
)
print(resp.choices[0].message.content)
```

## API Endpoints
- `POST /v1/chat/completions` — OpenAI-compatible chat endpoint (`"model": "auto"`, streaming & non-streaming)
- `GET /v1/models` — Lists `auto` plus locally pulled Ollama models
- `POST /route` — Dry-run semantic routing returning selected tier, model, latency, and similarity scores
- `GET /health` — Ollama connectivity, available/running models, and cache count
- `GET /api/stats` — Routing summary and recent request logs
- `POST /api/cache/clear` — Clears the in-memory semantic cache
- `GET /` — Built-in web dashboard

## Running Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
