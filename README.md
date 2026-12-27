# Cross-Modal Memory Orchestrator

A zero-dependency Python 3.9+ multimodal AI assistant (`chat`, `image`, `video`, `voice`) backed by a shared, typed long-term memory store. Preferences, visual styles, and constraints learned in one modality are governed by category and injected automatically into downstream text, image, and video generation prompts without leaking personal identity or internal file metadata.

---

## Problem Statement

Stateless multimodal assistants force users to repeat aesthetic preferences, negative constraints, and context every time they switch between chat, image generation, and video generation. Conversely, naive "dump everything into the prompt" memory injection leaks personal names (`Taylor`), locations, and internal file IDs into image/video diffusion models—corrupting visual outputs and violating privacy boundaries.

**Cross-Modal Memory Orchestrator** solves both problems in pure Python standard library:
1. **Typed Memory Governance** classifies every extracted fact into `identity`, `visual_style`, `constraint`, or `domain_fact` and restricts visual prompt enrichment strictly to `visual_style` and `constraint` scopes.
2. **Unified Hybrid Routing** dispatches `Auto`, `Chat`, `Image`, `Video`, and `Voice` requests across Cloudflare Workers AI, Hugging Face ZeroGPU (LTX-Video-Distilled), and local Ollama fallback.
3. **Transparent Memory Injection & Telemetry** returns `raw_prompt`, `enriched_prompt`, `used_memories`, `provider`, and `latency_ms` on every turn.

---

## System Architecture

```text
+-----------------------------------------------------------------------------+
|                        Three-Zone Browser UI (static/index.html)            |
|  [Sidebar: Profile, Chats, Memory Inspector] | [Unified Stream + Telemetry] |
|  [Composer: Auto / Chat / Image / Video + Mic (SpeechRecognition / STT) ]   |
+--------------------------------------+--------------------------------------+
                                       | HTTP/JSON + Byte-Range /media/*
                                       v
+-----------------------------------------------------------------------------+
|                 ThreadingHTTPServer (web.py, zero dependencies)             |
|  POST /api/auto   POST /api/chat   POST /api/image   POST /api/video        |
|  GET  /api/video/{job_id}   POST /api/transcribe   GET/HEAD/Range /media/*  |
|  GET  /api/memories   DELETE /api/memories/{id}   POST /api/forget          |
+--------------------------------------+--------------------------------------+
                                       |
                                       v
+-----------------------------------------------------------------------------+
|                  Shared Memory Middleware (agent.py)                        |
|  +---------------------------+      +------------------------------------+  |
|  | MemoryStore (data/*.json) |<---->| Agent.enrich_prompt()              |  |
|  | - Atomic temp+replace     |      | - Filters visual_style + constraint|  |
|  | - Typed category tagging  |      | - Blocks identity/PII & media logs |  |
|  +---------------------------+      +------------------------------------+  |
|  | Agent.route_intent()      |      | VideoJobManager (daemon threads)   |  |
|  | - chat | image | video    |      | - pending -> running -> completed  |  |
|  +---------------------------+      +------------------------------------+  |
+----+-------------------------+--------------------------+-------------------+
     |                         |                          |
     v                         v                          v
+------------------+  +--------------------+  +-------------------------------+
| Cloudflare AI    |  | Hugging Face Space |  | Local Ollama Fallback         |
| - Llama 3.1 8B   |  | - LTX Video        |  | - qwen3.5:2b (when CF keys    |
| - FLUX.1 Schnell |  |   Distilled (SSE)  |  |   are absent)                 |
| - Whisper STT    |  | - DEMO_FALLBACK    |  |                               |
+------------------+  +--------------------+  +-------------------------------+
```

---

## Typed Memory Governance

Every fact saved in `MemoryStore` (`data/<user>.json`) is tagged with a `category` by `classify_memory(text)` and governed across modalities:

| Category | Example Memory | Injected into Chat? | Injected into Image / Video? |
| :--- | :--- | :---: | :---: |
| `identity` | `"The user's name is Taylor."` | Yes | **No** (PII-filtered) |
| `visual_style` | `"The user loves cyberpunk neon watercolor style."` | Yes | **Yes** |
| `constraint` | `"The user wants no text in generated images."` | Yes | **Yes** |
| `domain_fact` | `"The user plays chess on weekends."` | Yes | **No** |

---

## Zero-Dependency Hybrid Routing Stack

Built exclusively on the Python 3.9+ standard library (`http.server`, `urllib.request`, `threading`, `json`, `tempfile`, `re`, `os`, `time`):

- **Chat & Fact Extraction**: `@cf/meta/llama-3.1-8b-instruct` via Cloudflare Workers AI when `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` are set; falls back automatically to local Ollama (`qwen3.5:2b` or `MODEL`).
- **Image Generation**: `@cf/black-forest-labs/flux-1-schnell` via Cloudflare Workers AI, saved atomically to `data/media/<uuid>.<ext>`.
- **Async Video Generation**: Background `VideoJobManager` calling `Lightricks/ltx-video-distilled` (`/gradio_api/info` + `/gradio_api/call/text_to_video` + SSE stream) with `DEMO_FALLBACK=true` support to serve a cached `.mp4` from `data/media/` if ZeroGPU rate-limits or times out.
- **Voice Input & TTS**: Browser `SpeechRecognition` with `MediaRecorder` + `POST /api/transcribe` (`@cf/openai/whisper`) fallback, plus `window.speechSynthesis` Auto-Speak.

---

## API Endpoint Reference

| Method & Path | Purpose | Key Response Fields |
| :--- | :--- | :--- |
| `GET /` | Serve the three-zone web UI | HTML (`static/index.html`) |
| `POST /api/auto` | Intent-routed chat, image, or video | `modality`, `provider`, `latency_ms`, modality payload |
| `POST /api/chat` | Conversational turn + fact extraction | `answer`, `learned`, `provider`, `latency_ms` |
| `POST /api/image` | Memory-enriched FLUX image generation | `url`, `raw_prompt`, `enriched_prompt`, `used_memories`, `provider`, `latency_ms` |
| `POST /api/video` | Queue async LTX-Video generation job | `job_id`, `status`, `raw_prompt`, `enriched_prompt`, `used_memories`, `provider`, `latency_ms` |
| `GET /api/video/{job_id}` | Poll background video job status | `job_id`, `status`, `url`, `filename`, `error` |
| `POST /api/transcribe` | Server-side Whisper STT fallback | `text`, `provider`, `latency_ms` |
| `GET /api/memories?user=` | List stored long-term memories | `memories`, `model` |
| `DELETE /api/memories/{id}?user=` | Delete a single memory entry | `deleted` |
| `POST /api/forget` | Clear all memories for a user | `ok` |
| `GET / HEAD /media/{filename}` | Serve media with HTTP `Range` (`206`) | Media bytes (`Accept-Ranges: bytes`) |

---

## Measured Benchmarks & Tests

### Quantitative Evaluation (`python3 eval_memory.py`)

```text
Cross-Modal Memory Evaluation (offline mode, 20 scenarios)
------------------------------------------------------------------------
Metric                         Score                             Value
------------------------------------------------------------------------
Fact Extraction Precision      5/5 (4/4 facts)                  100.0%
Fact Extraction Recall         4/4 expected facts               100.0%
Cross-Modal Visual Recall      5/5                              100.0%
PII Leakage Rate               0/5 leaked                         0.0%
Intent Routing Accuracy        5/5                              100.0%
------------------------------------------------------------------------
```

These are deterministic offline fixture scores, not live model quality. The extraction scorer uses one-to-one keyword matches; see the [synthetic audit report](docs/reliability/sample-audit.md) and [client audit template](docs/reliability/client-audit-template.md). Run `python3 audit_reliability.py --check` for ten scorer cases; `--format html` exports a browser-readable report. No provider calls are made in this audit.

### Unit Test Suite (`python3 -m unittest -v`)

- Run `python3 -m unittest -v` for offline tests with mocked HTTP and providers; CI verifies the audit report.

---

## Setup & Running

1. **Configure `.env`** in the repository root:

```dotenv
CLOUDFLARE_ACCOUNT_ID=your_cloudflare_account_id
CLOUDFLARE_API_TOKEN=your_cloudflare_api_token
HF_TOKEN=your_huggingface_token
DEMO_FALLBACK=true
```

- Leave `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` empty to run chat against local Ollama (`ollama serve`).
- Set `DEMO_FALLBACK=true` during live demos so video requests fall back to a cached `.mp4` in `data/media/` if Hugging Face ZeroGPU quota is exhausted.

2. **Start the web server**:

```bash
python3 web.py
```

Open `http://127.0.0.1:8000` in your browser.

3. **Run the CLI or verification suites**:

```bash
python3 cli.py                  # Terminal chat REPL
python3 -m unittest -v          # 25 offline unit tests
python3 eval_memory.py          # 20-scenario quantitative benchmark
python3 eval_memory.py --live   # Live evaluation against Cloudflare Workers AI
```

---

## Repository Layout

- `agent.py` — Core `Agent`, `MemoryStore`, typed memory classifier, Cloudflare/Ollama/Hugging Face providers, and `VideoJobManager`
- `web.py` — Zero-dependency `ThreadingHTTPServer` with `/api/*` routes and `HEAD`/`Range` media serving
- `static/index.html` — Three-zone ChatGPT-style UI with Memory Inspector, inline media players, voice controls, and telemetry
- `cli.py` — Terminal REPL client
- `test_agent.py` — Offline unit test suite (25 tests)
- `eval_memory.py` — Quantitative 20-scenario evaluation suite
- `archive/code.ipynb` — Archived LangGraph reference notebook
