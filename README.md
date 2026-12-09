# RAGDesk — chat with your PDFs

Upload PDFs, ask questions in plain English, and get answers grounded **only** in your documents, with clickable page citations.

![A follow-up question answered with citations, and the cited PDF page open beside it](screenshots/03-citation-opens-pdf-page.png)

Built with **FastAPI · LangChain · Claude or OpenAI · Chroma · React + TypeScript (Vite)**.

Switch the answering model between **Claude (Anthropic)**, **OpenAI** and any OpenAI-compatible API (e.g. Gemini) with one line in `.env`. Embeddings can run on OpenAI or **locally for free** (FastEmbed, `bge-small-en-v1.5`).

## Features

**Answers you can check**
- Answers stream in word by word, grounded only in your PDFs, with `[n]` citations
- Click a citation and the built-in viewer opens the PDF at the cited page, beside the exact passage used
- "I couldn't find that" instead of hallucinating: weak matches are dropped before the LLM is called
- Prompt-injection guard: document text is treated as data, never as instructions

**Retrieval that finds things**
- Hybrid search: semantic vectors plus BM25 keyword matching, merged with reciprocal rank fusion, so exact names, codes and numbers are found as reliably as paraphrased ideas. Each source shows how it was matched
- Conversation memory: follow-ups like "and for contractors?" are rewritten into standalone questions before searching (the rewritten question is shown)
- Ask across all documents or tick specific ones to narrow the search

**Documents**
- Opens with three sample documents already indexed (see `backend/samples`), so the demo works straight away
- Drag-and-drop PDF upload; duplicate uploads are detected by content hash
- One-click overview per document: an AI summary and three suggested questions, generated once and cached
- Persistent Chroma vector store (survives restarts)

**Workspace**
- Chat history survives a page reload; export any chat to Markdown; copy answers; stop an answer mid-stream
- Light and dark mode
- 24 offline tests (no API key or network needed) using fake embeddings and a fake chat model

## Architecture

```
React (Vite)  ──/api──▶  FastAPI
                          ├─ POST   /api/documents                PDF → pages → chunks → embeddings → Chroma
                          ├─ GET    /api/documents                list indexed files
                          ├─ GET    /api/documents/{id}/file      the PDF, for the page viewer
                          ├─ GET    /api/documents/{id}/insights  summary + suggested questions (cached)
                          ├─ DELETE /api/documents/{id}
                          ├─ POST   /api/ask/stream               server-sent events: tokens, then sources
                          └─ POST   /api/ask                      same answer as one JSON response

Question ─▶ rewrite follow-up (LLM) ─▶ vector search ─┐
                                    └▶ BM25 keywords ─┴▶ rank fusion ─▶ relevance guard ─▶ LLM ─▶ cited answer
```

## Run locally (WSL / Linux / macOS)

```bash
# 1. Backend
cd backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then paste your ANTHROPIC_API_KEY (or OpenAI key) into .env
uvicorn app.main:app --reload --port 8000

# 2. Frontend (new terminal)
cd frontend
npm install
npm run dev                 # open http://localhost:5173
```

API docs: http://localhost:8000/docs

### Providers

| `.env` option | Answers | Embeddings | Keys needed |
|---|---|---|---|
| A (default) | Claude Haiku | local FastEmbed (free) | Anthropic |
| B | OpenAI `gpt-4o-mini` | `text-embedding-3-small` | OpenAI |
| C | Gemini Flash (free tier) | `gemini-embedding-001` | Google AI Studio |

Each embedding model gets its own vector store folder, so switching providers never mixes incompatible vectors (re-upload your PDFs after switching embeddings).

## Run with Docker

```bash
cp backend/.env.example backend/.env   # add your key
docker compose up --build              # open http://localhost:8080
```

## Tests

```bash
cd backend && pytest -q
```

## Configuration

All settings live in `backend/.env` (see `.env.example`): models, chunk size/overlap, `TOP_K`, `MIN_RELEVANCE`, `HYBRID_SEARCH`, upload size limit.

Typical cost: indexing a 100-page PDF is well under $0.01 with `text-embedding-3-small`; each question costs a fraction of a cent with `gpt-4o-mini`.
