import json
import logging
import threading
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Literal

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .rag import RagService

settings = get_settings()
log = logging.getLogger("ragdesk")
_starting = threading.Event()


def _warm_up():
    """Load the models and, on first run, the sample PDFs before anyone has to wait for them."""
    try:
        rag = get_rag()
        if settings.seed_samples and (loaded := rag.seed_samples(settings.samples_dir)):
            log.info("Indexed sample documents: %s", ", ".join(loaded))
    except HTTPException as e:
        log.warning("Not ready: %s", e.detail)  # an API key is missing; /api/health says which
    except Exception:
        log.exception("Start-up preparation failed")
    finally:
        _starting.clear()


@asynccontextmanager
async def lifespan(_: FastAPI):
    _starting.set()
    threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(title="RAGDesk", version="1.0.0", description="Chat with your PDFs, with page citations.", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


def build_embeddings(s: Settings):
    if s.embedding_provider == "local":
        from langchain_community.embeddings import FastEmbedEmbeddings

        return FastEmbedEmbeddings(model_name=s.local_embedding_model)
    from langchain_openai import OpenAIEmbeddings

    base_url = s.openai_base_url or None
    return OpenAIEmbeddings(
        model=s.embedding_model,
        api_key=s.openai_api_key,
        base_url=base_url,
        # Send plain text, not OpenAI tiktoken ids, so other providers work too.
        check_embedding_ctx_length=base_url is None,
    )


def build_llm(s: Settings):
    if s.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=s.anthropic_model, max_tokens=1024, api_key=s.anthropic_api_key)
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=s.chat_model, temperature=0, api_key=s.openai_api_key, base_url=s.openai_base_url or None)


@lru_cache
def _build_rag() -> RagService:
    s: Settings = get_settings()
    if missing := s.missing_keys():
        raise HTTPException(503, f"{', '.join(missing)} is not set. Add it to backend/.env and restart.")
    return RagService(s, embeddings=build_embeddings(s), llm=build_llm(s))


_rag_lock = threading.Lock()


def get_rag() -> RagService:
    # lru_cache doesn't lock while computing: concurrent first requests would
    # build two Chroma clients at once and race inside chromadb (KeyError).
    with _rag_lock:
        return _build_rag()


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    document_ids: list[str] | None = None
    # Earlier turns of this chat, so follow-up questions can be understood.
    history: list[Turn] = Field(default_factory=list, max_length=40)

    def turns(self) -> list[dict]:
        return [t.model_dump() for t in self.history]


class SourceOut(BaseModel):
    n: int
    document: str
    page: int
    score: float
    excerpt: str
    doc_id: str
    match: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
    query: str


@app.get("/api/health")
def health():
    s = get_settings()
    return {
        "status": "ok",
        "configured": not s.missing_keys(),
        "missing": s.missing_keys(),
        "llm": s.anthropic_model if s.llm_provider == "anthropic" else s.chat_model,
        "hybrid_search": s.hybrid_search,
        # True while models and first-run sample documents are still loading.
        "starting": _starting.is_set(),
    }


@app.get("/api/documents")
def list_documents(rag: RagService = Depends(get_rag)):
    return rag.list_documents()


@app.post("/api/documents", status_code=201)
async def upload_document(file: UploadFile = File(...), rag: RagService = Depends(get_rag)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(415, "Only PDF files are supported.")
    content = await file.read()
    if len(content) > get_settings().max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {get_settings().max_upload_mb} MB.")
    if not content.startswith(b"%PDF"):
        raise HTTPException(415, "That file is not a valid PDF.")
    try:
        return rag.ingest_pdf(file.filename, content)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.delete("/api/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str, rag: RagService = Depends(get_rag)):
    if not rag.delete_document(doc_id):
        raise HTTPException(404, "Document not found.")


@app.get("/api/documents/{doc_id}/file")
def document_file(doc_id: str, rag: RagService = Depends(get_rag)):
    path = rag.pdf_path(doc_id)
    if not path:
        raise HTTPException(404, "Document not found.")
    return FileResponse(path, media_type="application/pdf", content_disposition_type="inline")


@app.get("/api/documents/{doc_id}/insights")
def document_insights(doc_id: str, rag: RagService = Depends(get_rag)):
    insights = rag.insights(doc_id)
    if insights is None:
        raise HTTPException(404, "Document not found.")
    return insights


@app.post("/api/ask", response_model=AskResponse)
def ask(body: AskRequest, rag: RagService = Depends(get_rag)):
    result = rag.ask(body.question, body.document_ids, body.turns())
    return AskResponse(answer=result.answer, sources=[SourceOut(**vars(s)) for s in result.sources], query=result.query)


@app.post("/api/ask/stream")
def ask_stream(body: AskRequest, rag: RagService = Depends(get_rag)):
    """Server-sent events: `token` events as the answer is written, then `done` with sources."""

    def events():
        try:
            for event in rag.stream(body.question, body.document_ids, body.turns()):
                yield f"data: {json.dumps(event)}\n\n"
        except Exception as e:  # the response has started, so report the failure in-stream
            log.exception("ask failed")
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        # X-Accel-Buffering stops nginx from holding tokens back until the answer is complete.
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
