"""Offline test fixtures: no network, no OpenAI key needed."""

import hashlib
import math
import re

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from app import main
from app.config import Settings
from app.rag import RagService


class BagOfWordsEmbeddings(Embeddings):
    """Hashing bag-of-words vectors, so related text really is closer."""

    dim = 256

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for word in re.findall(r"[a-z]{3,}", text.lower()):
            v[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def make_pdf(pages: list[str]) -> bytes:
    import io

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    for text in pages:
        y = 800
        for line in text.split("\n"):
            c.drawString(50, y, line)
            y -= 16
        c.showPage()
    c.save()
    return buf.getvalue()


@pytest.fixture
def handbook_pdf() -> bytes:
    return make_pdf(
        [
            "Acme Employee Handbook\nWelcome to Acme. This handbook covers company policies.",
            "Leave policy\nEmployees receive 24 days of annual leave per year.\nUnused leave carries over up to 5 days.",
            "Remote work\nStaff may work remotely three days per week with manager approval.",
        ]
    )


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(openai_api_key="test", data_dir=tmp_path, chunk_size=300, chunk_overlap=0)


@pytest.fixture
def make_rag(settings):
    def _make(responses: list[str]) -> RagService:
        return RagService(settings, BagOfWordsEmbeddings(), FakeListChatModel(responses=responses))

    return _make


@pytest.fixture
def client(make_rag):
    rag = make_rag(["Employees get 24 days of annual leave per year [1]."])
    main.app.dependency_overrides[main.get_rag] = lambda: rag
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()
