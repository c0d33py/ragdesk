from app.rag import NO_ANSWER

from .conftest import make_pdf


def test_ingest_and_list(make_rag, handbook_pdf):
    rag = make_rag(["x"])
    doc = rag.ingest_pdf("handbook.pdf", handbook_pdf)
    assert doc["name"] == "handbook.pdf"
    assert doc["pages"] == 3
    assert doc["chunks"] >= 3
    assert doc["duplicate"] is False
    assert [d["name"] for d in rag.list_documents()] == ["handbook.pdf"]


def test_duplicate_upload_is_not_reindexed(make_rag, handbook_pdf):
    rag = make_rag(["x"])
    first = rag.ingest_pdf("handbook.pdf", handbook_pdf)
    second = rag.ingest_pdf("handbook.pdf", handbook_pdf)
    assert second["duplicate"] is True
    assert second["chunks"] == first["chunks"]


def test_retrieval_finds_the_right_page(make_rag, handbook_pdf):
    rag = make_rag(["x"])
    rag.ingest_pdf("handbook.pdf", handbook_pdf)
    hits = rag.retrieve("How many days of annual leave do employees get?")
    assert hits
    top_doc, _ = hits[0]
    assert top_doc.metadata["page"] == 2  # 1-based page numbers


def test_answer_returns_only_cited_sources(make_rag, handbook_pdf):
    rag = make_rag(["Employees receive 24 days of annual leave [1]."])
    rag.ingest_pdf("handbook.pdf", handbook_pdf)
    result = rag.ask("How many days of annual leave do employees receive?")
    assert "24 days" in result.answer
    assert [s.n for s in result.sources] == [1]
    assert result.sources[0].page == 2


def test_off_topic_question_short_circuits_without_calling_llm(make_rag, handbook_pdf):
    rag = make_rag([])  # LLM would raise if called
    rag.ingest_pdf("handbook.pdf", handbook_pdf)
    result = rag.ask("Quantum chromodynamics gluon xylophone zebra")
    assert result.answer == NO_ANSWER
    assert result.sources == []


def test_filter_by_document(make_rag, handbook_pdf):
    rag = make_rag(["See [1]."])
    hb = rag.ingest_pdf("handbook.pdf", handbook_pdf)
    other = rag.ingest_pdf("menu.pdf", make_pdf(["Cafe menu\nAnnual leave soup costs five dollars."]))
    hits = rag.retrieve("annual leave", doc_ids=[other["id"]])
    assert hits and all(d.metadata["doc_id"] == other["id"] for d, _ in hits)
    assert hb["id"] != other["id"]


def test_delete_document(make_rag, handbook_pdf):
    rag = make_rag(["x"])
    doc = rag.ingest_pdf("handbook.pdf", handbook_pdf)
    assert rag.delete_document(doc["id"]) is True
    assert rag.list_documents() == []
    assert rag.delete_document(doc["id"]) is False


def test_keyword_search_finds_exact_codes_embeddings_miss(make_rag):
    rag = make_rag(["x"])
    rag.ingest_pdf("invoices.pdf", make_pdf(["Catering order for the spring party.", "Reference 90210 was paid in March."]))
    # The test embeddings ignore digits, so only the keyword half of hybrid search can find this.
    hits = rag.retrieve("90210")
    assert [d.metadata["page"] for d, _ in hits] == [2]
    assert hits[0][0].metadata["match"] == "keyword"

    rag.settings.hybrid_search = False
    assert rag.retrieve("90210") == []


def test_chunk_found_by_both_searches_is_marked_hybrid(make_rag, handbook_pdf):
    rag = make_rag(["x"])
    rag.ingest_pdf("handbook.pdf", handbook_pdf)
    top, score = rag.retrieve("How many days of annual leave do employees get?")[0]
    assert top.metadata["match"] == "hybrid" and score > 0


def test_one_shared_common_word_is_not_a_keyword_match(make_rag, handbook_pdf):
    rag = make_rag([])  # LLM would raise if called
    rag.ingest_pdf("handbook.pdf", handbook_pdf)
    assert rag.ask("Company cryptocurrency blockchain dividends").answer == NO_ANSWER


def test_follow_up_is_rewritten_using_history(make_rag, handbook_pdf):
    rag = make_rag(["How many days of annual leave carry over?", "Up to 5 days carry over [1]."])
    rag.ingest_pdf("handbook.pdf", handbook_pdf)
    history = [
        {"role": "user", "content": "How many days of annual leave do employees get?"},
        {"role": "assistant", "content": "24 days [1]."},
    ]
    result = rag.ask("and how many carry over?", history=history)
    assert result.query == "How many days of annual leave carry over?"
    assert "5 days" in result.answer and result.sources[0].page == 2


def test_stream_yields_tokens_then_done(make_rag, handbook_pdf):
    rag = make_rag(["24 days [1]."])
    rag.ingest_pdf("handbook.pdf", handbook_pdf)
    events = list(rag.stream("How many days of annual leave do employees get?"))
    assert len(events) > 2 and all(e["type"] == "token" for e in events[:-1])
    done = events[-1]
    assert done["type"] == "done"
    assert "".join(e["text"] for e in events[:-1]) == done["answer"] == "24 days [1]."
    assert done["sources"][0]["doc_id"] and done["query"]


def test_insights_are_generated_once_and_cached(make_rag, handbook_pdf):
    rag = make_rag(['```json\n{"summary": "Acme policies.", "questions": ["How much leave?", "Remote days?"]}\n```'])
    doc = rag.ingest_pdf("handbook.pdf", handbook_pdf)
    first = rag.insights(doc["id"])
    assert first == {"summary": "Acme policies.", "questions": ["How much leave?", "Remote days?"]}
    rag.llm.responses = []  # a second LLM call would now fail
    assert rag.insights(doc["id"]) == first
    assert rag.insights("missing") is None
    rag.delete_document(doc["id"])
    assert not list(rag.settings.uploads_dir.iterdir())


def test_samples_are_indexed_once_and_stay_deleted(make_rag, handbook_pdf, tmp_path):
    folder = tmp_path / "samples"
    folder.mkdir()
    (folder / "handbook.pdf").write_bytes(handbook_pdf)
    rag = make_rag(["x"])
    assert rag.seed_samples(folder) == ["handbook.pdf"]
    rag.delete_document(rag.list_documents()[0]["id"])
    assert rag.seed_samples(folder) == [] and rag.list_documents() == []
