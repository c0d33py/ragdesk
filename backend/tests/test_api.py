def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_upload_list_ask_delete(client, handbook_pdf):
    r = client.post("/api/documents", files={"file": ("handbook.pdf", handbook_pdf, "application/pdf")})
    assert r.status_code == 201, r.text
    doc_id = r.json()["id"]

    assert [d["id"] for d in client.get("/api/documents").json()] == [doc_id]

    r = client.post("/api/ask", json={"question": "How many days of annual leave do employees get?"})
    assert r.status_code == 200
    body = r.json()
    assert "24 days" in body["answer"]
    assert body["sources"][0]["page"] == 2
    assert body["sources"][0]["document"] == "handbook.pdf"

    assert client.delete(f"/api/documents/{doc_id}").status_code == 204
    assert client.get("/api/documents").json() == []


def test_rejects_non_pdf(client):
    r = client.post("/api/documents", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_rejects_fake_pdf(client):
    r = client.post("/api/documents", files={"file": ("x.pdf", b"not a pdf", "application/pdf")})
    assert r.status_code == 415


def test_question_validation(client):
    assert client.post("/api/ask", json={"question": "hi"}).status_code == 422


def test_stream_pdf_file_and_insights(client, handbook_pdf):
    import json

    doc_id = client.post("/api/documents", files={"file": ("handbook.pdf", handbook_pdf, "application/pdf")}).json()["id"]

    r = client.post("/api/ask/stream", json={"question": "How many days of annual leave do employees get?"})
    assert r.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
    assert events[-1]["type"] == "done" and "24 days" in events[-1]["answer"]
    assert events[-1]["sources"][0]["page"] == 2

    r = client.get(f"/api/documents/{doc_id}/file")
    assert r.status_code == 200 and r.content == handbook_pdf
    assert client.get("/api/documents/nope/file").status_code == 404
    assert client.get("/api/documents/nope/insights").status_code == 404


def test_stream_reports_llm_failure_as_event(make_rag, handbook_pdf):
    import json

    from app import main

    rag = make_rag([])  # the chat model fails when called
    rag.ingest_pdf("handbook.pdf", handbook_pdf)
    main.app.dependency_overrides[main.get_rag] = lambda: rag
    try:
        from fastapi.testclient import TestClient

        r = TestClient(main.app).post("/api/ask/stream", json={"question": "How many days of annual leave?"})
    finally:
        main.app.dependency_overrides.clear()
    assert json.loads(r.text.splitlines()[-2][6:])["type"] == "error"
