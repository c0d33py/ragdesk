import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { api, fileUrl, type DocumentInfo, type Insights, type Source, type Turn } from "./api";

type AssistantMessage = {
  role: "assistant";
  text: string;
  sources: Source[];
  /** The standalone question that was searched, when a follow-up was rewritten. */
  query?: string;
  ms?: number;
  streaming?: boolean;
};
type Message = { role: "user"; text: string } | AssistantMessage | { role: "error"; text: string };

/** What the right-hand viewer shows: a cited passage, or a document's overview. */
type Panel = { kind: "source"; source: Source } | { kind: "doc"; doc: DocumentInfo; insights?: Insights; error?: string };

const SUGGESTIONS = ["Summarize this document", "What are the key dates and deadlines?", "List the main obligations"];
const CHAT_KEY = "ragdesk.chat";
const THEME_KEY = "ragdesk.theme";
const HISTORY_TURNS = 10;
const STARTING = "Getting ready: loading the search model and sample documents…";

function loadChat(): Message[] {
  try {
    const saved: Message[] = JSON.parse(localStorage.getItem(CHAT_KEY) ?? "[]");
    return saved.map((m) => (m.role === "assistant" ? { ...m, streaming: false } : m));
  } catch {
    return [];
  }
}

function matchLabel(s: Source): string {
  const pct = `${Math.round(s.score * 100)}%`;
  return s.match === "keyword" ? "keyword match" : s.match === "hybrid" ? `${pct} + keyword` : pct;
}

function toMarkdown(messages: Message[]): string {
  return messages
    .map((m) => {
      if (m.role === "user") return `## You\n\n${m.text}`;
      if (m.role === "error") return `> Error: ${m.text}`;
      const sources = m.sources.map((s) => `- [${s.n}] ${s.document}, page ${s.page}`).join("\n");
      return `## RAGDesk\n\n${m.text}${sources ? `\n\nSources:\n${sources}` : ""}`;
    })
    .join("\n\n");
}

/** Inline markdown: **bold**, *italic*, `code`, and "[1]" markers as clickable citation chips. */
function inline(text: string, onCite: (n: number) => void): ReactNode[] {
  return text.split(/(\*\*[^*\n]+\*\*|\*[^*\s][^*\n]*\*|`[^`\n]+`|\[\d+\])/g).map((part, i) => {
    const cite = part.match(/^\[(\d+)\]$/);
    if (cite)
      return (
        <button key={i} className="cite" onClick={() => onCite(Number(cite[1]))} title={`Open source ${cite[1]}`}>
          {cite[1]}
        </button>
      );
    if (/^\*\*.+\*\*$/.test(part)) return <strong key={i}>{part.slice(2, -2)}</strong>;
    if (/^\*.+\*$/.test(part)) return <em key={i}>{part.slice(1, -1)}</em>;
    if (/^`.+`$/.test(part)) return <code key={i}>{part.slice(1, -1)}</code>;
    return <span key={i}>{part}</span>;
  });
}

// ponytail: covers what chat answers use (paragraphs, headings, bullet and numbered
// lists, inline styles). Swap in react-markdown if answers ever need tables or code blocks.
function renderAnswer(text: string, onCite: (n: number) => void): ReactNode[] {
  const blocks: ReactNode[] = [];
  let list: { ordered: boolean; items: string[] } | null = null;
  const flush = () => {
    if (!list) return;
    const items = list.items.map((item, i) => <li key={i}>{inline(item, onCite)}</li>);
    blocks.push(list.ordered ? <ol key={blocks.length}>{items}</ol> : <ul key={blocks.length}>{items}</ul>);
    list = null;
  };
  for (const line of text.split("\n")) {
    const item = line.match(/^\s*(?:([-*•])|\d+[.)])\s+(.*)$/);
    if (item) {
      const ordered = !item[1];
      if (list && list.ordered !== ordered) flush();
      list ??= { ordered, items: [] };
      list.items.push(item[2]);
      continue;
    }
    flush();
    const heading = line.match(/^#{1,6}\s+(.*)$/);
    if (heading) blocks.push(<p key={blocks.length}><strong>{inline(heading[1], onCite)}</strong></p>);
    else if (line.trim()) blocks.push(<p key={blocks.length}>{inline(line, onCite)}</p>);
  }
  flush();
  return blocks;
}

export default function App() {
  const [docs, setDocs] = useState<DocumentInfo[]>([]);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [messages, setMessages] = useState<Message[]>(loadChat);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [panel, setPanel] = useState<Panel | null>(null);
  const [dragging, setDragging] = useState(false);
  const [model, setModel] = useState("");
  const [hybrid, setHybrid] = useState(false);
  const [theme, setTheme] = useState(
    () => localStorage.getItem(THEME_KEY) ?? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"),
  );
  const fileInput = useRef<HTMLInputElement>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => {
    let alive = true;
    (async () => {
      // On a first start the server is still indexing its sample PDFs: keep refreshing until it is done.
      for (;;) {
        const h = await api.health();
        if (!alive) return;
        setModel(h.llm);
        setHybrid(h.hybrid_search);
        if (!h.configured) setNotice(`${h.missing.join(", ")} is not set on the server. Add it to backend/.env and restart.`);
        else setNotice((n) => (h.starting ? (n ?? STARTING) : n === STARTING ? null : n));
        await api.listDocuments().then(setDocs).catch(() => {});
        if (!h.starting || !h.configured) return;
        await new Promise((r) => setTimeout(r, 3000));
      }
    })().catch(() => setNotice("Can't reach the API. Is the backend running on port 8000?"));
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  useEffect(() => {
    if (!busy) localStorage.setItem(CHAT_KEY, JSON.stringify(messages));
  }, [messages, busy]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem(THEME_KEY, theme);
  }, [theme]);

  async function upload(files: FileList | null) {
    for (const file of Array.from(files ?? [])) {
      setUploading(file.name);
      try {
        const doc = await api.upload(file);
        setDocs(await api.listDocuments());
        setNotice(doc.duplicate ? `${file.name} was already indexed.` : `Indexed ${file.name}: ${doc.pages} pages, ${doc.chunks} chunks.`);
      } catch (e) {
        setNotice(`${file.name}: ${(e as Error).message}`);
      }
    }
    setUploading(null);
    if (fileInput.current) fileInput.current.value = "";
  }

  async function remove(doc: DocumentInfo) {
    await api.remove(doc.id);
    setDocs((d) => d.filter((x) => x.id !== doc.id));
    setSelected((s) => {
      const next = new Set(s);
      next.delete(doc.id);
      return next;
    });
    setPanel((p) => (p && (p.kind === "doc" ? p.doc.id : p.source.doc_id) === doc.id ? null : p));
  }

  function toggle(id: string) {
    setSelected((s) => {
      const next = new Set(s);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  function openOverview(doc: DocumentInfo) {
    setPanel({ kind: "doc", doc });
    const fill = (extra: Partial<Panel>) =>
      setPanel((p) => (p?.kind === "doc" && p.doc.id === doc.id ? ({ ...p, ...extra } as Panel) : p));
    api.insights(doc.id)
      .then((insights) => fill({ insights }))
      .catch((e) => fill({ error: (e as Error).message }));
  }

  /** Applies a change to the answer being written (the last message). */
  function patchAnswer(change: (a: AssistantMessage) => AssistantMessage) {
    setMessages((m) => {
      const last = m[m.length - 1];
      return last?.role === "assistant" ? [...m.slice(0, -1), change(last)] : m;
    });
  }

  async function ask(text: string, documentIds: string[] = [...selected]) {
    const q = text.trim();
    if (q.length < 3 || busy) return;
    const history: Turn[] = messages
      .filter((m) => m.role !== "error" && m.text)
      .slice(-HISTORY_TURNS)
      .map((m) => ({ role: m.role as Turn["role"], content: m.text.slice(0, 8000) }));
    setQuestion("");
    setMessages((m) => [...m, { role: "user", text: q }, { role: "assistant", text: "", sources: [], streaming: true }]);
    setBusy(true);
    const controller = new AbortController();
    abort.current = controller;
    try {
      await api.askStream(
        { question: q, documentIds, history },
        (e) => {
          if (e.type === "token") patchAnswer((a) => ({ ...a, text: a.text + e.text }));
          else if (e.type === "done")
            patchAnswer((a) => ({ ...a, text: e.answer, sources: e.sources, query: e.query, ms: e.ms, streaming: false }));
          else throw new Error(e.message);
        },
        controller.signal,
      );
    } catch (e) {
      if (controller.signal.aborted) patchAnswer((a) => ({ ...a, text: a.text || "Stopped." }));
      else setMessages((m) => [...m.slice(0, -1), { role: "error", text: (e as Error).message }]);
    } finally {
      patchAnswer((a) => ({ ...a, streaming: false }));
      setBusy(false);
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    ask(question);
  }

  function exportChat() {
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([toMarkdown(messages)], { type: "text/markdown" }));
    link.download = "ragdesk-chat.md";
    link.click();
    URL.revokeObjectURL(link.href);
  }

  const scope = selected.size ? `${selected.size} selected document${selected.size > 1 ? "s" : ""}` : "all documents";
  const panelDocId = panel && (panel.kind === "doc" ? panel.doc.id : panel.source.doc_id);
  const panelPage = panel?.kind === "source" ? panel.source.page : 1;

  return (
    <div className={`layout ${panel ? "with-viewer" : ""}`}>
      <aside className="sidebar">
        <div className="brand">
          <span className="logo">R</span>
          <div>
            <h1>RAGDesk</h1>
            <p>Chat with your PDFs</p>
          </div>
        </div>

        <div
          className={`dropzone ${dragging ? "drag" : ""}`}
          onClick={() => fileInput.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            upload(e.dataTransfer.files);
          }}
        >
          <input ref={fileInput} type="file" accept="application/pdf" multiple hidden onChange={(e) => upload(e.target.files)} />
          {uploading ? (
            <span>
              <span className="spinner" /> Indexing {uploading}…
            </span>
          ) : (
            <span>
              <strong>Upload PDFs</strong>
              <br />
              drop here or click to browse
            </span>
          )}
        </div>

        <h2>Documents ({docs.length})</h2>
        {docs.length === 0 && <p className="muted">No documents yet.</p>}
        <ul className="docs">
          {docs.map((d) => (
            <li key={d.id} className={selected.has(d.id) ? "active" : ""}>
              <label>
                <input type="checkbox" checked={selected.has(d.id)} onChange={() => toggle(d.id)} />
                <span className="docname" title={d.name}>
                  {d.name}
                </span>
              </label>
              <span className="meta">
                {d.pages}p · {d.chunks} chunks ·{" "}
                <button className="link" onClick={() => openOverview(d)}>
                  Overview
                </button>
              </span>
              <button className="icon" onClick={() => remove(d)} aria-label={`Delete ${d.name}`}>
                ×
              </button>
            </li>
          ))}
        </ul>
        <p className="muted small">Tick documents to limit answers to them. Otherwise all are searched.</p>
        {model && (
          <p className="muted small">
            Answers by {model}
            {hybrid && " · hybrid search"}
          </p>
        )}
      </aside>

      <main className="chat">
        <div className="toolbar">
          <button onClick={() => setMessages([])} disabled={busy || !messages.length}>
            New chat
          </button>
          <button onClick={exportChat} disabled={busy || !messages.length}>
            Export
          </button>
          <button onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>{theme === "dark" ? "Light" : "Dark"} mode</button>
        </div>

        {notice && (
          <div className="notice" role="status">
            {notice}
            <button className="icon" onClick={() => setNotice(null)} aria-label="Dismiss">
              ×
            </button>
          </div>
        )}

        <div className="messages">
          {messages.length === 0 && (
            <div className="empty">
              <h2>Ask anything about your documents</h2>
              <p>Answers come only from your PDFs, with page citations you can open.</p>
              <div className="suggestions">
                {SUGGESTIONS.map((s) => (
                  <button key={s} onClick={() => ask(s)} disabled={!docs.length}>
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((m, i) => {
            if (m.role !== "assistant")
              return (
                <div key={i} className={`msg ${m.role}`}>
                  <div className="bubble">{m.text}</div>
                </div>
              );
            const open = (s?: Source) => s && setPanel({ kind: "source", source: s });
            const asked = messages[i - 1]?.text;
            return (
              <div key={i} className="msg assistant">
                {m.streaming && !m.text ? (
                  <div className="bubble typing">
                    <span />
                    <span />
                    <span />
                  </div>
                ) : (
                  <div className="bubble md">{renderAnswer(m.text, (n) => open(m.sources.find((s) => s.n === n)))}</div>
                )}
                {m.sources.length > 0 && (
                  <div className="sources">
                    {m.sources.map((s) => (
                      <div key={s.n} className={`source ${panel?.kind === "source" && panel.source === s ? "open" : ""}`}>
                        <button onClick={() => open(s)} title="Open this page">
                          <span className="num">{s.n}</span>
                          <span className="docname">{s.document}</span>
                          <span className="page">p.{s.page}</span>
                          <span className="score">{matchLabel(s)}</span>
                        </button>
                      </div>
                    ))}
                  </div>
                )}
                {!m.streaming && (
                  <p className="muted small answer-meta">
                    <button className="link" onClick={() => navigator.clipboard.writeText(m.text)}>
                      Copy
                    </button>
                    {m.ms != null && ` · ${(m.ms / 1000).toFixed(1)}s`}
                    {m.query && m.query !== asked && ` · searched: “${m.query}”`}
                  </p>
                )}
              </div>
            );
          })}
          <div ref={bottom} />
        </div>

        <form className="composer" onSubmit={onSubmit}>
          <input
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder={docs.length ? `Ask about ${scope}…` : "Upload a PDF to start"}
            disabled={!docs.length || busy}
            maxLength={1000}
          />
          {busy ? (
            <button type="button" onClick={() => abort.current?.abort()}>
              Stop
            </button>
          ) : (
            <button type="submit" disabled={!docs.length || question.trim().length < 3}>
              Ask
            </button>
          )}
        </form>
      </main>

      {panel && panelDocId && (
        <aside className="viewer">
          <div className="viewer-head">
            <div>
              <h2>{panel.kind === "doc" ? panel.doc.name : panel.source.document}</h2>
              <p className="muted small">
                {panel.kind === "doc" ? `${panel.doc.pages} pages · overview` : `Page ${panel.source.page} · source ${panel.source.n} · ${matchLabel(panel.source)}`}
              </p>
            </div>
            <button className="icon" onClick={() => setPanel(null)} aria-label="Close viewer">
              ×
            </button>
          </div>

          {panel.kind === "source" && <blockquote className="excerpt">{panel.source.excerpt}</blockquote>}

          {panel.kind === "doc" && (
            <div className="overview">
              {panel.error ? (
                <p className="muted">Couldn't write a summary: {panel.error}</p>
              ) : !panel.insights ? (
                <p className="muted">
                  <span className="spinner" /> Writing summary…
                </p>
              ) : (
                <>
                  <p>{panel.insights.summary}</p>
                  <div className="suggestions">
                    {panel.insights.questions.map((q) => (
                      <button key={q} onClick={() => ask(q, [panel.doc.id])} disabled={busy}>
                        {q}
                      </button>
                    ))}
                  </div>
                </>
              )}
            </div>
          )}

          {docs.some((d) => d.id === panelDocId) ? (
            // The key remounts the frame: browsers ignore a change to only the #page part.
            <iframe key={`${panelDocId}:${panelPage}`} src={fileUrl(panelDocId, panelPage)} title={`PDF, page ${panelPage}`} />
          ) : (
            <p className="muted">This document was deleted, so its pages can't be shown.</p>
          )}
        </aside>
      )}
    </div>
  );
}
