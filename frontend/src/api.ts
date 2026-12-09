export type DocumentInfo = { id: string; name: string; pages: number; chunks: number; duplicate?: boolean };
export type Source = {
  n: number;
  document: string;
  page: number;
  score: number;
  excerpt: string;
  doc_id: string;
  match: "semantic" | "keyword" | "hybrid";
};
export type Insights = { summary: string; questions: string[] };
export type Turn = { role: "user" | "assistant"; content: string };
export type StreamEvent =
  | { type: "token"; text: string }
  | { type: "done"; answer: string; sources: Source[]; query: string; ms: number }
  | { type: "error"; message: string };

async function errorDetail(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail) && body.detail[0]?.msg) return body.detail[0].msg;
  } catch {
    /* not JSON */
  }
  return `${res.status} ${res.statusText}`;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, init);
  if (!res.ok) throw new Error(await errorDetail(res));
  return (res.status === 204 ? undefined : await res.json()) as T;
}

export const fileUrl = (docId: string, page: number) => `/api/documents/${encodeURIComponent(docId)}/file#page=${page}&navpanes=0`;

export const api = {
  health: () =>
    request<{ status: string; configured: boolean; missing: string[]; llm: string; hybrid_search: boolean; starting: boolean }>("/health"),
  listDocuments: () => request<DocumentInfo[]>("/documents"),
  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<DocumentInfo>("/documents", { method: "POST", body: form });
  },
  remove: (id: string) => request<void>(`/documents/${encodeURIComponent(id)}`, { method: "DELETE" }),
  insights: (id: string) => request<Insights>(`/documents/${encodeURIComponent(id)}/insights`),

  /** Streams the answer as server-sent events; resolves when the stream ends. */
  askStream: async (
    body: { question: string; documentIds: string[]; history: Turn[] },
    onEvent: (e: StreamEvent) => void,
    signal: AbortSignal,
  ) => {
    const res = await fetch("/api/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: body.question,
        document_ids: body.documentIds.length ? body.documentIds : null,
        history: body.history,
      }),
      signal,
    });
    if (!res.ok || !res.body) throw new Error(await errorDetail(res));
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      const frames = buffer.split("\n\n");
      buffer = frames.pop() ?? "";
      for (const frame of frames) if (frame.startsWith("data: ")) onEvent(JSON.parse(frame.slice(6)));
    }
  },
};
