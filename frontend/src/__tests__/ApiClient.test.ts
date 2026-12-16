import { describe, it, expect, vi, afterEach } from "vitest";
import { studyApi } from "@/services/api";

describe("StudyApiClient contract verification", () => {
  const originalFetch = global.fetch;

  afterEach(() => {
    global.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  it("posts exact ChatRequest JSON payload for non-streaming sendChat", async () => {
    const fetchMock = vi.fn(async (url: RequestInfo | URL, init?: RequestInit) => {
      if (String(url).endsWith("/api/v1/auth/refresh")) {
        return new Response(JSON.stringify({ access_token: "tok-123", expires_in: 900 }), { status: 200 });
      }
      expect(String(url)).toContain("/api/v1/chat");
      expect(init?.method).toBe("POST");
      expect(JSON.parse(String(init?.body))).toEqual({
        message: "What is dentinogenesis?",
        conversation_id: "conv-42",
        document_id: "doc-7",
        stream: false,
      });
      return new Response(
        JSON.stringify({
          conversation_id: "conv-42",
          message: "Dentinogenesis is dentin formation.",
          provider: "groq",
          model: "openai/gpt-oss-120b",
          latency_ms: 315.2,
          citations: { documents: [], research_papers: [], web_sources: [] },
          retrieved_chunks_count: 2,
          research_sources_count: 0,
        }),
        { status: 200 }
      );
    });
    global.fetch = fetchMock as unknown as typeof fetch;

    const result = await studyApi.sendChat("What is dentinogenesis?", "conv-42", "doc-7");
    expect(result.conversation_id).toBe("conv-42");
    expect(result.model).toBe("openai/gpt-oss-120b");
    expect(result.latency_ms).toBe(315.2);
  });

  it("uploads PDF via multipart FormData to /api/v1/documents/upload", async () => {
    const fetchMock = vi.fn(async (url: RequestInfo | URL, init?: RequestInit) => {
      if (String(url).endsWith("/api/v1/auth/refresh")) {
        return new Response(JSON.stringify({ access_token: "tok-123", expires_in: 900 }), { status: 200 });
      }
      expect(String(url)).toContain("/api/v1/documents/upload");
      expect(init?.method).toBe("POST");
      expect(init?.body).toBeInstanceOf(FormData);
      return new Response(
        JSON.stringify({
          id: "doc-99",
          filename: "notes.pdf",
          file_size_bytes: 1024,
          page_count: 10,
          chunk_count: 0,
          status: "queued",
          created_at: "2026-12-16T10:00:00Z",
        }),
        { status: 202 }
      );
    });
    global.fetch = fetchMock as unknown as typeof fetch;

    const file = new File(["%PDF-1.4"], "notes.pdf", { type: "application/pdf" });
    const doc = await studyApi.uploadDocument(file);
    expect(doc.id).toBe("doc-99");
    expect(doc.status).toBe("queued");
  });

  it("formats FastAPI 422 validation detail arrays into readable text instead of [object Object]", async () => {
    global.fetch = vi.fn(async () => {
      return new Response(
        JSON.stringify({
          detail: [
            {
              type: "value_error",
              loc: ["body"],
              msg: "Value error, Password must be at least 12 characters.",
            },
          ],
        }),
        { status: 422, headers: { "Content-Type": "application/json" } }
      );
    }) as unknown as typeof fetch;

    await expect(
      studyApi.register("sristi@example.com", "short", "DR. Sristi Biswal", "BDS Student")
    ).rejects.toThrow("Password must be at least 12 characters.");
  });
});

describe("document status helpers", () => {
  it("treats the backend's 'ready' status as done (not as failed)", async () => {
    const { isDocumentReady, isDocumentInProgress } = await import("@/services/api");
    expect(isDocumentReady({ status: "ready" })).toBe(true);
    expect(isDocumentReady({ status: "completed" })).toBe(true); // older responses
    expect(isDocumentInProgress({ status: "queued" })).toBe(true);
    expect(isDocumentInProgress({ status: "processing" })).toBe(true);
    expect(isDocumentReady({ status: "failed" })).toBe(false);
    expect(isDocumentInProgress({ status: "failed" })).toBe(false);
  });
});
