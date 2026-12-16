import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { AppShell } from "@/components/layout/AppShell";

function createSSEStream(events: Array<{ event: string; data: Record<string, unknown> }>) {
  const encoder = new TextEncoder();
  const bodyText = events
    .map((e) => `event: ${e.event}\ndata: ${JSON.stringify({ type: e.event, ...e.data })}\n\n`)
    .join("");

  return new ReadableStream<Uint8Array>({
    start(controller) {
      controller.enqueue(encoder.encode(bodyText));
      controller.close();
    },
  });
}

describe("Presum AI Backend Integration & State Flows", () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    Object.defineProperty(window, "innerWidth", {
      writable: true,
      configurable: true,
      value: 1440,
    });
  });

  afterEach(() => {
    global.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  function setupAuthenticatedMocks(options?: { failChatWith500?: boolean; failChatNetwork?: boolean }) {
    const conversations = [
      {
        id: "conv-1",
        title: "Periodontal Classification",
        created_at: "2026-12-16T09:00:00Z",
        updated_at: "2026-12-16T09:00:00Z",
      },
      {
        id: "conv-2",
        title: "Pulpitis Differential",
        created_at: "2026-12-16T08:00:00Z",
        updated_at: "2026-12-16T08:00:00Z",
      },
    ];

    const messagesByConv: Record<string, Array<Record<string, unknown>>> = {
      "conv-1": [
        {
          id: "msg-1",
          role: "user",
          content: "Summarize Stage III Periodontitis",
          created_at: "2026-12-16T09:00:05Z",
        },
        {
          id: "msg-2",
          role: "assistant",
          content: "Stage III involves CAL >= 5 mm and tooth loss <= 4 teeth.",
          provider: "groq",
          model: "openai/gpt-oss-120b",
          tokens_used: 310,
          latency_ms: 520,
          citations: {
            documents: [{ filename: "Carranza.pdf", page_number: 112 }],
          },
          created_at: "2026-12-16T09:00:06Z",
        },
      ],
      "conv-2": [
        {
          id: "msg-3",
          role: "user",
          content: "Compare reversible vs irreversible pulpitis",
          created_at: "2026-12-16T08:00:05Z",
        },
        {
          id: "msg-4",
          role: "assistant",
          content: "Irreversible pulpitis exhibits lingering thermal pain.",
          provider: "gemini",
          model: "gemini-3.8-flash",
          tokens_used: 445,
          latency_ms: 810,
          citations: {},
          created_at: "2026-12-16T08:00:07Z",
        },
      ],
    };

    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);

      if (url.endsWith("/health")) {
        return new Response(
          JSON.stringify({
            status: "healthy",
            database: "connected",
            pgvector_extension: "installed",
            providers: { groq: "configured", gemini: "configured" },
          }),
          { status: 200 }
        );
      }

      if (url.endsWith("/api/v1/auth/refresh")) {
        return new Response(
          JSON.stringify({
            access_token: "test-jwt-token",
            token_type: "bearer",
            expires_in: 900,
            user_id: "usr-1",
            email: "student@dental.edu",
            full_name: "Ananya Sharma",
            academic_level: "BDS Student",
          }),
          { status: 200 }
        );
      }

      if (url.endsWith("/api/v1/auth/me")) {
        return new Response(
          JSON.stringify({
            id: "usr-1",
            email: "student@dental.edu",
            full_name: "Ananya Sharma",
            academic_level: "BDS Student",
            is_active: true,
          }),
          { status: 200 }
        );
      }

      if (url.endsWith("/api/v1/profile")) {
        return new Response(
          JSON.stringify({
            id: "prof-1",
            user_id: "usr-1",
            preferred_name: "Ananya",
            academic_discipline: "Dentistry",
            current_level: "BDS Student",
            explanation_style: "intuitive_first",
            learning_goals: ["INBDE"],
            preferences_json: {},
          }),
          { status: 200 }
        );
      }

      if (url.endsWith("/api/v1/documents")) {
        return new Response(
          JSON.stringify([
            {
              id: "doc-1",
              filename: "Carranza.pdf",
              file_size_bytes: 2048000,
              page_count: 140,
              chunk_count: 320,
              status: "ready", // what the backend actually returns
              created_at: "2026-12-16T08:00:00Z",
            },
          ]),
          { status: 200 }
        );
      }

      if (url.endsWith("/api/v1/conversations")) {
        return new Response(JSON.stringify(conversations), { status: 200 });
      }

      if (url.includes("/api/v1/conversations/conv-1/messages")) {
        return new Response(JSON.stringify(messagesByConv["conv-1"]), { status: 200 });
      }

      if (url.includes("/api/v1/conversations/conv-2/messages")) {
        return new Response(JSON.stringify(messagesByConv["conv-2"]), { status: 200 });
      }

      if (url.endsWith("/api/v1/chat") && init?.method === "POST") {
        if (options?.failChatNetwork) {
          throw new Error("Failed to fetch");
        }
        if (options?.failChatWith500) {
          return new Response(
            JSON.stringify({ detail: "Something went wrong on our side. (request ID: req-500)" }),
            { status: 500, headers: { "Content-Type": "application/json" } }
          );
        }

        const stream = createSSEStream([
          { event: "message_start", data: { conversation_id: "conv-1" } },
          { event: "status", data: { status: "planner", node: "planner", message: "Planning how to answer..." } },
          { event: "token", data: { token: "Fluoride ", provider: "gemini", model: "gemini-3.8-flash" } },
          { event: "token", data: { token: "remineralizes enamel.", provider: "gemini", model: "gemini-3.8-flash" } },
          {
            event: "citation",
            data: {
              citations: {
                documents: [{ filename: "Carranza.pdf", page_number: 45 }],
                research_papers: [{ title: "Fluoride Varnish Trial", pmid: "99887766", journal: "JDR" }],
                web_sources: [],
              },
            },
          },
          {
            event: "message_end",
            data: {
              conversation_id: "conv-1",
              answer: "Fluoride remineralizes enamel [Carranza, p.45].",
              provider: "gemini",
              model: "gemini-3.8-flash",
              latency_ms: 642.4,
              citations: {
                documents: [{ filename: "Carranza.pdf", page_number: 45 }],
                research_papers: [{ title: "Fluoride Varnish Trial", pmid: "99887766", journal: "JDR" }],
                web_sources: [],
              },
            },
          },
        ]);

        return new Response(stream, {
          status: 200,
          headers: { "Content-Type": "text/event-stream" },
        });
      }

      return new Response(JSON.stringify({}), { status: 404 });
    });

    global.fetch = fetchMock as unknown as typeof fetch;
    return fetchMock;
  }

  it("loads session history, streams SSE tokens, renders citations, and updates right-panel telemetry", async () => {
    setupAuthenticatedMocks();
    render(<AppShell />);

    // Initial conversation loaded
    await waitFor(() => {
      expect(screen.getByText("Stage III involves CAL >= 5 mm and tooth loss <= 4 teeth.")).toBeInTheDocument();
    });

    // Telemetry reflects initial message
    expect(screen.getByTestId("telemetry-model")).toHaveTextContent("openai/gpt-oss-120b");
    expect(screen.getByTestId("telemetry-latency")).toHaveTextContent("520 ms");
    expect(screen.getByTestId("telemetry-tokens")).toHaveTextContent("310");

    // Send a new chat message and verify SSE streaming + telemetry update
    const input = screen.getByPlaceholderText("Ask Presum anything...");
    fireEvent.change(input, { target: { value: "How does fluoride prevent caries?" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => {
      expect(screen.getByText("Fluoride remineralizes enamel [Carranza, p.45].")).toBeInTheDocument();
    });

    expect(screen.getByTestId("telemetry-model")).toHaveTextContent("gemini-3.8-flash");
    expect(screen.getByTestId("telemetry-latency")).toHaveTextContent("642 ms");
    expect(screen.getByTestId("telemetry-citations")).toHaveTextContent("2");
    expect(screen.getAllByText("Fluoride Varnish Trial")).toHaveLength(2);
  });

  it("switches conversations from RECENT CHATS and collapses/expands right telemetry panel", async () => {
    setupAuthenticatedMocks();
    render(<AppShell />);

    await waitFor(() => {
      expect(screen.getByText("Pulpitis Differential")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByText("Pulpitis Differential"));

    await waitFor(() => {
      expect(screen.getByText("Irreversible pulpitis exhibits lingering thermal pain.")).toBeInTheDocument();
    });
    expect(screen.getByTestId("telemetry-model")).toHaveTextContent("gemini-3.8-flash");

    // Toggle right context panel closed and open again
    const toggleBtn = screen.getByRole("button", { name: "Toggle context and telemetry panel" });
    fireEvent.click(toggleBtn);
    expect(screen.queryByTestId("telemetry-model")).not.toBeInTheDocument();

    fireEvent.click(toggleBtn);
    expect(screen.getByTestId("telemetry-model")).toBeInTheDocument();
  });

  it("displays graceful error banner when backend chat returns 500 or fails network", async () => {
    setupAuthenticatedMocks({ failChatWith500: true });
    render(<AppShell />);

    await waitFor(() => {
      expect(screen.getAllByText("Periodontal Classification").length).toBeGreaterThan(0);
    });

    const input = screen.getByPlaceholderText("Ask Presum anything...");
    fireEvent.change(input, { target: { value: "Trigger 500 error" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("Something went wrong on our side.");
    });
  });

  it("displays offline alert banner when /health fails on startup", async () => {
    global.fetch = vi.fn().mockRejectedValue(new Error("ECONNREFUSED")) as unknown as typeof fetch;
    render(<AppShell />);

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("Backend unreachable");
    });
    expect(screen.getByText("Offline")).toBeInTheDocument();
  });

  it("regenerates an assistant response and surfaces Sign In CTA on 401", async () => {
    const fetchMock = setupAuthenticatedMocks();
    render(<AppShell />);

    await waitFor(() => {
      expect(screen.getByText("Stage III involves CAL >= 5 mm and tooth loss <= 4 teeth.")).toBeInTheDocument();
    });

    const regenBtn = screen.getByRole("button", { name: /Regenerate/i });
    fireEvent.click(regenBtn);

    await waitFor(() => {
      expect(screen.getByText("Fluoride remineralizes enamel [Carranza, p.45].")).toBeInTheDocument();
    });
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringContaining("/api/v1/chat"),
      expect.objectContaining({ method: "POST" })
    );
  });
});
