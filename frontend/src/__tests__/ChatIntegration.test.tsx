import React from "react";
import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { AppShell } from "@/components/layout/AppShell";
import { studyApi } from "@/services/api";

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

  beforeEach(async () => {
    global.fetch = vi.fn().mockResolvedValue(new Response(null, { status: 204 })) as unknown as typeof fetch;
    await studyApi.logout();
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

  it("loads session history, streams SSE tokens, and renders citations on the assistant card", async () => {
    setupAuthenticatedMocks();
    render(<AppShell />);

    // Initial conversation loaded
    await waitFor(() => {
      expect(screen.getByText("Stage III involves CAL >= 5 mm and tooth loss <= 4 teeth.")).toBeInTheDocument();
    });

    // Send a new chat message and verify SSE streaming + citations
    const input = screen.getByPlaceholderText("Ask Presum anything...");
    fireEvent.change(input, { target: { value: "How does fluoride prevent caries?" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => {
      expect(screen.getByText("Fluoride remineralizes enamel [Carranza, p.45].")).toBeInTheDocument();
    });

    expect(screen.getByText("Fluoride Varnish Trial")).toBeInTheDocument();
    expect(screen.queryByText("Layout Spec")).not.toBeInTheDocument();
    expect(screen.queryByText("gemini · gemini-3.8-flash")).not.toBeInTheDocument();
    expect(screen.queryByText("642 ms")).not.toBeInTheDocument();
  });

  it("switches conversations from RECENT CHATS", async () => {
    setupAuthenticatedMocks();
    render(<AppShell />);

    await waitFor(() => {
      expect(screen.getByText("Pulpitis Differential")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByText("Pulpitis Differential"));

    await waitFor(() => {
      expect(screen.getByText("Irreversible pulpitis exhibits lingering thermal pain.")).toBeInTheDocument();
    });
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

  it("surfaces 401 auth prompt when backend requires sign-in", async () => {
    global.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return new Response(JSON.stringify({ status: "healthy" }), { status: 200 });
      }
      if (url.endsWith("/api/v1/auth/refresh")) {
        return new Response(JSON.stringify({ detail: "Please sign in again." }), { status: 401 });
      }
      if (url.endsWith("/api/v1/chat")) {
        return new Response(JSON.stringify({ detail: "Please sign in to use the assistant." }), { status: 401 });
      }
      return new Response(JSON.stringify({}), { status: 404 });
    }) as unknown as typeof fetch;

    render(<AppShell />);

    const input = screen.getByPlaceholderText("Ask Presum anything...");
    fireEvent.change(input, { target: { value: "Hello" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent("Please sign in to use the assistant.");
    });
    expect(screen.getByRole("button", { name: /^Sign In$/i })).toBeInTheDocument();
  });

  it("redirects to a fresh New Chat after logging in from a guest session instead of reusing guest-* conversation_id", async () => {
    let loggedIn = false;
    const chatBodies: Array<Record<string, unknown>> = [];

    global.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/health")) {
        return new Response(JSON.stringify({ status: "healthy" }), { status: 200 });
      }
      if (url.endsWith("/api/v1/auth/refresh")) {
        if (!loggedIn) {
          return new Response(JSON.stringify({ detail: "Please sign in again." }), { status: 401 });
        }
        return new Response(
          JSON.stringify({
            access_token: "auth-jwt",
            token_type: "bearer",
            expires_in: 900,
            user_id: "usr-2",
            email: "sristi@example.com",
            full_name: "DR. Sristi Biswal",
            academic_level: "BDS Student",
          }),
          { status: 200 }
        );
      }
      if (url.endsWith("/api/v1/auth/login")) {
        loggedIn = true;
        return new Response(
          JSON.stringify({
            access_token: "auth-jwt",
            token_type: "bearer",
            expires_in: 900,
            user_id: "usr-2",
            email: "sristi@example.com",
            full_name: "DR. Sristi Biswal",
            academic_level: "BDS Student",
          }),
          { status: 200 }
        );
      }
      if (url.endsWith("/api/v1/auth/me")) {
        return new Response(
          JSON.stringify({
            id: "usr-2",
            email: "sristi@example.com",
            full_name: "DR. Sristi Biswal",
            academic_level: "BDS Student",
            is_active: true,
          }),
          { status: 200 }
        );
      }
      if (url.endsWith("/api/v1/profile")) {
        return new Response(JSON.stringify({ id: "p-2", user_id: "usr-2", learning_goals: [], preferences_json: {} }), { status: 200 });
      }
      if (url.endsWith("/api/v1/conversations")) {
        return new Response(JSON.stringify([]), { status: 200 });
      }
      if (url.endsWith("/api/v1/chat")) {
        const body = JSON.parse(String(init?.body || "{}"));
        chatBodies.push(body);
        if (!loggedIn && chatBodies.length === 1) {
          return new Response(
            createSSEStream([
              { event: "message_start", data: { conversation_id: "guest-abc-123" } },
              { event: "message_end", data: { conversation_id: "guest-abc-123", answer: "Guest reply 1", latency_ms: 100, citations: {} } },
            ]),
            { status: 200, headers: { "Content-Type": "text/event-stream" } }
          );
        }
        if (!loggedIn) {
          return new Response(
            JSON.stringify({ detail: "Guest limit reached: 10 questions per hour." }),
            { status: 429, headers: { "Content-Type": "application/json" } }
          );
        }
        return new Response(
          createSSEStream([
            { event: "message_start", data: { conversation_id: "conv-new-1" } },
            { event: "message_end", data: { conversation_id: "conv-new-1", answer: "Authenticated reply!", latency_ms: 90, citations: {} } },
          ]),
          { status: 200, headers: { "Content-Type": "text/event-stream" } }
        );
      }
      return new Response(JSON.stringify({}), { status: 404 });
    }) as unknown as typeof fetch;

    render(<AppShell />);

    const input = screen.getByPlaceholderText("Ask Presum anything...");
    fireEvent.change(input, { target: { value: "Guest question 1" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => {
      expect(screen.getByText("Guest reply 1")).toBeInTheDocument();
    });

    // Sign in from sidebar
    fireEvent.click(screen.getByRole("button", { name: /Sign In \/ Register/i }));
    fireEvent.change(screen.getByLabelText("Email Address"), { target: { value: "sristi@example.com" } });
    fireEvent.change(screen.getByLabelText("Password"), { target: { value: "correct horse battery staple" } });
    const signInButtons = screen.getAllByRole("button", { name: /^Sign In$/i });
    fireEvent.click(signInButtons[signInButtons.length - 1]);

    // Redirected to clean New Chat (guest chat cleared)
    await waitFor(() => {
      expect(screen.queryByText("Guest reply 1")).not.toBeInTheDocument();
      expect(screen.getByText("Ask Presum anything.")).toBeInTheDocument();
    });

    // Next chat sends without guest-* conversation_id
    fireEvent.change(screen.getByPlaceholderText("Ask Presum anything..."), {
      target: { value: "Authenticated question" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));

    await waitFor(() => {
      expect(screen.getByText("Authenticated reply!")).toBeInTheDocument();
    });
    expect(chatBodies[1].conversation_id).toBeUndefined();
  });
});
