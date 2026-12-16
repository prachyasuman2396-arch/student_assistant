const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL ||
  process.env.VITE_API_BASE_URL ||
  "http://localhost:8000";

export { API_BASE_URL };

export interface CitationItem {
  chunk_id?: string;
  filename?: string;
  page_number?: number;
  similarity_score?: number;
  title?: string;
  authors?: string;
  journal?: string;
  pub_date?: string;
  pmid?: string;
  doi?: string;
  url?: string;
  evidence_level?: string;
  card_id?: string;
  claim?: string;
  supporting_quote?: string;
  source_url?: string;
  source_domain?: string;
  source_publisher?: string;
  source_credibility?: number;
  content_type?: string;
  corroborated?: boolean;
}

export interface CitationsMetadata {
  documents?: CitationItem[];
  research_papers?: CitationItem[];
  web_sources?: CitationItem[];
}

export interface StreamChatEvents {
  onStart?: (data: { conversation_id: string }) => void;
  onStatus?: (data: {
    status: string;
    node?: string;
    task_id?: string;
    worker?: string;
    message?: string;
  }) => void;
  onCitation?: (data: { citations: CitationsMetadata }) => void;
  onToken?: (data: { token: string; provider?: string; model?: string }) => void;
  onEnd?: (data: {
    conversation_id: string;
    answer: string;
    provider?: string;
    model?: string;
    latency_ms: number;
    citations: CitationsMetadata;
  }) => void;
  onError?: (err: string, statusCode?: number) => void;
}

export interface UserProfileData {
  preferred_name?: string;
  academic_institution?: string;
  academic_discipline?: string;
  current_level?: string;
  explanation_style?: string;
  learning_goals?: string[];
}

export interface LongTermMemoryItem {
  id: string;
  memory_type: string;
  topic?: string;
  content: string;
  importance: number;
  created_at: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  provider?: string;
  model?: string;
  tokens_used?: number;
  latency_ms?: number;
  citations?: CitationsMetadata;
  retrieved_chunks_count?: number;
  research_sources_count?: number;
  created_at?: string;
}

export interface ConversationItem {
  id: string;
  title: string;
  metadata_json?: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface StudyDocument {
  id: string;
  filename: string;
  file_size_bytes: number;
  page_count: number;
  chunk_count?: number;
  // Backend statuses (app/documents/lifecycle.py): queued -> processing -> ready | failed.
  // "completed"/"pending" are accepted for older API responses only.
  status: "queued" | "pending" | "processing" | "ready" | "completed" | "failed";
  triage_summary?: Record<string, number> | null;
  last_error?: Record<string, unknown> | null;
  error_message?: string;
  created_at: string;
}

export type DentalDocument = StudyDocument;

export function isDocumentReady(doc: Pick<StudyDocument, "status">): boolean {
  return doc.status === "ready" || doc.status === "completed";
}

export function isDocumentInProgress(doc: Pick<StudyDocument, "status">): boolean {
  return doc.status === "queued" || doc.status === "processing" || doc.status === "pending";
}

export interface QuizQuestion {
  question: string;
  options: string[];
  correct_answer: string;
  explanation: string;
  difficulty: string;
}

export interface Flashcard {
  question: string;
  answer: string;
  topic: string;
  difficulty: string;
}

export interface AuthUser {
  id: string;
  email: string;
  full_name?: string | null;
  academic_level: string;
  is_active: boolean;
}

export interface StudentProfile {
  id: string;
  user_id: string;
  preferred_name?: string | null;
  academic_institution?: string | null;
  academic_discipline?: string | null;
  current_level?: string | null;
  explanation_style?: string | null;
  learning_goals: string[];
  preferences_json: Record<string, unknown>;
}

export interface HealthStatus {
  status: string;
  app_name?: string;
  environment?: string;
  database?: string;
  pgvector_extension?: string;
  providers?: {
    groq?: string;
    gemini?: string;
  };
  models?: Record<string, unknown>;
}

function formatDetailValue(detail: unknown, fallback: string): string {
  if (typeof detail === "string" && detail.trim()) {
    return detail;
  }
  if (Array.isArray(detail) && detail.length > 0) {
    const msgs = detail
      .map((item) => {
        if (typeof item === "string") return item;
        if (item && typeof item === "object" && "msg" in item) {
          const msg = String((item as { msg: unknown }).msg || "");
          return msg.replace(/^Value error,\s*/i, "");
        }
        return "";
      })
      .filter(Boolean);
    if (msgs.length > 0) return msgs.join(" ");
  }
  if (detail && typeof detail === "object") {
    if ("msg" in detail) return String((detail as { msg: unknown }).msg);
    if ("message" in detail) return String((detail as { message: unknown }).message);
  }
  return fallback;
}

function extractErrorMessage(raw: string, fallback: string): string {
  if (!raw) return fallback;
  try {
    const parsed = JSON.parse(raw);
    if (parsed?.detail !== undefined) return formatDetailValue(parsed.detail, fallback);
    if (typeof parsed?.error === "string") return parsed.error;
  } catch {
    // Plain text fallback
  }
  return raw;
}

class StudyApiClient {
  // Access token lives in memory only (never localStorage). The long-lived refresh
  // token is an httpOnly cookie the browser sends to /api/v1/auth/refresh.
  private token: string | null = null;
  private tokenExpiresAt = 0;
  private refreshing: Promise<boolean> | null = null;

  constructor() {
    if (typeof window !== "undefined") {
      localStorage.removeItem("student_token");
    }
  }

  public isAuthenticated(): boolean {
    return Boolean(this.token) && Date.now() < this.tokenExpiresAt;
  }

  private setToken(tok: string | null, expiresInSeconds = 0) {
    this.token = tok;
    this.tokenExpiresAt = tok ? Date.now() + expiresInSeconds * 1000 : 0;
  }

  /** Get a fresh access token from the refresh cookie. Concurrent callers share one request. */
  async refreshSession(): Promise<boolean> {
    if (!this.refreshing) {
      this.refreshing = (async () => {
        try {
          const res = await fetch(`${API_BASE_URL}/api/v1/auth/refresh`, {
            method: "POST",
            credentials: "include",
          });
          if (!res.ok) {
            this.setToken(null);
            return false;
          }
          const data = await res.json();
          this.setToken(data.access_token, data.expires_in);
          return true;
        } catch {
          return false;
        } finally {
          this.refreshing = null;
        }
      })();
    }
    return this.refreshing;
  }

  private getHeaders(): HeadersInit {
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
    };
    if (this.token) {
      headers["Authorization"] = `Bearer ${this.token}`;
    }
    return headers;
  }

  async login(email: string, password: string): Promise<void> {
    const res = await fetch(`${API_BASE_URL}/api/v1/auth/login`, {
      method: "POST",
      credentials: "include",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, password }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(formatDetailValue(err?.detail, "Invalid email or password."));
    }
    const data = await res.json();
    this.setToken(data.access_token, data.expires_in);
  }

  async register(
    email: string,
    password: string,
    fullName: string,
    academicLevel: string
  ): Promise<void> {
    const res = await fetch(`${API_BASE_URL}/api/v1/auth/register`, {
      method: "POST",
      credentials: "include",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        email,
        password,
        full_name: fullName,
        academic_level: academicLevel,
      }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(formatDetailValue(err?.detail, "Could not create account."));
    }
    const data = await res.json();
    this.setToken(data.access_token, data.expires_in);
  }

  async logout(): Promise<void> {
    this.setToken(null);
    try {
      await fetch(`${API_BASE_URL}/api/v1/auth/logout`, { method: "POST", credentials: "include" });
    } catch {
      // Offline: the access token is already gone from memory.
    }
  }

  async getMe(): Promise<AuthUser | null> {
    await this.ensureSession();
    if (!this.token) return null;
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/auth/me`, {
        headers: this.getHeaders(),
      });
      if (res.status === 401) {
        this.setToken(null);
        return null;
      }
      if (res.ok) return await res.json();
    } catch {
      // ignore network error
    }
    return null;
  }

  async getProfile(): Promise<StudentProfile | null> {
    if (!this.token) return null;
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/profile`, {
        headers: this.getHeaders(),
      });
      if (res.status === 401) {
        this.setToken(null);
        return null;
      }
      if (res.ok) return await res.json();
    } catch {
      // ignore
    }
    return null;
  }

  async updateProfile(payload: Partial<StudentProfile>): Promise<StudentProfile | null> {
    if (!this.token) throw new Error("Not authenticated.");
    const res = await fetch(`${API_BASE_URL}/api/v1/profile`, {
      method: "PUT",
      headers: this.getHeaders(),
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(formatDetailValue(err?.detail, "Failed to save settings."));
    }
    return await res.json();
  }

  /** Returns a usable access token, refreshing it first if it is missing or about to expire. */
  async ensureSession(): Promise<string> {
    if (!this.token || Date.now() > this.tokenExpiresAt - 30_000) {
      await this.refreshSession();
    }
    return this.token || "";
  }

  async checkHealth(): Promise<HealthStatus> {
    try {
      const res = await fetch(`${API_BASE_URL}/health`);
      if (res.ok) return await res.json();
    } catch {
      // Server not reachable
    }
    return { status: "offline" };
  }

  async getConversations(): Promise<ConversationItem[]> {
    await this.ensureSession();
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/conversations`, {
        headers: this.getHeaders(),
      });
      if (res.ok) return await res.json();
    } catch (e) {
      console.error("Failed to load conversations:", e);
    }
    return [];
  }

  async createConversation(title = "New Study Session"): Promise<ConversationItem | null> {
    await this.ensureSession();
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/conversations`, {
        method: "POST",
        headers: this.getHeaders(),
        body: JSON.stringify({ title }),
      });
      if (res.ok) return await res.json();
    } catch (e) {
      console.error("Failed to create conversation:", e);
    }
    return null;
  }

  async getMessages(conversationId: string): Promise<ChatMessage[]> {
    await this.ensureSession();
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/conversations/${conversationId}/messages`, {
        headers: this.getHeaders(),
      });
      if (res.ok) return await res.json();
    } catch (e) {
      console.error("Failed to get messages:", e);
    }
    return [];
  }

  async deleteConversation(conversationId: string): Promise<boolean> {
    await this.ensureSession();
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/conversations/${conversationId}`, {
        method: "DELETE",
        headers: this.getHeaders(),
      });
      return res.ok;
    } catch {
      return false;
    }
  }

  async sendChat(
    message: string,
    conversationId?: string,
    documentId?: string
  ): Promise<{
    conversation_id: string;
    message: string;
    provider?: string;
    model?: string;
    latency_ms: number;
    citations: CitationsMetadata;
    retrieved_chunks_count?: number;
    research_sources_count?: number;
  }> {
    await this.ensureSession();
    const res = await fetch(`${API_BASE_URL}/api/v1/chat`, {
      method: "POST",
      headers: this.getHeaders(),
      body: JSON.stringify({
        message,
        conversation_id: conversationId,
        document_id: documentId,
        stream: false,
      }),
    });

    if (!res.ok) {
      const err = await res.text();
      throw new Error(extractErrorMessage(err, `Chat error (${res.status})`));
    }

    return await res.json();
  }

  async streamChat(
    message: string,
    conversationId?: string,
    documentId?: string,
    callbacks?: StreamChatEvents,
    abortSignal?: AbortSignal
  ): Promise<void> {
    await this.ensureSession();
    const res = await fetch(`${API_BASE_URL}/api/v1/chat`, {
      method: "POST",
      headers: this.getHeaders(),
      body: JSON.stringify({
        message,
        conversation_id: conversationId,
        document_id: documentId,
        stream: true,
      }),
      signal: abortSignal,
    });

    if (!res.ok) {
      const err = await res.text();
      callbacks?.onError?.(
        extractErrorMessage(err, `Chat error (${res.status})`),
        res.status
      );
      return;
    }

    if (!res.body) {
      callbacks?.onError?.("ReadableStream is not supported on this response");
      return;
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let currentEvent = "";

    const dispatchLine = (line: string) => {
      const trimmed = line.trim();
      if (!trimmed) {
        currentEvent = "";
        return;
      }
      if (trimmed.startsWith("event:")) {
        currentEvent = trimmed.slice(6).trim();
      } else if (trimmed.startsWith("data:")) {
        const rawData = trimmed.slice(5).trim();
        try {
          const payload = JSON.parse(rawData);
          const eventType = currentEvent || payload.type;

          if (eventType === "message_start") {
            callbacks?.onStart?.(payload);
          } else if (eventType === "status") {
            callbacks?.onStatus?.(payload);
          } else if (eventType === "citation") {
            callbacks?.onCitation?.(payload);
          } else if (eventType === "token") {
            callbacks?.onToken?.(payload);
          } else if (eventType === "message_end") {
            callbacks?.onEnd?.(payload);
          } else if (eventType === "error") {
            callbacks?.onError?.(payload.error || "Streaming error");
          }
        } catch {
          // Ignore non-JSON data line
        }
      }
    };

    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split(/\r?\n/);
        buffer = lines.pop() || "";

        for (const line of lines) {
          dispatchLine(line);
        }
      }
      if (buffer.trim()) {
        dispatchLine(buffer);
      }
    } catch (err: unknown) {
      const e = err as { name?: string; message?: string };
      if (e?.name === "AbortError") {
        // User aborted generation
      } else {
        callbacks?.onError?.(e?.message || "Stream read error");
      }
    } finally {
      reader.releaseLock();
    }
  }

  async getMemories(): Promise<LongTermMemoryItem[]> {
    await this.ensureSession();
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/memories`, {
        headers: this.getHeaders(),
      });
      if (res.ok) return await res.json();
    } catch (e) {
      console.error("Failed to fetch memories:", e);
    }
    return [];
  }

  async deleteMemory(id: string): Promise<boolean> {
    await this.ensureSession();
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/memories/${id}`, {
        method: "DELETE",
        headers: this.getHeaders(),
      });
      return res.ok;
    } catch {
      return false;
    }
  }

  async uploadDocument(file: File): Promise<StudyDocument> {
    await this.ensureSession();
    const formData = new FormData();
    formData.append("file", file);

    const headers: Record<string, string> = {};
    if (this.token) {
      headers["Authorization"] = `Bearer ${this.token}`;
    }

    const res = await fetch(`${API_BASE_URL}/api/v1/documents/upload`, {
      method: "POST",
      headers,
      body: formData,
    });

    if (!res.ok) {
      const err = await res.text();
      throw new Error(extractErrorMessage(err, `Upload failed (${res.status})`));
    }

    return await res.json();
  }

  async getDocuments(): Promise<StudyDocument[]> {
    await this.ensureSession();
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/documents`, {
        headers: this.getHeaders(),
      });
      if (res.ok) return await res.json();
    } catch (e) {
      console.error("Failed to fetch documents:", e);
    }
    return [];
  }

  async retryDocument(documentId: string): Promise<StudyDocument> {
    await this.ensureSession();
    const res = await fetch(`${API_BASE_URL}/api/v1/documents/${documentId}/retry`, {
      method: "POST",
      headers: this.getHeaders(),
    });
    if (!res.ok) {
      const err = await res.text();
      throw new Error(extractErrorMessage(err, "Failed to retry document"));
    }
    return await res.json();
  }

  async deleteDocument(documentId: string): Promise<boolean> {
    await this.ensureSession();
    try {
      const res = await fetch(`${API_BASE_URL}/api/v1/documents/${documentId}`, {
        method: "DELETE",
        headers: this.getHeaders(),
      });
      return res.ok;
    } catch {
      return false;
    }
  }

  async getWebEvidenceCards(conversationId?: string): Promise<CitationItem[]> {
    await this.ensureSession();
    try {
      const url = conversationId
        ? `${API_BASE_URL}/api/v1/web_research/cards?conversation_id=${encodeURIComponent(conversationId)}`
        : `${API_BASE_URL}/api/v1/web_research/cards`;
      const res = await fetch(url, { headers: this.getHeaders() });
      if (res.ok) return await res.json();
    } catch (e) {
      console.error("Failed to fetch web evidence cards:", e);
    }
    return [];
  }

  async generateQuiz(topic: string, numQuestions = 3, difficulty = "medium"): Promise<QuizQuestion[]> {
    await this.ensureSession();
    const res = await fetch(`${API_BASE_URL}/api/v1/study/quiz`, {
      method: "POST",
      headers: this.getHeaders(),
      body: JSON.stringify({ topic, num_questions: numQuestions, difficulty }),
    });

    if (!res.ok) throw new Error("Failed to generate quiz");
    return await res.json();
  }

  async generateFlashcards(topic: string, count = 4, difficulty = "medium"): Promise<Flashcard[]> {
    await this.ensureSession();
    const res = await fetch(`${API_BASE_URL}/api/v1/study/flashcards`, {
      method: "POST",
      headers: this.getHeaders(),
      body: JSON.stringify({ topic, count, difficulty }),
    });

    if (!res.ok) throw new Error("Failed to generate flashcards");
    return await res.json();
  }

  async generateViva(topic: string, count = 3, difficulty = "medium"): Promise<Record<string, unknown>[]> {
    await this.ensureSession();
    const res = await fetch(`${API_BASE_URL}/api/v1/study/viva`, {
      method: "POST",
      headers: this.getHeaders(),
      body: JSON.stringify({ topic, count, difficulty }),
    });

    if (!res.ok) throw new Error("Failed to generate viva questions");
    return await res.json();
  }

  async generateStudyPlan(subject: string, durationWeeks = 4, hoursPerWeek = 10): Promise<Record<string, unknown>> {
    await this.ensureSession();
    const res = await fetch(`${API_BASE_URL}/api/v1/study/plan`, {
      method: "POST",
      headers: this.getHeaders(),
      body: JSON.stringify({ subject, duration_weeks: durationWeeks, hours_per_week: hoursPerWeek }),
    });

    if (!res.ok) throw new Error("Failed to generate study plan");
    return await res.json();
  }

  async generateRevisionSummary(topic: string): Promise<{ topic: string; summary: string }> {
    await this.ensureSession();
    const res = await fetch(`${API_BASE_URL}/api/v1/study/summary`, {
      method: "POST",
      headers: this.getHeaders(),
      body: JSON.stringify({ topic }),
    });

    if (!res.ok) throw new Error("Failed to generate revision summary");
    return await res.json();
  }

  async generateDerivation(concept: string): Promise<{ concept: string; derivation: string }> {
    await this.ensureSession();
    const res = await fetch(`${API_BASE_URL}/api/v1/study/derivation`, {
      method: "POST",
      headers: this.getHeaders(),
      body: JSON.stringify({ concept }),
    });

    if (!res.ok) throw new Error("Failed to generate derivation");
    return await res.json();
  }

  async generateTopicComparison(
    topicA: string,
    topicB: string
  ): Promise<{ topic_a: string; topic_b: string; comparison: string }> {
    await this.ensureSession();
    const res = await fetch(`${API_BASE_URL}/api/v1/study/compare`, {
      method: "POST",
      headers: this.getHeaders(),
      body: JSON.stringify({ topic_a: topicA, topic_b: topicB }),
    });

    if (!res.ok) throw new Error("Failed to generate topic comparison");
    return await res.json();
  }

  async listMcpTools(category?: string): Promise<Record<string, unknown>[]> {
    await this.ensureSession();
    const url = category
      ? `${API_BASE_URL}/api/v1/mcp/tools?category=${encodeURIComponent(category)}`
      : `${API_BASE_URL}/api/v1/mcp/tools`;
    const res = await fetch(url, { headers: this.getHeaders() });
    if (!res.ok) return [];
    return await res.json();
  }

  async executeMcpTool(
    toolName: string,
    args: Record<string, unknown> = {},
    conversationId?: string
  ): Promise<Record<string, unknown>> {
    await this.ensureSession();
    const res = await fetch(`${API_BASE_URL}/api/v1/mcp/execute`, {
      method: "POST",
      headers: this.getHeaders(),
      body: JSON.stringify({
        tool_name: toolName,
        arguments: args,
        conversation_id: conversationId,
      }),
    });
    if (!res.ok) {
      const err = await res.text();
      throw new Error(`MCP tool execution failed (${res.status}): ${err}`);
    }
    return await res.json();
  }
}

export const studyApi = new StudyApiClient();
export const dentalApi = studyApi;
export type DentalApiClient = StudyApiClient;
