import React from "react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { AssistantMessage } from "@/components/chat/AssistantMessage";
import { UserMessage } from "@/components/chat/UserMessage";
import { Sidebar } from "@/components/layout/Sidebar";
import { ChatComposer } from "@/components/chat/ChatComposer";
import { MobileBottomNav } from "@/components/layout/MobileBottomNav";
import { AuthModal } from "@/components/auth/AuthModal";

describe("Presum AI UI & Components", () => {
  beforeEach(() => {
    Object.defineProperty(navigator, "clipboard", {
      configurable: true,
      value: {
        writeText: vi.fn().mockResolvedValue(undefined),
      },
    });
  });

  it("renders Presum AI sidebar branding, online status, + New Chat button, and categorized RECENT CHATS", () => {
    const now = new Date().toISOString();
    const yesterday = new Date(Date.now() - 86_400_000).toISOString();

    render(
      <Sidebar
        conversations={[
          {
            id: "conv-1",
            title: "Endodontic Flare-Up Protocol",
            created_at: now,
            updated_at: now,
          },
          {
            id: "conv-2",
            title: "ATP Synthesis Notes",
            created_at: yesterday,
            updated_at: yesterday,
          },
        ]}
        currentConversationId="conv-1"
        onSelectConversation={vi.fn()}
        onNewChat={vi.fn()}
        onDeleteConversation={vi.fn()}
        isBackendOnline={true}
        isOpen={true}
        onToggleOpen={vi.fn()}
      />
    );

    expect(screen.getByText("Presum AI")).toBeInTheDocument();
    expect(screen.getByText("Online")).toBeInTheDocument();
    expect(screen.getByLabelText("Presum AI logo")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /\+ New Chat/i })).toBeInTheDocument();
    expect(screen.getByText("RECENT CHATS")).toBeInTheDocument();
    expect(screen.getByText("Today")).toBeInTheDocument();
    expect(screen.getByText("Yesterday")).toBeInTheDocument();
    expect(screen.getByText("Endodontic Flare-Up Protocol")).toBeInTheDocument();
    expect(screen.getByText("ATP Synthesis Notes")).toBeInTheDocument();
  });

  it("renders UserMessage bubble and AssistantMessage card without model/latency/timestamp clutter and with only Copy button", async () => {
    const markdown = `Here is the breakdown:

- Fast **O(log n)** lookup
- Requires a sorted array`;

    render(
      <div>
        <UserMessage content="Explain Python binary search." createdAt="2026-12-16T10:00:00Z" />
        <AssistantMessage
          content={markdown}
          provider="groq"
          model="openai/gpt-oss-120b"
          latencyMs={412.6}
          createdAt="2026-12-16T10:00:01Z"
        />
      </div>
    );

    const userBubble = screen.getByTestId("user-message-bubble");
    expect(userBubble).toHaveClass("presum-user-bubble");
    expect(userBubble).toHaveTextContent("Explain Python binary search.");

    const assistantCard = screen.getByTestId("assistant-message-card");
    expect(assistantCard).toHaveClass("presum-ai-card");
    expect(screen.getByText("Presum AI")).toBeInTheDocument();
    expect(screen.queryByText("groq · openai/gpt-oss-120b")).not.toBeInTheDocument();
    expect(screen.queryByText("413 ms")).not.toBeInTheDocument();
    expect(screen.getByText("O(log n)")).toBeInTheDocument();
    expect(screen.getByText("Requires a sorted array")).toBeInTheDocument();

    expect(screen.queryByRole("button", { name: /Copy Code/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Regenerate/i })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /Share/i })).not.toBeInTheDocument();

    const copyBtn = screen.getByRole("button", { name: /^Copy$/i });
    fireEvent.click(copyBtn);

    await waitFor(() => {
      expect(navigator.clipboard.writeText).toHaveBeenCalledWith(markdown);
      expect(screen.getByText("Copied!")).toBeInTheDocument();
    });
  });

  it("renders a clean question box without suggestion chips or cards in ChatComposer", () => {
    const onSendMessage = vi.fn();

    render(
      <ChatComposer
        onSendMessage={onSendMessage}
        isLoading={false}
      />
    );

    expect(screen.queryByTestId("prompt-pills-row")).not.toBeInTheDocument();
    expect(screen.queryByText("📊 Dashboard templates")).not.toBeInTheDocument();

    const input = screen.getByPlaceholderText("Ask Presum anything...");
    fireEvent.change(input, { target: { value: "Why does pulpitis pain linger after cold?" } });
    fireEvent.click(screen.getByRole("button", { name: "Send message" }));
    expect(onSendMessage).toHaveBeenCalledWith("Why does pulpitis pain linger after cold?", undefined);
  });

  it("renders MobileBottomNav with Home, Chat, History, and Profile actions", () => {
    const onSelectTab = vi.fn();
    render(<MobileBottomNav activeTab="chat" onSelectTab={onSelectTab} />);

    expect(screen.getByRole("button", { name: "Home" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Chat" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "History" })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Profile" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "History" }));
    expect(onSelectTab).toHaveBeenCalledWith("history");
  });

  it("renders AuthModal register tab with DR. Sristi Biswal example and Academic Program selector", () => {
    render(<AuthModal isOpen={true} onClose={vi.fn()} onSuccess={vi.fn()} />);

    fireEvent.click(screen.getByRole("button", { name: "Create Account" }));

    expect(screen.getByPlaceholderText("e.g., DR. Sristi Biswal")).toBeInTheDocument();
    const programSelect = screen.getByLabelText("Academic Program / Level") as HTMLSelectElement;
    expect(programSelect.value).toBe("BDS Student");
    fireEvent.change(programSelect, { target: { value: "Dental Intern" } });
    expect(programSelect.value).toBe("Dental Intern");
  });
});
