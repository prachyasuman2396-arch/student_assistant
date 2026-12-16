"use client";

import React, { useRef, useEffect, useState } from "react";
import { AlertTriangle, Search, X, LogIn, RefreshCw } from "lucide-react";
import { ChatMessage, StudyDocument } from "@/services/api";
import { PresumLogo } from "@/components/visual/PresumLogo";
import { SuggestedPrompts } from "@/components/chat/SuggestedPrompts";
import { ChatComposer } from "@/components/chat/ChatComposer";
import { UserMessage } from "@/components/chat/UserMessage";
import { AssistantMessage } from "@/components/chat/AssistantMessage";

interface ChatViewProps {
  messages: ChatMessage[];
  isLoading: boolean;
  streamStatus?: string;
  errorBanner?: { message: string; requiresAuth?: boolean } | null;
  onDismissError?: () => void;
  onRetryConnection?: () => void;
  onOpenAuth?: () => void;
  onSendMessage: (text: string, documentId?: string) => void;
  onStopStreaming?: () => void;
  onRegenerateMessage?: (assistantMessageId: string) => void;
  onUploadDocument: (file: File) => Promise<StudyDocument>;
  attachedDoc?: { id: string; filename: string } | null;
  onAttachDoc?: (doc: { id: string; filename: string }) => void;
  onClearAttachedDoc?: () => void;
  composerText: string;
  onComposerTextChange: (text: string) => void;
  isSearchOpen: boolean;
  onCloseSearch: () => void;
}

export function ChatView({
  messages,
  isLoading,
  streamStatus,
  errorBanner,
  onDismissError,
  onRetryConnection,
  onOpenAuth,
  onSendMessage,
  onStopStreaming,
  onRegenerateMessage,
  onUploadDocument,
  attachedDoc,
  onAttachDoc,
  onClearAttachedDoc,
  composerText,
  onComposerTextChange,
  isSearchOpen,
  onCloseSearch,
}: ChatViewProps) {
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const [messageFilter, setMessageFilter] = useState("");

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView?.({ behavior: "smooth" });
  }, [messages, isLoading]);

  const visibleMessages = messageFilter.trim()
    ? messages.filter((m) =>
        m.content.toLowerCase().includes(messageFilter.trim().toLowerCase())
      )
    : messages;

  const isConversationEmpty = messages.length === 0;

  return (
    <div className="relative flex-1 flex flex-col min-h-0 overflow-hidden pb-14 md:pb-0">
      {/* Inline Message Search Bar */}
      {isSearchOpen && (
        <div className="px-4 py-2.5 bg-[#0D1219] border-b border-[#1E293B] flex items-center gap-2">
          <Search className="w-4 h-4 text-[#2563EB] shrink-0" />
          <input
            type="text"
            value={messageFilter}
            onChange={(e) => setMessageFilter(e.target.value)}
            placeholder="Search messages in this conversation..."
            aria-label="Search messages in conversation"
            autoFocus
            className="flex-1 bg-transparent outline-none text-xs sm:text-sm text-[#F8FAFC] placeholder-[#94A3B8]"
          />
          <button
            type="button"
            onClick={() => {
              setMessageFilter("");
              onCloseSearch();
            }}
            aria-label="Close message search"
            className="p-1 rounded-lg text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      )}

      {/* Graceful Error Banner */}
      {errorBanner && (
        <div
          role="alert"
          className="mx-4 mt-3 px-4 py-2.5 rounded-xl bg-rose-950/50 border border-rose-500/50 text-xs text-rose-200 flex flex-wrap items-center justify-between gap-2"
        >
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
            <span>{errorBanner.message}</span>
          </div>
          <div className="flex items-center gap-2">
            {errorBanner.requiresAuth && onOpenAuth && (
              <button
                type="button"
                onClick={onOpenAuth}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#2563EB] hover:bg-[#1D4ED8] text-white font-medium cursor-pointer"
              >
                <LogIn className="w-3 h-3" />
                Sign In
              </button>
            )}
            {onRetryConnection && !errorBanner.requiresAuth && (
              <button
                type="button"
                onClick={onRetryConnection}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-[#111822] hover:bg-[#1E293B] border border-[#1E293B] text-[#F8FAFC] font-medium cursor-pointer"
              >
                <RefreshCw className="w-3 h-3" />
                Retry
              </button>
            )}
            {onDismissError && (
              <button
                type="button"
                onClick={onDismissError}
                aria-label="Dismiss error"
                className="p-1 rounded hover:bg-rose-900/40 cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        </div>
      )}

      {/* Scrollable Feed / Welcome Screen */}
      <div className="flex-1 overflow-y-auto px-4 md:px-6 py-5 flex flex-col items-center">
        {isConversationEmpty ? (
          <div className="w-full max-w-2xl flex flex-col items-center text-center my-auto py-6">
            <div className="relative mb-5">
              <div
                className="absolute -inset-4 rounded-full blur-2xl opacity-45"
                style={{
                  background:
                    "radial-gradient(circle, rgba(16,185,129,0.5) 0%, rgba(37,99,235,0.35) 60%, transparent 100%)",
                }}
              />
              <PresumLogo size={64} className="relative" />
            </div>

            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[#10B981]/10 border border-[#10B981]/35 text-[#00E676] text-xs font-semibold mb-3">
              <span className="w-1.5 h-1.5 rounded-full bg-[#00E676] animate-pulse" />
              <span>Presum AI Workspace</span>
            </div>

            <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-[#F8FAFC] mb-2">
              Ask Presum anything.
            </h1>

            <p className="text-xs sm:text-sm text-[#94A3B8] max-w-lg leading-relaxed">
              Dual-LLM reasoning with grounded textbook RAG, biomedical literature search, and real-time response telemetry.
            </p>

            <SuggestedPrompts
              variant="cards"
              onSelectPrompt={(promptText) => onComposerTextChange(promptText)}
            />
          </div>
        ) : (
          <div className="w-full max-w-3xl flex flex-col pt-1 pb-4">
            {visibleMessages.map((m, index) => {
              const isLast = index === visibleMessages.length - 1;
              return (
                <React.Fragment key={m.id}>
                  {m.role === "user" ? (
                    <UserMessage content={m.content} createdAt={m.created_at} />
                  ) : (
                    <AssistantMessage
                      content={m.content}
                      provider={m.provider}
                      model={m.model}
                      latencyMs={m.latency_ms}
                      citations={m.citations}
                      createdAt={m.created_at}
                      isStreaming={isLoading && isLast}
                      statusText={isLoading && isLast ? streamStatus : undefined}
                      onRegenerate={
                        onRegenerateMessage
                          ? () => onRegenerateMessage(m.id)
                          : undefined
                      }
                    />
                  )}
                </React.Fragment>
              );
            })}

            <div ref={messagesEndRef} />
          </div>
        )}
      </div>

      {/* Bottom Dock: Quick-Prompt Pills + Glowing Emerald Input Bar */}
      <div className="w-full z-10 border-t border-[#1E293B]/60 bg-[#07090E]/80 backdrop-blur-md">
        <ChatComposer
          onSendMessage={onSendMessage}
          onStopStreaming={onStopStreaming}
          isLoading={isLoading}
          onUploadDocument={onUploadDocument}
          attachedDoc={attachedDoc}
          onAttachDoc={onAttachDoc}
          onClearAttachedDoc={onClearAttachedDoc}
          initialText={composerText}
          onTextChange={onComposerTextChange}
        />
      </div>
    </div>
  );
}
