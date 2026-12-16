"use client";

import React, { useState, useEffect, useRef, useMemo, useCallback, useSyncExternalStore } from "react";
import { Sidebar } from "./Sidebar";
import { ChatHeader } from "./ChatHeader";
import { ContextTelemetryPanel } from "./ContextTelemetryPanel";
import { MobileBottomNav, MobileTab } from "./MobileBottomNav";
import { ChatView } from "../chat/ChatView";
import { AmbientBackground } from "../visual/AmbientBackground";
import { StudyToolsModal } from "../study/StudyToolsModal";
import { LibraryModal } from "../documents/LibraryModal";
import { AuthModal } from "../auth/AuthModal";
import { ProfileSettingsModal } from "../settings/ProfileSettingsModal";
import {
  studyApi,
  API_BASE_URL,
  AuthUser,
  StudentProfile,
  ChatMessage,
  ConversationItem,
  StudyDocument,
  HealthStatus,
} from "@/services/api";

export function AppShell() {
  const [authUser, setAuthUser] = useState<AuthUser | null>(null);
  const [userProfile, setUserProfile] = useState<StudentProfile | null>(null);
  const [isAuthModalOpen, setIsAuthModalOpen] = useState(false);
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const [conversations, setConversations] = useState<ConversationItem[]>([]);
  const [currentConversationId, setCurrentConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [documents, setDocuments] = useState<StudyDocument[]>([]);
  const [attachedDoc, setAttachedDoc] = useState<{ id: string; filename: string } | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [streamStatus, setStreamStatus] = useState<string | undefined>(undefined);
  const [isSidebarOpen, setIsSidebarOpen] = useState(false);
  const isDesktop = useSyncExternalStore(
    (onStoreChange) => {
      if (typeof window === "undefined") return () => {};
      window.addEventListener("resize", onStoreChange);
      return () => window.removeEventListener("resize", onStoreChange);
    },
    () => (typeof window !== "undefined" ? window.innerWidth >= 1280 : true),
    () => true
  );
  const [contextPanelOverride, setContextPanelOverride] = useState<boolean | null>(null);
  const isContextPanelOpen = contextPanelOverride ?? isDesktop;
  const [isSearchOpen, setIsSearchOpen] = useState(false);
  const [isStudyModalOpen, setIsStudyModalOpen] = useState(false);
  const [isLibraryModalOpen, setIsLibraryModalOpen] = useState(false);
  const [healthStatus, setHealthStatus] = useState<HealthStatus>({ status: "healthy" });
  const [errorBanner, setErrorBanner] = useState<{
    message: string;
    requiresAuth?: boolean;
  } | null>(null);
  const [composerText, setComposerText] = useState("");
  const [selectedModel, setSelectedModel] = useState("auto");
  const [mobileTab, setMobileTab] = useState<MobileTab>("chat");

  const abortControllerRef = useRef<AbortController | null>(null);

  const selectConversation = useCallback(async (id: string) => {
    setCurrentConversationId(id);
    const msgs = await studyApi.getMessages(id);
    setMessages(msgs);
    setIsSidebarOpen(false);
    setMobileTab("chat");
  }, []);

  const checkHealthAndInit = useCallback(async () => {
    const health = await studyApi.checkHealth();
    setHealthStatus(health);
    if (health.status === "offline") {
      setErrorBanner({
        message: `Backend unreachable at ${API_BASE_URL}. Start the FastAPI server or check NEXT_PUBLIC_API_BASE_URL.`,
      });
    } else {
      setErrorBanner(null);
    }

    if (!(await studyApi.ensureSession())) {
      return;
    }

    const me = await studyApi.getMe();
    if (!me) {
      setAuthUser(null);
      return;
    }

    setAuthUser(me);
    const [prof, convs, docs] = await Promise.all([
      studyApi.getProfile(),
      studyApi.getConversations(),
      studyApi.getDocuments(),
    ]);
    setUserProfile(prof);
    setConversations(convs);
    setDocuments(docs);
    if (convs.length > 0) {
      await selectConversation(convs[0].id);
    }
  }, [selectConversation]);

  useEffect(() => {
    let cancelled = false;
    async function init() {
      const health = await studyApi.checkHealth();
      if (cancelled) return;
      setHealthStatus(health);
      if (health.status === "offline") {
        setErrorBanner({
          message: `Backend unreachable at ${API_BASE_URL}. Start the FastAPI server or check NEXT_PUBLIC_API_BASE_URL.`,
        });
      }

      if (!(await studyApi.ensureSession()) || cancelled) return;
      const me = await studyApi.getMe();
      if (!me || cancelled) {
        if (!cancelled) setAuthUser(null);
        return;
      }

      setAuthUser(me);
      const [prof, convs, docs] = await Promise.all([
        studyApi.getProfile(),
        studyApi.getConversations(),
        studyApi.getDocuments(),
      ]);
      if (cancelled) return;
      setUserProfile(prof);
      setConversations(convs);
      setDocuments(docs);
      if (convs.length > 0) {
        const msgs = await studyApi.getMessages(convs[0].id);
        if (!cancelled) {
          setCurrentConversationId(convs[0].id);
          setMessages(msgs);
        }
      }
    }
    void init();
    return () => {
      cancelled = true;
    };
  }, []);

  const handleAuthSuccess = async () => {
    setErrorBanner(null);
    await checkHealthAndInit();
  };

  const handleLogout = () => {
    void studyApi.logout();
    setAuthUser(null);
    setUserProfile(null);
    setConversations([]);
    setDocuments([]);
    setMessages([]);
    setCurrentConversationId(null);
  };

  const handleNewChat = () => {
    abortControllerRef.current?.abort();
    setCurrentConversationId(null);
    setMessages([]);
    setErrorBanner(null);
    setIsSidebarOpen(false);
    setMobileTab("home");
  };

  const handleDeleteConversation = async (id: string) => {
    const success = await studyApi.deleteConversation(id);
    if (success) {
      setConversations((prev) => prev.filter((c) => c.id !== id));
      if (currentConversationId === id) {
        handleNewChat();
      }
    }
  };

  const runChatStream = async (
    text: string,
    assistantMsgId: string,
    documentId?: string
  ) => {
    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    setIsLoading(true);
    setStreamStatus("Connecting to Presum AI...");
    setErrorBanner(null);
    let hasReceivedToken = false;

    try {
      await studyApi.streamChat(
        text,
        currentConversationId || undefined,
        documentId,
        {
          onStart: async (data) => {
            if (!currentConversationId && data.conversation_id) {
              setCurrentConversationId(data.conversation_id);
              if (authUser) {
                const updatedConvs = await studyApi.getConversations();
                setConversations(updatedConvs);
              }
            }
          },
          onStatus: (data) => {
            if (data.message) {
              setStreamStatus(data.message);
            }
          },
          onToken: (data) => {
            hasReceivedToken = true;
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === assistantMsgId
                  ? {
                      ...msg,
                      content: msg.content + data.token,
                      provider: data.provider || msg.provider,
                      model: data.model || msg.model,
                    }
                  : msg
              )
            );
          },
          onCitation: (data) => {
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === assistantMsgId
                  ? { ...msg, citations: data.citations }
                  : msg
              )
            );
          },
          onEnd: (data) => {
            setMessages((prev) =>
              prev.map((msg) =>
                msg.id === assistantMsgId
                  ? {
                      ...msg,
                      content: data.answer || msg.content,
                      provider: data.provider || msg.provider,
                      model: data.model || msg.model,
                      latency_ms: data.latency_ms,
                      citations: data.citations || msg.citations,
                    }
                  : msg
              )
            );
          },
          onError: (err, statusCode) => {
            const requiresAuth = statusCode === 401;
            setErrorBanner({
              message: err,
              requiresAuth,
            });
            if (!hasReceivedToken) {
              setMessages((prev) =>
                prev.map((msg) =>
                  msg.id === assistantMsgId
                    ? {
                        ...msg,
                        content: requiresAuth
                          ? "Please sign in to chat with Presum AI."
                          : `Unable to complete response: ${err}`,
                      }
                    : msg
                )
              );
            }
          },
        },
        controller.signal
      );
    } catch (e: unknown) {
      const msgText = e instanceof Error ? e.message : "Network connection failed.";
      setErrorBanner({ message: msgText });
      if (!hasReceivedToken) {
        setMessages((prev) =>
          prev.map((msg) =>
            msg.id === assistantMsgId
              ? {
                  ...msg,
                  content: "Connection error while contacting Presum AI. Please retry.",
                }
              : msg
          )
        );
      }
    } finally {
      setIsLoading(false);
      setStreamStatus(undefined);
    }
  };

  const handleSendMessage = async (text: string, documentId?: string) => {
    const nowIso = new Date().toISOString();
    const userMsg: ChatMessage = {
      id: `usr-${Date.now()}`,
      role: "user",
      content: text,
      created_at: nowIso,
    };

    const assistantMsgId = `ast-${Date.now() + 1}`;
    const assistantPlaceholder: ChatMessage = {
      id: assistantMsgId,
      role: "assistant",
      content: "",
      created_at: nowIso,
    };

    setMessages((prev) => [...prev, userMsg, assistantPlaceholder]);
    setMobileTab("chat");
    await runChatStream(text, assistantMsgId, documentId || attachedDoc?.id);
  };

  const handleRegenerateMessage = async (assistantMessageId: string) => {
    if (isLoading) return;
    const idx = messages.findIndex((m) => m.id === assistantMessageId);
    if (idx <= 0) return;

    let promptText = "";
    for (let i = idx - 1; i >= 0; i--) {
      if (messages[i].role === "user") {
        promptText = messages[i].content;
        break;
      }
    }
    if (!promptText) return;

    setMessages((prev) =>
      prev.map((m) =>
        m.id === assistantMessageId
          ? {
              ...m,
              content: "",
              citations: undefined,
              latency_ms: undefined,
              created_at: new Date().toISOString(),
            }
          : m
      )
    );
    await runChatStream(promptText, assistantMessageId, attachedDoc?.id);
  };

  const handleStopStreaming = () => {
    abortControllerRef.current?.abort();
    setIsLoading(false);
    setStreamStatus(undefined);
  };

  const handleUploadDocument = async (file: File): Promise<StudyDocument> => {
    const doc = await studyApi.uploadDocument(file);
    setDocuments((prev) => [doc, ...prev]);
    return doc;
  };

  const latestAssistantMessage = useMemo(() => {
    for (let i = messages.length - 1; i >= 0; i--) {
      if (messages[i].role === "assistant") return messages[i];
    }
    return undefined;
  }, [messages]);

  const currentTitle =
    conversations.find((c) => c.id === currentConversationId)?.title ||
    (messages.length > 0 ? "Active Research Session" : "New Chat");

  const handleMobileTab = (tab: MobileTab) => {
    setMobileTab(tab);
    if (tab === "home") {
      handleNewChat();
    } else if (tab === "history") {
      setIsSidebarOpen(true);
    } else if (tab === "profile") {
      if (authUser) {
        setIsSettingsOpen(true);
      } else {
        setIsAuthModalOpen(true);
      }
    } else if (tab === "chat") {
      setIsSidebarOpen(false);
    }
  };

  return (
    <div className="relative flex h-screen w-screen overflow-hidden bg-[#07090E] text-[#F8FAFC]">
      <AmbientBackground />

      {/* Left Sidebar (260px on xl, drawer on < xl) */}
      <Sidebar
        conversations={conversations}
        currentConversationId={currentConversationId}
        onSelectConversation={selectConversation}
        onNewChat={handleNewChat}
        onDeleteConversation={handleDeleteConversation}
        onOpenStudyTools={() => setIsStudyModalOpen(true)}
        onOpenLibrary={() => setIsLibraryModalOpen(true)}
        onOpenSettings={() => (authUser ? setIsSettingsOpen(true) : setIsAuthModalOpen(true))}
        onOpenAuth={() => setIsAuthModalOpen(true)}
        authUser={authUser}
        userProfile={userProfile}
        isBackendOnline={healthStatus.status !== "offline"}
        isOpen={isSidebarOpen}
        onToggleOpen={() => setIsSidebarOpen((prev) => !prev)}
      />

      {/* Center Chat Workspace (Fluid) */}
      <div className="relative z-10 flex-1 flex flex-col min-w-0 h-full overflow-hidden">
        <ChatHeader
          title={currentTitle}
          selectedModel={selectedModel}
          onSelectModel={setSelectedModel}
          onOpenSidebar={() => setIsSidebarOpen(true)}
          onToggleSearch={() => setIsSearchOpen((prev) => !prev)}
          onToggleHistory={() => setIsSidebarOpen((prev) => !prev)}
          onToggleContextPanel={() => setContextPanelOverride(!isContextPanelOpen)}
          onOpenSettings={() => (authUser ? setIsSettingsOpen(true) : setIsAuthModalOpen(true))}
          isContextPanelOpen={isContextPanelOpen}
          isBackendOnline={healthStatus.status !== "offline"}
        />

        <ChatView
          messages={messages}
          isLoading={isLoading}
          streamStatus={streamStatus}
          errorBanner={errorBanner}
          onDismissError={() => setErrorBanner(null)}
          onRetryConnection={checkHealthAndInit}
          onOpenAuth={() => setIsAuthModalOpen(true)}
          onSendMessage={handleSendMessage}
          onStopStreaming={handleStopStreaming}
          onRegenerateMessage={handleRegenerateMessage}
          onUploadDocument={handleUploadDocument}
          attachedDoc={attachedDoc}
          onAttachDoc={(doc) => setAttachedDoc(doc)}
          onClearAttachedDoc={() => setAttachedDoc(null)}
          composerText={composerText}
          onComposerTextChange={setComposerText}
          isSearchOpen={isSearchOpen}
          onCloseSearch={() => setIsSearchOpen(false)}
        />
      </div>

      {/* Right Context & Telemetry Panel (280px collapsible on xl, drawer on < xl) */}
      <ContextTelemetryPanel
        isOpen={isContextPanelOpen}
        onClose={() => setContextPanelOverride(false)}
        conversationId={currentConversationId}
        latestAssistantMessage={latestAssistantMessage}
        documents={documents}
        activeDocumentId={attachedDoc?.id}
        onSelectDocument={(docId) => {
          if (!docId) {
            setAttachedDoc(null);
            return;
          }
          const found = documents.find((d) => d.id === docId);
          if (found) setAttachedDoc({ id: found.id, filename: found.filename });
        }}
        healthStatus={healthStatus}
        selectedModelProfile={selectedModel}
      />

      {/* Mobile Bottom Navigation (< 768px) */}
      <MobileBottomNav activeTab={mobileTab} onSelectTab={handleMobileTab} />

      {/* Modals */}
      <StudyToolsModal
        isOpen={isStudyModalOpen}
        onClose={() => setIsStudyModalOpen(false)}
      />

      <LibraryModal
        isOpen={isLibraryModalOpen}
        onClose={() => setIsLibraryModalOpen(false)}
        onSelectDocumentForChat={(doc) => {
          setAttachedDoc({ id: doc.id, filename: doc.filename });
          setComposerText(`Summarize the key concepts from ${doc.filename}.`);
          setIsLibraryModalOpen(false);
        }}
      />

      <ProfileSettingsModal
        isOpen={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
        authUser={authUser}
        profile={userProfile}
        onProfileUpdated={(updated) => setUserProfile(updated)}
        onLogout={handleLogout}
      />

      <AuthModal
        isOpen={isAuthModalOpen}
        onClose={() => setIsAuthModalOpen(false)}
        onSuccess={handleAuthSuccess}
      />
    </div>
  );
}
