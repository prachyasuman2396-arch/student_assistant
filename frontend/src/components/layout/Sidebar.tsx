"use client";

import React, { useMemo, useState, useSyncExternalStore } from "react";
import {
  Plus,
  Search,
  MessageSquare,
  BookOpen,
  History,
  GraduationCap,
  Trash2,
  Settings,
  LogIn,
  X,
} from "lucide-react";
import { AuthUser, ConversationItem, StudentProfile } from "@/services/api";
import { PresumLogo } from "@/components/visual/PresumLogo";

interface SidebarProps {
  conversations: ConversationItem[];
  currentConversationId: string | null;
  onSelectConversation: (id: string) => void;
  onNewChat: () => void;
  onDeleteConversation: (id: string) => void;
  onOpenStudyTools?: () => void;
  onOpenLibrary?: () => void;
  onOpenSettings?: () => void;
  onOpenAuth?: () => void;
  onFocusSearch?: () => void;
  authUser?: AuthUser | null;
  userProfile?: StudentProfile | null;
  isBackendOnline?: boolean;
  isOpen: boolean;
  onToggleOpen: () => void;
}

function getInitials(name: string): string {
  const parts = name.trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return "PA";
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
}

function categorizeConversations(convs: ConversationItem[], startOfToday: number | null) {
  if (startOfToday === null) {
    return convs.length > 0 ? [{ label: "Recent", items: convs }] : [];
  }
  const oneDay = 86_400_000;

  const groups: { label: string; items: ConversationItem[] }[] = [
    { label: "Today", items: [] },
    { label: "Yesterday", items: [] },
    { label: "Previous 7 Days", items: [] },
    { label: "Earlier", items: [] },
  ];

  for (const conv of convs) {
    const ts = new Date(conv.updated_at || conv.created_at).getTime();
    if (Number.isNaN(ts) || ts >= startOfToday) {
      groups[0].items.push(conv);
    } else if (ts >= startOfToday - oneDay) {
      groups[1].items.push(conv);
    } else if (ts >= startOfToday - 7 * oneDay) {
      groups[2].items.push(conv);
    } else {
      groups[3].items.push(conv);
    }
  }

  return groups.filter((g) => g.items.length > 0);
}

function useIsClient() {
  return useSyncExternalStore(
    () => () => {},
    () => true,
    () => false
  );
}

export function Sidebar({
  conversations,
  currentConversationId,
  onSelectConversation,
  onNewChat,
  onDeleteConversation,
  onOpenStudyTools,
  onOpenLibrary,
  onOpenSettings,
  onOpenAuth,
  authUser,
  userProfile,
  isBackendOnline = true,
  isOpen,
  onToggleOpen,
}: SidebarProps) {
  const [searchQuery, setSearchQuery] = useState("");
  const isClient = useIsClient();
  const searchInputRef = React.useRef<HTMLInputElement>(null);

  const filteredConversations = useMemo(
    () =>
      conversations.filter((c) =>
        c.title.toLowerCase().includes(searchQuery.toLowerCase())
      ),
    [conversations, searchQuery]
  );

  const grouped = useMemo(() => {
    if (!isClient) {
      return categorizeConversations(filteredConversations, null);
    }
    const now = new Date();
    const todayStart = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
    return categorizeConversations(filteredConversations, todayStart);
  }, [filteredConversations, isClient]);

  return (
    <>
      {/* Backdrop for mobile / tablet drawer */}
      {isOpen && (
        <div
          onClick={onToggleOpen}
          className="fixed inset-0 bg-black/65 backdrop-blur-xs z-30 xl:hidden"
          aria-hidden="true"
        />
      )}

      <aside
        aria-label="Primary sidebar"
        className={`fixed top-0 bottom-0 left-0 z-40 flex flex-col w-[260px] shrink-0 bg-[#0D1219]/95 backdrop-blur-xl border-r border-[#1E293B] transition-transform duration-300 ease-in-out xl:static xl:translate-x-0 ${
          isOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        {/* Brand Header & + New Chat */}
        <div className="p-4 border-b border-[#1E293B]">
          <div className="flex items-center justify-between mb-4">
            <div className="flex items-center gap-2.5">
              <PresumLogo size={34} className="shrink-0" />
              <div>
                <h1 className="font-semibold text-[15px] tracking-tight text-[#F8FAFC] leading-tight">
                  Presum AI
                </h1>
                <div className="flex items-center gap-1.5 mt-0.5">
                  <span
                    className={`w-2 h-2 rounded-full ${
                      isBackendOnline
                        ? "bg-[#00E676] shadow-[0_0_8px_#00E676]"
                        : "bg-rose-500"
                    }`}
                  />
                  <span className="text-[11px] font-medium text-[#94A3B8]">
                    {isBackendOnline ? "Online" : "Offline"}
                  </span>
                </div>
              </div>
            </div>

            <button
              type="button"
              onClick={onToggleOpen}
              aria-label="Close sidebar"
              className="xl:hidden p-1.5 rounded-lg text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-[#111822] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <button
            type="button"
            onClick={onNewChat}
            className="w-full flex items-center justify-center gap-2 py-2.5 px-3.5 rounded-xl bg-[#10B981]/10 hover:bg-[#10B981]/20 border border-[#10B981] text-[#00E676] text-xs font-semibold tracking-wide shadow-[0_0_16px_rgba(16,185,129,0.16)] hover:shadow-[0_0_20px_rgba(16,185,129,0.28)] transition-all duration-200 cursor-pointer active:scale-[0.98]"
          >
            <Plus className="w-4 h-4" />
            <span>+ New Chat</span>
          </button>
        </div>

        {/* Workspace Modules */}
        <div className="px-3 pt-3 pb-2.5 space-y-1 text-xs text-[#94A3B8] border-b border-[#1E293B]">
          <button
            type="button"
            onClick={onOpenLibrary}
            className="w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg hover:bg-[#111822] hover:text-[#F8FAFC] transition-colors text-left cursor-pointer"
          >
            <BookOpen className="w-3.5 h-3.5 text-[#10B981]" />
            <span>Textbook Library</span>
          </button>

          <button
            type="button"
            onClick={onOpenStudyTools}
            className="w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg hover:bg-[#111822] hover:text-[#F8FAFC] transition-colors text-left cursor-pointer"
          >
            <GraduationCap className="w-3.5 h-3.5 text-[#2563EB]" />
            <span>Study Workflows</span>
          </button>
        </div>

        {/* Search Filter */}
        <div className="p-3 pb-2">
          <div className="relative">
            <Search className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 text-[#94A3B8]" />
            <input
              ref={searchInputRef}
              type="text"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              placeholder="Filter recent chats..."
              aria-label="Filter recent chats"
              className="w-full pl-8 pr-2.5 py-1.5 rounded-lg bg-[#111822] border border-[#1E293B] focus:border-[#10B981] outline-none text-xs text-[#F8FAFC] placeholder-[#94A3B8]"
            />
          </div>
        </div>

        {/* Categorized RECENT CHATS */}
        <div className="flex-1 overflow-y-auto px-2.5 py-1 space-y-3">
          <div className="px-2 pt-1 text-[10px] font-bold tracking-widest uppercase text-[#94A3B8]">
            RECENT CHATS
          </div>

          {grouped.length === 0 ? (
            <div className="px-3 py-6 text-center text-xs text-[#94A3B8]">
              {searchQuery ? "No matching chats found." : "No recent chats yet."}
            </div>
          ) : (
            grouped.map((group) => (
              <div key={group.label} className="space-y-1">
                <div className="px-2 text-[10px] font-medium text-[#64748B] uppercase tracking-wider">
                  {group.label}
                </div>
                {group.items.map((conv) => {
                  const isActive = conv.id === currentConversationId;
                  return (
                    <div
                      key={conv.id}
                      onClick={() => onSelectConversation(conv.id)}
                      role="button"
                      tabIndex={0}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" || e.key === " ") {
                          e.preventDefault();
                          onSelectConversation(conv.id);
                        }
                      }}
                      className={`group relative flex items-center justify-between px-2.5 py-2 rounded-xl text-xs transition-all cursor-pointer border ${
                        isActive
                          ? "bg-[#111822] text-[#F8FAFC] font-medium border-[#10B981]/60 shadow-[0_0_12px_rgba(16,185,129,0.12)]"
                          : "border-transparent text-[#94A3B8] hover:bg-[#111822]/70 hover:text-[#F8FAFC] hover:border-[#1E293B]"
                      }`}
                    >
                      <div className="flex items-center gap-2 truncate mr-2">
                        <span
                          className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                            isActive ? "bg-[#00E676] shadow-[0_0_6px_#00E676]" : "bg-[#1E293B]"
                          }`}
                        />
                        <MessageSquare
                          className={`w-3.5 h-3.5 shrink-0 ${
                            isActive ? "text-[#10B981]" : "text-[#64748B]"
                          }`}
                        />
                        <span className="truncate">{conv.title}</span>
                      </div>

                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onDeleteConversation(conv.id);
                        }}
                        title="Delete chat"
                        aria-label={`Delete ${conv.title}`}
                        className="opacity-0 group-hover:opacity-100 focus:opacity-100 p-1 rounded hover:text-rose-400 transition-opacity cursor-pointer"
                      >
                        <Trash2 className="w-3 h-3" />
                      </button>
                    </div>
                  );
                })}
              </div>
            ))
          )}
        </div>

        {/* Bottom User Profile & Quick Actions */}
        <div className="p-3 border-t border-[#1E293B] bg-[#07090E]/60">
          {authUser ? (
            <div className="flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={onOpenSettings}
                className="flex-1 min-w-0 flex items-center gap-2.5 px-2 py-1.5 rounded-xl hover:bg-[#111822] transition-colors cursor-pointer text-left"
              >
                <div className="w-8 h-8 rounded-full bg-gradient-to-tr from-[#10B981] to-[#2563EB] text-[#F8FAFC] flex items-center justify-center font-semibold text-xs shrink-0 shadow-sm">
                  {getInitials(
                    userProfile?.preferred_name || authUser.full_name || authUser.email
                  )}
                </div>
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-[#F8FAFC] truncate">
                    {userProfile?.preferred_name || authUser.full_name || authUser.email}
                  </div>
                  <div className="text-[10px] text-[#94A3B8] truncate">
                    {userProfile?.current_level || authUser.academic_level}
                  </div>
                </div>
              </button>

              <div className="flex items-center gap-1 shrink-0">
                <button
                  type="button"
                  onClick={() => searchInputRef.current?.focus()}
                  aria-label="History search"
                  title="History"
                  className="p-1.5 rounded-lg text-[#94A3B8] hover:text-[#2563EB] hover:bg-[#111822] transition-colors cursor-pointer"
                >
                  <History className="w-4 h-4" />
                </button>
                <button
                  type="button"
                  onClick={onOpenSettings}
                  aria-label="Profile settings"
                  title="Settings"
                  className="p-1.5 rounded-lg text-[#94A3B8] hover:text-[#10B981] hover:bg-[#111822] transition-colors cursor-pointer"
                >
                  <Settings className="w-4 h-4" />
                </button>
              </div>
            </div>
          ) : (
            <button
              type="button"
              onClick={onOpenAuth}
              className="w-full flex items-center gap-2.5 px-3 py-2.5 rounded-xl bg-[#2563EB]/15 hover:bg-[#2563EB]/25 border border-[#2563EB]/50 text-left transition-colors cursor-pointer"
            >
              <div className="w-8 h-8 rounded-full bg-[#2563EB] text-[#F8FAFC] flex items-center justify-center shrink-0">
                <LogIn className="w-4 h-4" />
              </div>
              <div className="min-w-0">
                <div className="text-xs font-semibold text-[#F8FAFC]">
                  Sign In / Register
                </div>
                <div className="text-[10px] text-[#94A3B8] truncate">
                  Sync history, docs & memory
                </div>
              </div>
            </button>
          )}
        </div>
      </aside>
    </>
  );
}
