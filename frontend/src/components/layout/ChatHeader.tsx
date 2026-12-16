"use client";

import React from "react";
import {
  Menu,
  Search,
  History,
  Settings,
  PanelRight,
  ChevronDown,
  Cpu,
} from "lucide-react";

export interface ModelOption {
  id: string;
  label: string;
  provider: string;
}

export const PRESUM_MODELS: ModelOption[] = [
  { id: "auto", label: "Auto Router (Groq + Gemini)", provider: "router" },
  { id: "openai/gpt-oss-120b", label: "Groq · gpt-oss-120b", provider: "groq" },
  { id: "openai/gpt-oss-20b", label: "Groq · gpt-oss-20b (Fast)", provider: "groq" },
  { id: "gemini-3.8-flash", label: "Gemini · 3.8-flash", provider: "gemini" },
  { id: "gemini-3.5-flash-lite", label: "Gemini · 3.5-flash-lite", provider: "gemini" },
];

interface ChatHeaderProps {
  title: string;
  selectedModel: string;
  onSelectModel: (modelId: string) => void;
  onOpenSidebar: () => void;
  onToggleSearch: () => void;
  onToggleHistory: () => void;
  onToggleContextPanel: () => void;
  onOpenSettings: () => void;
  isContextPanelOpen: boolean;
  isBackendOnline?: boolean;
}

export function ChatHeader({
  title,
  selectedModel,
  onSelectModel,
  onOpenSidebar,
  onToggleSearch,
  onToggleHistory,
  onToggleContextPanel,
  onOpenSettings,
  isContextPanelOpen,
  isBackendOnline = true,
}: ChatHeaderProps) {
  return (
    <header className="sticky top-0 z-20 flex items-center justify-between gap-3 px-4 py-3 bg-[#0D1219]/90 backdrop-blur-xl border-b border-[#1E293B]">
      {/* Left: Drawer trigger + Conversation title */}
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onOpenSidebar}
          aria-label="Open navigation sidebar"
          className="xl:hidden p-1.5 rounded-lg text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-[#111822] border border-transparent hover:border-[#1E293B] cursor-pointer"
        >
          <Menu className="w-5 h-5" />
        </button>

        <div className="flex items-center gap-2 min-w-0">
          <span
            className={`w-2 h-2 rounded-full shrink-0 ${
              isBackendOnline
                ? "bg-[#00E676] shadow-[0_0_8px_#00E676]"
                : "bg-rose-500"
            }`}
          />
          <h2 className="text-sm font-semibold text-[#F8FAFC] truncate max-w-[160px] sm:max-w-[260px] md:max-w-sm">
            {title || "New Chat"}
          </h2>
        </div>

        {/* Model Selector Dropdown */}
        <div className="hidden sm:flex items-center relative">
          <Cpu className="w-3.5 h-3.5 text-[#10B981] absolute left-2.5 pointer-events-none" />
          <select
            aria-label="Select model routing profile"
            value={selectedModel}
            onChange={(e) => onSelectModel(e.target.value)}
            className="appearance-none pl-8 pr-7 py-1.5 rounded-lg bg-[#111822] border border-[#1E293B] hover:border-[#2563EB]/60 focus:border-[#10B981] outline-none text-xs font-medium text-[#F8FAFC] cursor-pointer transition-colors"
          >
            {PRESUM_MODELS.map((m) => (
              <option key={m.id} value={m.id} className="bg-[#0D1219] text-[#F8FAFC]">
                {m.label}
              </option>
            ))}
          </select>
          <ChevronDown className="w-3.5 h-3.5 text-[#94A3B8] absolute right-2 pointer-events-none" />
        </div>
      </div>

      {/* Right: Royal-blue interactive quick actions */}
      <div className="flex items-center gap-1.5 shrink-0">
        <button
          type="button"
          onClick={onToggleSearch}
          aria-label="Search messages"
          title="Search messages"
          className="p-2 rounded-lg bg-[#0F1E3D]/60 hover:bg-[#2563EB]/25 text-[#60A5FA] hover:text-[#F8FAFC] border border-[#2563EB]/40 transition-colors cursor-pointer"
        >
          <Search className="w-4 h-4" />
        </button>

        <button
          type="button"
          onClick={onToggleHistory}
          aria-label="Toggle chat history"
          title="Chat history"
          className="hidden sm:inline-flex p-2 rounded-lg bg-[#0F1E3D]/60 hover:bg-[#2563EB]/25 text-[#60A5FA] hover:text-[#F8FAFC] border border-[#2563EB]/40 transition-colors cursor-pointer"
        >
          <History className="w-4 h-4" />
        </button>

        <button
          type="button"
          onClick={onToggleContextPanel}
          aria-label="Toggle context and telemetry panel"
          aria-pressed={isContextPanelOpen}
          title="Context & Telemetry"
          className={`p-2 rounded-lg border transition-colors cursor-pointer ${
            isContextPanelOpen
              ? "bg-[#2563EB] text-[#F8FAFC] border-[#2563EB] shadow-[0_0_12px_rgba(37,99,235,0.4)]"
              : "bg-[#0F1E3D]/60 hover:bg-[#2563EB]/25 text-[#60A5FA] hover:text-[#F8FAFC] border-[#2563EB]/40"
          }`}
        >
          <PanelRight className="w-4 h-4" />
        </button>

        <button
          type="button"
          onClick={onOpenSettings}
          aria-label="Open settings"
          title="Settings"
          className="p-2 rounded-lg bg-[#0F1E3D]/60 hover:bg-[#2563EB]/25 text-[#60A5FA] hover:text-[#F8FAFC] border border-[#2563EB]/40 transition-colors cursor-pointer"
        >
          <Settings className="w-4 h-4" />
        </button>
      </div>
    </header>
  );
}
