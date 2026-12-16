"use client";

import React from "react";
import {
  Menu,
  Search,
  Settings,
  ChevronDown,
  Sparkles,
} from "lucide-react";

export interface ModelOption {
  id: string;
  label: string;
  provider: string;
}

export const PRESUM_MODELS: ModelOption[] = [
  { id: "auto", label: "Model 4.0 (Champagne & Pink)", provider: "router" },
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
  onOpenSettings: () => void;
  isBackendOnline?: boolean;
}

export function ChatHeader({
  title,
  selectedModel,
  onSelectModel,
  onOpenSidebar,
  onToggleSearch,
  onOpenSettings,
  isBackendOnline = true,
}: ChatHeaderProps) {
  return (
    <header className="sticky top-0 z-20 flex items-center justify-between gap-3 px-4 py-3 mx-0 xl:mx-3 xl:mt-3 xl:rounded-2xl presum-glass-panel">
      {/* Left: Drawer trigger + Active Title + Model Selector */}
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onOpenSidebar}
          aria-label="Open navigation sidebar"
          className="xl:hidden p-1.5 rounded-lg text-[#E4C38C] hover:text-[#F4E2C7] hover:bg-white/5 cursor-pointer"
        >
          <Menu className="w-5 h-5" />
        </button>

        <div className="flex items-center gap-2 min-w-0">
          <span
            className={`w-2 h-2 rounded-full shrink-0 ${
              isBackendOnline
                ? "bg-[#FF2E93] shadow-[0_0_8px_#FF2E93]"
                : "bg-[#D4AF37]"
            }`}
          />
          <h2 className="text-sm font-semibold text-[#F4E2C7] truncate max-w-[160px] sm:max-w-[260px] md:max-w-sm">
            {title || "New Chat"}
          </h2>
        </div>

        {/* Model Selector Dropdown */}
        <div className="hidden sm:flex items-center relative">
          <Sparkles className="w-3.5 h-3.5 text-[#FF45A3] absolute left-2.5 pointer-events-none" />
          <select
            aria-label="Select model routing profile"
            value={selectedModel}
            onChange={(e) => onSelectModel(e.target.value)}
            className="appearance-none pl-8 pr-7 py-1.5 rounded-lg bg-black/70 border border-[#D4AF37]/40 hover:border-[#F4E2C7] focus:border-[#FF2E93] outline-none text-xs font-medium text-[#F4E2C7] cursor-pointer transition-colors"
          >
            {PRESUM_MODELS.map((m) => (
              <option key={m.id} value={m.id} className="bg-[#000000] text-[#F4E2C7]">
                {m.label}
              </option>
            ))}
          </select>
          <ChevronDown className="w-3.5 h-3.5 text-[#E4C38C] absolute right-2 pointer-events-none" />
        </div>
      </div>

      {/* Right: Champagne Gold Header Action Icons */}
      <div className="flex items-center gap-1.5 shrink-0">
        <button
          type="button"
          onClick={onToggleSearch}
          aria-label="Search messages"
          title="Search messages"
          className="p-2 rounded-lg bg-black/50 hover:bg-[#D4AF37]/15 text-[#E4C38C] hover:text-[#F4E2C7] border border-[#D4AF37]/30 transition-colors cursor-pointer"
        >
          <Search className="w-4 h-4" />
        </button>

        <button
          type="button"
          onClick={onOpenSettings}
          aria-label="Open settings"
          title="Settings"
          className="p-2 rounded-lg bg-black/50 hover:bg-[#D4AF37]/15 text-[#E4C38C] hover:text-[#F4E2C7] border border-[#D4AF37]/30 transition-colors cursor-pointer"
        >
          <Settings className="w-4 h-4" />
        </button>
      </div>
    </header>
  );
}
