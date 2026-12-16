"use client";

import React from "react";
import { Sparkles, Search, FileText, GraduationCap } from "lucide-react";

interface SuggestedPromptsProps {
  onSelectPrompt: (promptText: string) => void;
  variant?: "pills" | "cards";
}

const QUICK_PROMPTS = [
  {
    id: "concept",
    icon: Sparkles,
    label: "Explain a concept",
    description: "Break complex topics into clear intuition and mechanisms.",
    prompt: "Explain cellular respiration and ATP synthesis with a step-by-step breakdown.",
    accent: "emerald" as const,
  },
  {
    id: "research",
    icon: Search,
    label: "Find peer-reviewed studies",
    description: "Synthesize evidence from PubMed, Europe PMC, and Crossref.",
    prompt: "Find recent peer-reviewed research on CRISPR gene therapy.",
    accent: "blue" as const,
  },
  {
    id: "notes",
    icon: FileText,
    label: "Query my uploaded PDFs",
    description: "Extract key insights with page-level citations from your notes.",
    prompt: "Summarize the highest-yield concepts and definitions from my uploaded notes.",
    accent: "emerald" as const,
  },
  {
    id: "exams",
    icon: GraduationCap,
    label: "Generate practice MCQs",
    description: "Create active-recall questions with detailed explanations.",
    prompt: "Create 5 high-yield exam practice questions with rationales.",
    accent: "blue" as const,
  },
];

export function SuggestedPrompts({
  onSelectPrompt,
  variant = "pills",
}: SuggestedPromptsProps) {
  if (variant === "cards") {
    return (
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 w-full max-w-2xl mt-6">
        {QUICK_PROMPTS.map((item) => {
          const Icon = item.icon;
          const isEmerald = item.accent === "emerald";
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectPrompt(item.prompt)}
              className={`group flex flex-col text-left p-4 rounded-2xl bg-[#0D1219]/90 border transition-all duration-200 hover:-translate-y-0.5 cursor-pointer ${
                isEmerald
                  ? "border-[#10B981]/35 hover:border-[#10B981] hover:shadow-[0_0_18px_rgba(16,185,129,0.18)]"
                  : "border-[#2563EB]/35 hover:border-[#2563EB] hover:shadow-[0_0_18px_rgba(37,99,235,0.18)]"
              }`}
            >
              <div className="flex items-center gap-2.5 mb-1.5">
                <div
                  className={`p-2 rounded-xl ${
                    isEmerald
                      ? "bg-[#10B981]/15 text-[#00E676]"
                      : "bg-[#2563EB]/15 text-[#60A5FA]"
                  }`}
                >
                  <Icon className="w-4 h-4" />
                </div>
                <h3 className="text-sm font-semibold text-[#F8FAFC]">{item.label}</h3>
              </div>
              <p className="text-xs text-[#94A3B8] leading-relaxed">{item.description}</p>
            </button>
          );
        })}
      </div>
    );
  }

  return (
    <div
      data-testid="prompt-pills-row"
      className="flex items-center gap-2 overflow-x-auto no-scrollbar pb-2.5"
    >
      {QUICK_PROMPTS.map((item) => {
        const Icon = item.icon;
        const isEmerald = item.accent === "emerald";
        return (
          <button
            key={item.id}
            type="button"
            onClick={() => onSelectPrompt(item.prompt)}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium whitespace-nowrap shrink-0 bg-[#0D1219] border transition-all cursor-pointer ${
              isEmerald
                ? "border-[#10B981]/40 text-[#CBD5E1] hover:border-[#10B981] hover:text-[#00E676]"
                : "border-[#2563EB]/40 text-[#CBD5E1] hover:border-[#2563EB] hover:text-[#60A5FA]"
            }`}
          >
            <Icon
              className={`w-3.5 h-3.5 ${isEmerald ? "text-[#10B981]" : "text-[#2563EB]"}`}
            />
            <span>{item.label}</span>
          </button>
        );
      })}
    </div>
  );
}
