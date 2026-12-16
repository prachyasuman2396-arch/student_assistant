"use client";

import React from "react";

interface UserMessageProps {
  content: string;
  createdAt?: string;
}

function formatTime(iso?: string): string {
  if (!iso) return "Just now";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "Just now";
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export function UserMessage({ content, createdAt }: UserMessageProps) {
  return (
    <div className="flex flex-col items-end w-full mb-5">
      <div
        data-testid="user-message-bubble"
        className="max-w-[85%] md:max-w-[72%] px-4 py-3 rounded-2xl rounded-tr-sm presum-user-bubble text-[#F8FAFC] text-sm md:text-[15px] leading-relaxed whitespace-pre-wrap"
      >
        {content}
      </div>
      <span className="mt-1.5 px-1 text-[11px] font-mono text-[#94A3B8]">
        You · {formatTime(createdAt)}
      </span>
    </div>
  );
}
