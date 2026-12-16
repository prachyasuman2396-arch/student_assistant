"use client";

import React from "react";

interface UserMessageProps {
  content: string;
  createdAt?: string;
}

export function UserMessage({ content }: UserMessageProps) {
  return (
    <div className="flex flex-col items-end w-full mb-5">
      <div
        data-testid="user-message-bubble"
        className="max-w-[85%] md:max-w-[74%] px-4 py-3 rounded-2xl rounded-tr-sm presum-user-bubble text-[#F4E2C7] text-sm md:text-[15px] leading-relaxed whitespace-pre-wrap"
      >
        {content}
      </div>
    </div>
  );
}
