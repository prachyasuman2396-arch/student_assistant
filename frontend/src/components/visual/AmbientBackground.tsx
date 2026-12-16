"use client";

import React from "react";

export function AmbientBackground() {
  return (
    <div
      className="fixed inset-0 pointer-events-none z-0 overflow-hidden presum-grid-bg"
      aria-hidden="true"
    >
      {/* Subtle emerald top-left radial glow */}
      <div
        className="absolute -top-40 -left-32 w-[520px] h-[520px] rounded-full opacity-20 blur-[120px]"
        style={{
          background: "radial-gradient(circle, rgba(16,185,129,0.35) 0%, rgba(7,9,14,0) 70%)",
        }}
      />
      {/* Subtle royal-blue bottom-right radial glow */}
      <div
        className="absolute -bottom-44 -right-32 w-[560px] h-[560px] rounded-full opacity-20 blur-[130px]"
        style={{
          background: "radial-gradient(circle, rgba(37,99,235,0.38) 0%, rgba(7,9,14,0) 70%)",
        }}
      />
    </div>
  );
}
