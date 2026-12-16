"use client";

import React from "react";

/**
 * Pure pitch-black (#000000) backdrop with zero grid lines, zero patterns, and zero textures.
 */
export function AmbientBackground() {
  return (
    <div
      className="fixed inset-0 pointer-events-none z-0 bg-[#000000]"
      aria-hidden="true"
    />
  );
}
