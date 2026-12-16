"use client";

import React from "react";
import Image from "next/image";

interface PresumLogoProps {
  size?: number;
  variant?: "icon" | "full";
  className?: string;
}

/**
 * Official Presum AI glowing neon pink & champagne gold neural emblem.
 */
export function PresumLogo({
  size = 32,
  variant = "icon",
  className = "",
}: PresumLogoProps) {
  const src = variant === "full" ? "/presum-logo.png" : "/presum-icon.png";

  return (
    <Image
      src={src}
      alt="Presum AI logo"
      aria-label="Presum AI logo"
      width={size}
      height={size}
      unoptimized
      className={`object-contain select-none ${
        variant === "icon" ? "rounded-xl" : "rounded-2xl"
      } ${className}`}
    />
  );
}
