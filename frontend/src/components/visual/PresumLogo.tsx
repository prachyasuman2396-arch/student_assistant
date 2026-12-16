"use client";

import React from "react";

interface PresumLogoProps {
  size?: number;
  className?: string;
}

/**
 * Geometric emerald-to-royal-blue node emblem for Presum AI.
 */
export function PresumLogo({ size = 32, className = "" }: PresumLogoProps) {
  const gradId = React.useId();
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 40 40"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-label="Presum AI logo"
    >
      <defs>
        <linearGradient id={`${gradId}-edge`} x1="4" y1="4" x2="36" y2="36" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#00E676" />
          <stop offset="50%" stopColor="#10B981" />
          <stop offset="100%" stopColor="#2563EB" />
        </linearGradient>
        <linearGradient id={`${gradId}-fill`} x1="8" y1="6" x2="32" y2="34" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#10B981" stopOpacity="0.22" />
          <stop offset="100%" stopColor="#2563EB" stopOpacity="0.22" />
        </linearGradient>
      </defs>
      <rect
        x="2"
        y="2"
        width="36"
        height="36"
        rx="10"
        fill="#0D1219"
        stroke={`url(#${gradId}-edge)`}
        strokeWidth="1.5"
      />
      <polygon
        points="20,7 31,13.5 31,26.5 20,33 9,26.5 9,13.5"
        fill={`url(#${gradId}-fill)`}
        stroke={`url(#${gradId}-edge)`}
        strokeWidth="1.5"
        strokeLinejoin="round"
      />
      <path
        d="M20 7V20M20 20L31 26.5M20 20L9 26.5"
        stroke={`url(#${gradId}-edge)`}
        strokeWidth="1.4"
        strokeLinecap="round"
      />
      <circle cx="20" cy="20" r="3" fill="#00E676" />
      <circle cx="20" cy="7" r="2" fill="#10B981" />
      <circle cx="31" cy="26.5" r="2" fill="#2563EB" />
      <circle cx="9" cy="26.5" r="2" fill="#10B981" />
    </svg>
  );
}
