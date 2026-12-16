"use client";

import React from "react";
import { ExternalLink, Bookmark, Award, Globe } from "lucide-react";
import { CitationItem } from "@/services/api";

interface SourceCardProps {
  source: CitationItem;
}

export function SourceCard({ source }: SourceCardProps) {
  const isDoc = Boolean(source.filename);
  const isWeb = Boolean(source.source_url || source.source_domain || source.claim);
  const linkUrl = source.url || source.source_url;

  return (
    <div className="group relative p-3 rounded-xl presum-glass-widget hover:border-[#FF2E93]/60 transition-all duration-200 text-xs">
      <div className="flex items-start justify-between gap-2 mb-1.5">
        <div className="flex items-center gap-1.5 font-medium text-[#F4E2C7] min-w-0">
          {isDoc ? (
            <>
              <Bookmark className="w-3.5 h-3.5 shrink-0 text-[#FF45A3]" />
              <span className="truncate">{source.filename}</span>
            </>
          ) : isWeb ? (
            <>
              <Globe className="w-3.5 h-3.5 shrink-0 text-[#E4C38C]" />
              <span className="truncate text-[#E4C38C]">
                {source.source_publisher || source.source_domain || "Verified Web Source"}
              </span>
            </>
          ) : (
            <>
              <Award className="w-3.5 h-3.5 shrink-0 text-[#D4AF37]" />
              <span className="truncate text-[#E4C38C]">
                {source.journal || "Biomedical Journal"}
              </span>
            </>
          )}
        </div>

        {source.evidence_level && (
          <span className="px-2 py-0.5 rounded-full text-[10px] font-mono bg-[#FF2E93]/15 text-[#FF45A3] border border-[#FF2E93]/40 shrink-0">
            {source.evidence_level}
          </span>
        )}
      </div>

      <div className="font-medium text-[#F8FAFC] line-clamp-2 leading-relaxed mb-1">
        {isDoc
          ? `Page ${source.page_number ?? "—"}`
          : isWeb
            ? source.claim || source.title || source.source_domain
            : source.title}
      </div>

      {source.authors && (
        <div className="text-[#A1A1AA] text-[11px] truncate mb-2">
          {source.authors} {source.pub_date ? `(${source.pub_date})` : ""}
        </div>
      )}

      <div className="flex items-center gap-3 pt-1.5 border-t border-white/10 text-[10px] text-[#E4C38C]">
        {source.pmid && <span className="font-mono">PMID: {source.pmid}</span>}
        {source.doi && <span className="font-mono truncate max-w-[140px]">DOI: {source.doi}</span>}
        {linkUrl && (
          <a
            href={linkUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="ml-auto inline-flex items-center gap-1 text-[#FF45A3] hover:text-[#F4E2C7] hover:underline"
          >
            Source <ExternalLink className="w-2.5 h-2.5" />
          </a>
        )}
      </div>
    </div>
  );
}
