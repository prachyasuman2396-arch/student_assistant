"use client";

import React from "react";
import {
  Activity,
  Cpu,
  Database,
  FileText,
  Globe,
  Layers,
  X,
  CheckCircle2,
  Clock,
  Zap,
} from "lucide-react";
import {
  ChatMessage,
  CitationsMetadata,
  HealthStatus,
  StudyDocument,
} from "@/services/api";

interface ContextTelemetryPanelProps {
  isOpen: boolean;
  onClose: () => void;
  conversationId: string | null;
  latestAssistantMessage?: ChatMessage;
  documents: StudyDocument[];
  activeDocumentId?: string | null;
  onSelectDocument?: (docId: string | null) => void;
  healthStatus: HealthStatus;
  selectedModelProfile: string;
}

export function ContextTelemetryPanel({
  isOpen,
  onClose,
  conversationId,
  latestAssistantMessage,
  documents,
  activeDocumentId,
  onSelectDocument,
  healthStatus,
  selectedModelProfile,
}: ContextTelemetryPanelProps) {
  if (!isOpen) return null;

  const citations: CitationsMetadata | undefined = latestAssistantMessage?.citations;
  const docCites = citations?.documents || [];
  const paperCites = citations?.research_papers || [];
  const webCites = citations?.web_sources || [];
  const totalCitations = docCites.length + paperCites.length + webCites.length;

  const activeProvider = latestAssistantMessage?.provider || "auto";
  const activeModel =
    latestAssistantMessage?.model ||
    (selectedModelProfile === "auto" ? "Server-routed" : selectedModelProfile);
  const latencyDisplay =
    latestAssistantMessage?.latency_ms !== undefined
      ? `${Math.round(latestAssistantMessage.latency_ms)} ms`
      : "—";
  const tokensDisplay =
    latestAssistantMessage?.tokens_used !== undefined &&
    latestAssistantMessage?.tokens_used !== null
      ? `${latestAssistantMessage.tokens_used}`
      : "—";

  return (
    <>
      {/* Backdrop for tablet/mobile drawer (< 1280px) */}
      <div
        onClick={onClose}
        className="xl:hidden fixed inset-0 z-40 bg-black/60 backdrop-blur-xs"
        aria-hidden="true"
      />

      {/* Responsive 280px Context & Telemetry Panel: slide-over drawer < xl, docked column >= xl */}
      <aside
        aria-label="Context and telemetry panel"
        className="fixed top-0 bottom-0 right-0 z-50 w-[280px] max-w-[85vw] xl:static xl:z-auto xl:w-[280px] xl:shrink-0 flex flex-col h-full bg-[#0D1219]/95 border-l border-[#1E293B] shadow-2xl xl:shadow-none"
      >
        <div className="flex flex-col h-full overflow-y-auto p-4 space-y-4">
          {/* Panel Header */}
          <div className="flex items-center justify-between pb-2 border-b border-[#1E293B]">
            <div className="flex items-center gap-2">
              <Activity className="w-4 h-4 text-[#10B981]" />
              <span className="text-xs font-semibold uppercase tracking-wider text-[#F8FAFC]">
                Context & Telemetry
              </span>
            </div>
            <button
              type="button"
              onClick={onClose}
              aria-label="Collapse context panel"
              className="p-1 rounded-lg text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-[#111822] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          {/* Model Parameters & Live Telemetry */}
          <section className="rounded-xl bg-[#111822] border border-[#1E293B] p-3.5 space-y-3">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5 text-xs font-semibold text-[#F8FAFC]">
                <Cpu className="w-3.5 h-3.5 text-[#10B981]" />
                <span>Model Parameters</span>
              </div>
              <span className="px-2 py-0.5 rounded-full text-[10px] font-mono bg-[#10B981]/15 text-[#00E676] border border-[#10B981]/30">
                {activeProvider}
              </span>
            </div>

            <dl className="grid grid-cols-2 gap-2.5 text-xs">
              <div className="col-span-2 p-2 rounded-lg bg-[#0D1219] border border-[#1E293B]">
                <dt className="text-[10px] text-[#94A3B8] uppercase tracking-wider">Active Model</dt>
                <dd
                  data-testid="telemetry-model"
                  className="font-mono text-[11px] text-[#F8FAFC] truncate mt-0.5"
                >
                  {activeModel}
                </dd>
              </div>

              <div className="p-2 rounded-lg bg-[#0D1219] border border-[#1E293B]">
                <dt className="text-[10px] text-[#94A3B8] flex items-center gap-1">
                  <Clock className="w-3 h-3 text-[#2563EB]" />
                  Latency
                </dt>
                <dd
                  data-testid="telemetry-latency"
                  className="font-mono text-xs text-[#00E676] font-semibold mt-0.5"
                >
                  {latencyDisplay}
                </dd>
              </div>

              <div className="p-2 rounded-lg bg-[#0D1219] border border-[#1E293B]">
                <dt className="text-[10px] text-[#94A3B8] flex items-center gap-1">
                  <Zap className="w-3 h-3 text-[#10B981]" />
                  Tokens
                </dt>
                <dd
                  data-testid="telemetry-tokens"
                  className="font-mono text-xs text-[#F8FAFC] font-semibold mt-0.5"
                >
                  {tokensDisplay}
                </dd>
              </div>

              <div className="p-2 rounded-lg bg-[#0D1219] border border-[#1E293B]">
                <dt className="text-[10px] text-[#94A3B8]">Temperature</dt>
                <dd className="font-mono text-xs text-[#CBD5E1] mt-0.5">0.4 (Synth)</dd>
              </div>

              <div className="p-2 rounded-lg bg-[#0D1219] border border-[#1E293B]">
                <dt className="text-[10px] text-[#94A3B8]">Citations</dt>
                <dd
                  data-testid="telemetry-citations"
                  className="font-mono text-xs text-[#60A5FA] font-semibold mt-0.5"
                >
                  {totalCitations}
                </dd>
              </div>
            </dl>
          </section>

          {/* Active Session & Context Assets */}
          <section className="rounded-xl bg-[#111822] border border-[#1E293B] p-3.5 space-y-2.5">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-[#F8FAFC]">
              <Layers className="w-3.5 h-3.5 text-[#2563EB]" />
              <span>Session & Context Assets</span>
            </div>

            <div className="p-2 rounded-lg bg-[#0D1219] border border-[#1E293B] text-[11px]">
              <div className="text-[#94A3B8] text-[10px] uppercase">Session ID</div>
              <div className="font-mono text-[#CBD5E1] truncate mt-0.5">
                {conversationId || "ephemeral-draft"}
              </div>
            </div>

            <div className="flex items-center justify-between text-[11px] text-[#94A3B8] px-1">
              <span className="flex items-center gap-1.5">
                <Database className="w-3 h-3 text-[#10B981]" />
                Vector Store
              </span>
              <span className="font-mono text-[#00E676]">
                {healthStatus.pgvector_extension || healthStatus.status}
              </span>
            </div>

            {documents.length > 0 && (
              <div className="space-y-1.5 pt-1">
                <div className="text-[10px] uppercase tracking-wider text-[#94A3B8]">
                  Indexed Documents ({documents.length})
                </div>
                <div className="space-y-1 max-h-36 overflow-y-auto pr-1">
                  {documents.slice(0, 6).map((doc) => {
                    const selected = doc.id === activeDocumentId;
                    return (
                      <button
                        key={doc.id}
                        type="button"
                        onClick={() => onSelectDocument?.(selected ? null : doc.id)}
                        className={`w-full flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg text-[11px] border transition-colors cursor-pointer text-left ${
                          selected
                            ? "bg-[#0F1E3D] border-[#2563EB] text-[#F8FAFC]"
                            : "bg-[#0D1219] border-[#1E293B] text-[#CBD5E1] hover:border-[#10B981]/50"
                        }`}
                      >
                        <span className="flex items-center gap-1.5 truncate">
                          <FileText className="w-3 h-3 text-[#10B981] shrink-0" />
                          <span className="truncate">{doc.filename}</span>
                        </span>
                        <span className="font-mono text-[10px] text-[#94A3B8] shrink-0">
                          {doc.page_count}p
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </section>

          {/* Retrieved Sources */}
          <section className="rounded-xl bg-[#111822] border border-[#1E293B] p-3.5 space-y-2.5">
            <div className="flex items-center gap-1.5 text-xs font-semibold text-[#F8FAFC]">
              <Globe className="w-3.5 h-3.5 text-[#10B981]" />
              <span>Retrieved Sources</span>
            </div>

            {totalCitations === 0 ? (
              <p className="text-[11px] text-[#94A3B8] leading-relaxed">
                Citations from textbooks, PubMed/Crossref papers, and verified web cards appear here as answers stream.
              </p>
            ) : (
              <div className="space-y-2">
                {docCites.map((d, i) => (
                  <div
                    key={`ctx-doc-${i}`}
                    className="p-2 rounded-lg bg-[#0D1219] border border-[#1E293B] text-[11px]"
                  >
                    <div className="flex items-center gap-1.5 text-[#00E676] font-medium truncate">
                      <CheckCircle2 className="w-3 h-3 shrink-0" />
                      <span className="truncate">{d.filename}</span>
                    </div>
                    <div className="text-[#94A3B8] font-mono text-[10px] mt-0.5">
                      Page {d.page_number ?? "—"}
                    </div>
                  </div>
                ))}
                {paperCites.map((p, i) => (
                  <div
                    key={`ctx-paper-${i}`}
                    className="p-2 rounded-lg bg-[#0D1219] border border-[#1E293B] text-[11px]"
                  >
                    <div className="text-[#60A5FA] font-medium line-clamp-2">{p.title || p.journal}</div>
                    {p.pmid && (
                      <div className="font-mono text-[10px] text-[#94A3B8] mt-0.5">PMID: {p.pmid}</div>
                    )}
                  </div>
                ))}
                {webCites.map((w, i) => (
                  <div
                    key={`ctx-web-${i}`}
                    className="p-2 rounded-lg bg-[#0D1219] border border-[#1E293B] text-[11px]"
                  >
                    <div className="text-[#10B981] font-medium truncate">
                      {w.source_publisher || w.source_domain || "Web Evidence"}
                    </div>
                    {w.claim && <div className="text-[#CBD5E1] line-clamp-2 mt-0.5">{w.claim}</div>}
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      </aside>
    </>
  );
}
