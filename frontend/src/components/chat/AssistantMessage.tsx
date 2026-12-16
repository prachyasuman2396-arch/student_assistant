"use client";

import React, { useMemo, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeHighlight from "rehype-highlight";
import { Copy, Check, RefreshCw, Share2, BookOpen } from "lucide-react";
import { CitationsMetadata } from "@/services/api";
import { SourceCard } from "@/components/research/SourceCard";
import { PresumLogo } from "@/components/visual/PresumLogo";

interface AssistantMessageProps {
  content: string;
  provider?: string;
  model?: string;
  latencyMs?: number;
  citations?: CitationsMetadata;
  createdAt?: string;
  isStreaming?: boolean;
  statusText?: string;
  onRegenerate?: () => void;
}

function formatTime(iso?: string): string {
  if (!iso) return "Just now";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "Just now";
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function extractFirstCodeBlock(markdown: string): string | null {
  const match = markdown.match(/```(?:[\w+-]*)\n([\s\S]*?)```/);
  return match ? match[1].trimEnd() : null;
}

function extractTextFromNode(node: React.ReactNode): string {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(extractTextFromNode).join("");
  if (React.isValidElement<{ children?: React.ReactNode }>(node)) {
    return extractTextFromNode(node.props.children);
  }
  return "";
}

function CodeBlock({
  className,
  children,
}: {
  className?: string;
  children?: React.ReactNode;
}) {
  const [copiedBlock, setCopiedBlock] = useState(false);
  const langMatch = className?.match(/language-([\w-]+)/);
  const language = langMatch ? langMatch[1] : "code";
  const rawCode = extractTextFromNode(children).replace(/\n$/, "");

  const copyBlock = async () => {
    try {
      await navigator.clipboard?.writeText(rawCode);
      setCopiedBlock(true);
      setTimeout(() => setCopiedBlock(false), 1800);
    } catch {
      // Clipboard unavailable
    }
  };

  return (
    <div className="my-3 rounded-xl overflow-hidden bg-[#07090E] border border-[#1E293B]">
      <div className="flex items-center justify-between px-3.5 py-2 bg-[#0D1219] border-b border-[#1E293B]">
        <span className="text-[11px] font-mono uppercase tracking-wider text-[#94A3B8]">
          {language}
        </span>
        <button
          type="button"
          onClick={copyBlock}
          className="inline-flex items-center gap-1 text-[11px] font-medium text-[#94A3B8] hover:text-[#00E676] transition-colors cursor-pointer"
        >
          {copiedBlock ? (
            <>
              <Check className="w-3 h-3 text-[#00E676]" />
              <span className="text-[#00E676]">Copied</span>
            </>
          ) : (
            <>
              <Copy className="w-3 h-3" />
              <span>Copy</span>
            </>
          )}
        </button>
      </div>
      <pre className="p-3.5 overflow-x-auto text-xs sm:text-[13px] leading-relaxed font-mono">
        <code className={className}>{children}</code>
      </pre>
    </div>
  );
}

export function AssistantMessage({
  content,
  provider,
  model,
  latencyMs,
  citations,
  createdAt,
  isStreaming = false,
  statusText,
  onRegenerate,
}: AssistantMessageProps) {
  const [copiedCode, setCopiedCode] = useState(false);
  const [shared, setShared] = useState(false);

  const codeSnippet = useMemo(() => extractFirstCodeBlock(content), [content]);

  const handleCopyCode = async () => {
    const payload = codeSnippet ?? content;
    try {
      await navigator.clipboard?.writeText(payload);
      setCopiedCode(true);
      setTimeout(() => setCopiedCode(false), 2000);
    } catch {
      // Clipboard unavailable
    }
  };

  const handleShare = async () => {
    const shareText = `Presum AI Response:\n\n${content}`;
    try {
      if (navigator.share) {
        await navigator.share({ title: "Presum AI", text: shareText });
      } else {
        await navigator.clipboard?.writeText(shareText);
      }
      setShared(true);
      setTimeout(() => setShared(false), 2000);
    } catch {
      // Share cancelled or unavailable
    }
  };

  const hasCitations =
    Boolean(citations?.documents?.length) ||
    Boolean(citations?.research_papers?.length) ||
    Boolean(citations?.web_sources?.length);

  return (
    <div className="flex flex-col w-full mb-6">
      {/* Glowing Emerald AI Response Card */}
      <div
        data-testid="assistant-message-card"
        className="rounded-2xl presum-ai-card p-4 sm:p-5 transition-all"
      >
        {/* Header */}
        <div className="flex items-center justify-between gap-2 pb-3 mb-3 border-b border-[#1E293B]">
          <div className="flex items-center gap-2.5 min-w-0">
            <PresumLogo size={24} className="shrink-0" />
            <span className="text-xs font-semibold tracking-wide text-[#F8FAFC]">
              Presum AI
            </span>
            {model && (
              <span className="hidden sm:inline-flex px-2 py-0.5 rounded-full text-[10px] font-mono bg-[#10B981]/10 text-[#00E676] border border-[#10B981]/30 truncate max-w-[180px]">
                {provider ? `${provider} · ${model}` : model}
              </span>
            )}
          </div>

          <div className="flex items-center gap-2 shrink-0 text-[11px] font-mono text-[#94A3B8]">
            {latencyMs !== undefined && (
              <span className="hidden sm:inline text-[#10B981]">{Math.round(latencyMs)} ms</span>
            )}
            <span>{formatTime(createdAt)}</span>
          </div>
        </div>

        {/* Streaming skeleton / live status */}
        {isStreaming && !content ? (
          <div data-testid="streaming-skeleton" className="space-y-3 py-1">
            <div className="flex items-center gap-2 text-xs text-[#00E676]">
              <span className="w-2 h-2 rounded-full bg-[#00E676] animate-ping" />
              <span>{statusText || "Synthesizing response..."}</span>
            </div>
            <div className="space-y-2 animate-pulse">
              <div className="h-3 bg-[#1E293B] rounded-full w-11/12" />
              <div className="h-3 bg-[#1E293B] rounded-full w-4/5" />
              <div className="h-3 bg-[#1E293B] rounded-full w-2/3" />
            </div>
          </div>
        ) : (
          <div className="prose-presum text-sm md:text-[15px] leading-relaxed">
            <ReactMarkdown
              remarkPlugins={[remarkGfm]}
              rehypePlugins={[rehypeHighlight]}
              components={{
                ul: ({ children }) => (
                  <ul className="space-y-2 my-3 pl-0 list-none">{children}</ul>
                ),
                li: ({ children, className }) => {
                  const isOrdered = className?.includes("task-list-item") === false;
                  return (
                    <li className="flex items-start gap-2.5 text-[#E2E8F0] leading-relaxed">
                      {isOrdered !== undefined && (
                        <span
                          className="mt-1 inline-flex items-center justify-center w-4 h-4 rounded-full bg-[#10B981]/15 border border-[#10B981]/40 text-[#00E676] shrink-0"
                          aria-hidden="true"
                        >
                          <Check className="w-2.5 h-2.5 stroke-[3]" />
                        </span>
                      )}
                      <span className="flex-1 min-w-0">{children}</span>
                    </li>
                  );
                },
                pre: ({ children }) => <>{children}</>,
                code: ({ className, children, ...props }) => {
                  const isBlock = Boolean(className?.includes("language-") || className?.includes("hljs"));
                  if (isBlock) {
                    return <CodeBlock className={className}>{children}</CodeBlock>;
                  }
                  return (
                    <code
                      className="px-1.5 py-0.5 rounded bg-[#07090E] border border-[#1E293B] text-[#00E676] font-mono text-[0.85em]"
                      {...props}
                    >
                      {children}
                    </code>
                  );
                },
              }}
            >
              {content}
            </ReactMarkdown>
          </div>
        )}

        {/* Sourced Research Evidence Cards */}
        {hasCitations && (
          <div className="mt-5 pt-4 border-t border-[#1E293B]">
            <div className="flex items-center gap-2 mb-3 text-xs font-semibold text-[#CBD5E1]">
              <BookOpen className="w-3.5 h-3.5 text-[#10B981]" />
              <span>Verified Citations & Sources</span>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              {citations?.documents?.map((doc, idx) => (
                <SourceCard key={`doc-${idx}`} source={doc} />
              ))}
              {citations?.research_papers?.map((paper, idx) => (
                <SourceCard key={`paper-${idx}`} source={paper} />
              ))}
              {citations?.web_sources?.map((web, idx) => (
                <SourceCard key={`web-${idx}`} source={web} />
              ))}
            </div>
          </div>
        )}
      </div>

      {/* Pill Action Buttons Below Response Card */}
      {content && !isStreaming && (
        <div className="flex flex-wrap items-center gap-2 mt-2.5 px-1">
          <button
            type="button"
            onClick={handleCopyCode}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-[#0D1219] hover:bg-[#111822] border border-[#1E293B] hover:border-[#10B981]/60 text-xs font-medium text-[#CBD5E1] hover:text-[#00E676] transition-all cursor-pointer"
          >
            {copiedCode ? (
              <>
                <Check className="w-3.5 h-3.5 text-[#00E676]" />
                <span className="text-[#00E676]">Copied!</span>
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5 text-[#10B981]" />
                <span>Copy Code</span>
              </>
            )}
          </button>

          {onRegenerate && (
            <button
              type="button"
              onClick={onRegenerate}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-[#0D1219] hover:bg-[#111822] border border-[#1E293B] hover:border-[#2563EB]/60 text-xs font-medium text-[#CBD5E1] hover:text-[#60A5FA] transition-all cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5 text-[#2563EB]" />
              <span>Regenerate</span>
            </button>
          )}

          <button
            type="button"
            onClick={handleShare}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-[#0D1219] hover:bg-[#111822] border border-[#1E293B] hover:border-[#2563EB]/60 text-xs font-medium text-[#CBD5E1] hover:text-[#60A5FA] transition-all cursor-pointer"
          >
            {shared ? (
              <>
                <Check className="w-3.5 h-3.5 text-[#00E676]" />
                <span className="text-[#00E676]">Shared</span>
              </>
            ) : (
              <>
                <Share2 className="w-3.5 h-3.5 text-[#94A3B8]" />
                <span>Share</span>
              </>
            )}
          </button>
        </div>
      )}
    </div>
  );
}
