"use client";

import React, { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeHighlight from "rehype-highlight";
import { Copy, Check, BookOpen } from "lucide-react";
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
    <div className="my-3 rounded-xl overflow-hidden bg-black/85 border border-[#FF2E93]/65 shadow-[0_0_18px_rgba(255,46,147,0.18)]">
      <div className="flex items-center justify-between px-3.5 py-2 bg-[#0A080C] border-b border-[#FF2E93]/30">
        <span className="text-[11px] font-mono uppercase tracking-wider text-[#E4C38C]">
          {language}
        </span>
        <button
          type="button"
          onClick={copyBlock}
          className="inline-flex items-center gap-1 text-[11px] font-medium text-[#E4C38C] hover:text-[#FF45A3] transition-colors cursor-pointer"
        >
          {copiedBlock ? (
            <>
              <Check className="w-3 h-3 text-[#FF45A3]" />
              <span className="text-[#FF45A3]">Copied</span>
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
  citations,
  isStreaming = false,
  statusText,
}: AssistantMessageProps) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard?.writeText(content);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard unavailable
    }
  };

  const hasCitations =
    Boolean(citations?.documents?.length) ||
    Boolean(citations?.research_papers?.length) ||
    Boolean(citations?.web_sources?.length);

  return (
    <div className="flex flex-col w-full mb-6">
      {/* Floating 3D Frosted Glass Card with Neon Pink Border */}
      <div
        data-testid="assistant-message-card"
        className="rounded-2xl presum-ai-card p-4 sm:p-5 transition-all"
      >
        {/* Clean Header (Logo + Presum AI only) */}
        <div className="flex items-center gap-2.5 pb-3 mb-3 border-b border-white/10">
          <PresumLogo size={24} className="shrink-0" />
          <span className="text-xs font-semibold tracking-wide text-[#F4E2C7]">
            Presum AI
          </span>
        </div>

        {/* Streaming skeleton / live status */}
        {isStreaming && !content ? (
          <div data-testid="streaming-skeleton" className="space-y-3 py-1">
            <div className="flex items-center gap-2 text-xs text-[#FF45A3]">
              <span className="w-2 h-2 rounded-full bg-[#FF2E93] animate-ping" />
              <span>{statusText || "Synthesizing response..."}</span>
            </div>
            <div className="space-y-2 animate-pulse">
              <div className="h-3 bg-white/10 rounded-full w-11/12" />
              <div className="h-3 bg-white/10 rounded-full w-4/5" />
              <div className="h-3 bg-white/10 rounded-full w-2/3" />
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
                    <li className="flex items-start gap-2.5 text-[#F8FAFC] leading-relaxed">
                      {isOrdered !== undefined && (
                        <span
                          className="mt-1 inline-flex items-center justify-center w-4 h-4 rounded-full bg-[#FF2E93]/18 border border-[#FF2E93]/60 text-[#FF45A3] shrink-0 shadow-[0_0_8px_rgba(255,46,147,0.35)]"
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
                  const isBlock = Boolean(
                    className?.includes("language-") || className?.includes("hljs")
                  );
                  if (isBlock) {
                    return <CodeBlock className={className}>{children}</CodeBlock>;
                  }
                  return (
                    <code
                      className="px-1.5 py-0.5 rounded bg-black/80 border border-[#FF2E93]/40 text-[#F4E2C7] font-mono text-[0.85em]"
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
          <div className="mt-5 pt-4 border-t border-white/10">
            <div className="flex items-center gap-2 mb-3 text-xs font-semibold text-[#F4E2C7]">
              <BookOpen className="w-3.5 h-3.5 text-[#FF45A3]" />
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

      {/* Single Copy Pill Below AI Card */}
      {content && !isStreaming && (
        <div className="flex items-center gap-2 mt-2.5 px-1">
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full presum-gold-pill text-xs font-medium text-[#F4E2C7] transition-all cursor-pointer"
          >
            {copied ? (
              <>
                <Check className="w-3.5 h-3.5 text-[#FF45A3]" />
                <span className="text-[#FF45A3]">Copied!</span>
              </>
            ) : (
              <>
                <Copy className="w-3.5 h-3.5 text-[#FF45A3]" />
                <span>Copy</span>
              </>
            )}
          </button>
        </div>
      )}
    </div>
  );
}
