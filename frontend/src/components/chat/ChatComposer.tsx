"use client";

import React, { useRef, useState, useEffect } from "react";
import { ArrowUp, Paperclip, Mic, MicOff, Square, X } from "lucide-react";
import { SuggestedPrompts } from "./SuggestedPrompts";

interface ChatComposerProps {
  onSendMessage: (text: string, documentId?: string) => void;
  onStopStreaming?: () => void;
  isLoading: boolean;
  onUploadDocument?: (file: File) => Promise<{ id: string; filename: string }>;
  attachedDoc?: { id: string; filename: string } | null;
  onClearAttachedDoc?: () => void;
  onAttachDoc?: (doc: { id: string; filename: string }) => void;
  initialText?: string;
  onTextChange?: (text: string) => void;
}

export function ChatComposer({
  onSendMessage,
  onStopStreaming,
  isLoading,
  onUploadDocument,
  attachedDoc,
  onClearAttachedDoc,
  onAttachDoc,
  initialText = "",
  onTextChange,
}: ChatComposerProps) {
  const [internalInput, setInternalInput] = useState(initialText);
  const input = onTextChange ? initialText : internalInput;
  const [isUploading, setIsUploading] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 160)}px`;
    }
  }, [input]);

  const handleInputChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    const val = e.target.value;
    if (!onTextChange) setInternalInput(val);
    onTextChange?.(val);
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  const handleSubmit = () => {
    const trimmed = input.trim();
    if (!trimmed || isLoading) return;

    onSendMessage(trimmed, attachedDoc?.id);
    if (!onTextChange) setInternalInput("");
    onTextChange?.("");
    if (textareaRef.current) {
      textareaRef.current.style.height = "auto";
    }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !onUploadDocument) return;
    setUploadError(null);

    if (!file.name.toLowerCase().endsWith(".pdf")) {
      setUploadError("Only PDF textbooks or lecture notes are supported.");
      return;
    }

    try {
      setIsUploading(true);
      const uploaded = await onUploadDocument(file);
      onAttachDoc?.(uploaded);
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : "Failed to upload document.");
    } finally {
      setIsUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleVoiceToggle = () => {
    if (typeof window === "undefined") return;
    const SpeechRec =
      (window as unknown as Record<string, unknown>).SpeechRecognition ||
      (window as unknown as Record<string, unknown>).webkitSpeechRecognition;

    if (!SpeechRec || isListening) {
      setIsListening(false);
      return;
    }

    try {
      const recognition = new (SpeechRec as new () => {
        lang: string;
        interimResults: boolean;
        onresult: (ev: { results: ArrayLike<ArrayLike<{ transcript: string }>> }) => void;
        onerror: () => void;
        onend: () => void;
        start: () => void;
      })();
      recognition.lang = "en-US";
      recognition.interimResults = false;
      setIsListening(true);
      recognition.onresult = (event) => {
        const transcript = event.results?.[0]?.[0]?.transcript || "";
        if (transcript) {
          const next = input ? `${input} ${transcript}` : transcript;
          if (!onTextChange) setInternalInput(next);
          onTextChange?.(next);
        }
      };
      recognition.onerror = () => setIsListening(false);
      recognition.onend = () => setIsListening(false);
      recognition.start();
    } catch {
      setIsListening(false);
    }
  };

  return (
    <div className="w-full max-w-3xl mx-auto px-4 pb-3 md:pb-5 pt-2">
      {/* Horizontal Quick-Prompt Suggestion Pills */}
      <SuggestedPrompts
        variant="pills"
        onSelectPrompt={(prompt) => {
          if (!onTextChange) setInternalInput(prompt);
          onTextChange?.(prompt);
          textareaRef.current?.focus();
        }}
      />

      {/* Attached Document / Upload Error Chips */}
      {attachedDoc && (
        <div className="flex items-center gap-2 mb-2 px-3 py-1.5 rounded-full bg-[#0F1E3D] border border-[#2563EB]/60 text-xs text-[#F8FAFC] w-fit">
          <Paperclip className="w-3.5 h-3.5 text-[#60A5FA]" />
          <span className="font-medium truncate max-w-[220px]">{attachedDoc.filename}</span>
          <button
            type="button"
            onClick={onClearAttachedDoc}
            aria-label="Remove attached document"
            className="p-0.5 rounded-full hover:bg-[#2563EB]/30 cursor-pointer"
          >
            <X className="w-3 h-3" />
          </button>
        </div>
      )}

      {uploadError && (
        <div className="mb-2 px-3 py-1.5 rounded-xl bg-rose-500/10 border border-rose-500/40 text-xs text-rose-300 flex items-center justify-between">
          <span>{uploadError}</span>
          <button
            type="button"
            onClick={() => setUploadError(null)}
            className="ml-2 text-rose-300 hover:text-white cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* Pill-shaped Glowing Emerald Input Bar */}
      <div className="flex items-end gap-2 rounded-full presum-input-bar px-3 py-2">
        <input
          type="file"
          ref={fileInputRef}
          onChange={handleFileChange}
          accept=".pdf"
          className="hidden"
          aria-label="Upload PDF document"
        />

        {/* Attachment Button */}
        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          disabled={isUploading}
          aria-label="Attach PDF"
          title="Attach PDF"
          className="p-2 rounded-full text-[#94A3B8] hover:text-[#00E676] hover:bg-[#111822] transition-colors cursor-pointer disabled:opacity-50 shrink-0"
        >
          <Paperclip className="w-4 h-4" />
        </button>

        {/* Textarea */}
        <textarea
          ref={textareaRef}
          value={input}
          onChange={handleInputChange}
          onKeyDown={handleKeyDown}
          placeholder="Ask Presum anything..."
          rows={1}
          className="flex-1 bg-transparent resize-none outline-none py-1.5 text-sm md:text-[15px] text-[#F8FAFC] placeholder-[#94A3B8] max-h-[160px] leading-relaxed"
        />

        {/* Voice Mic Button */}
        <button
          type="button"
          onClick={handleVoiceToggle}
          aria-label={isListening ? "Stop voice input" : "Start voice input"}
          title="Voice input"
          className={`p-2 rounded-full transition-colors cursor-pointer shrink-0 ${
            isListening
              ? "bg-[#10B981]/20 text-[#00E676] animate-pulse"
              : "text-[#94A3B8] hover:text-[#60A5FA] hover:bg-[#111822]"
          }`}
        >
          {isListening ? <MicOff className="w-4 h-4" /> : <Mic className="w-4 h-4" />}
        </button>

        {/* Royal-Blue Send / Stop Button */}
        {isLoading && onStopStreaming ? (
          <button
            type="button"
            onClick={onStopStreaming}
            aria-label="Stop generation"
            className="p-2.5 rounded-full bg-[#1D4ED8] hover:bg-[#2563EB] text-[#F8FAFC] shadow-[0_0_15px_rgba(37,99,235,0.45)] transition-all cursor-pointer shrink-0"
          >
            <Square className="w-3.5 h-3.5 fill-current" />
          </button>
        ) : (
          <button
            type="button"
            onClick={handleSubmit}
            disabled={!input.trim() || isLoading}
            aria-label="Send message"
            className={`p-2.5 rounded-full transition-all duration-200 flex items-center justify-center shrink-0 ${
              input.trim() && !isLoading
                ? "bg-gradient-to-tr from-[#1D4ED8] to-[#2563EB] text-[#F8FAFC] shadow-[0_0_16px_rgba(37,99,235,0.5)] hover:scale-105 active:scale-95 cursor-pointer"
                : "bg-[#111822] text-[#64748B] border border-[#1E293B] cursor-not-allowed"
            }`}
          >
            <ArrowUp className="w-4 h-4 stroke-[2.5]" />
          </button>
        )}
      </div>
    </div>
  );
}
