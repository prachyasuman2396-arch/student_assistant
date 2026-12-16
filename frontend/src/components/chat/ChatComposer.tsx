"use client";

import React, { useRef, useState, useEffect } from "react";
import { Send, Paperclip, Mic, MicOff, Square, X } from "lucide-react";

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
      {/* Attached Document / Upload Error Chips */}
      {attachedDoc && (
        <div className="flex items-center gap-2 mb-2 px-3 py-1.5 rounded-full presum-gold-pill text-xs text-[#F4E2C7] w-fit">
          <Paperclip className="w-3.5 h-3.5 text-[#D4AF37]" />
          <span className="font-medium truncate max-w-[220px]">{attachedDoc.filename}</span>
          <button
            type="button"
            onClick={onClearAttachedDoc}
            aria-label="Remove attached document"
            className="p-0.5 rounded-full hover:bg-white/10 cursor-pointer"
          >
            <X className="w-3 h-3" />
          </button>
        </div>
      )}

      {uploadError && (
        <div className="mb-2 px-3 py-1.5 rounded-xl bg-[#FF2E93]/15 border border-[#FF2E93]/50 text-xs text-[#F4E2C7] flex items-center justify-between">
          <span>{uploadError}</span>
          <button
            type="button"
            onClick={() => setUploadError(null)}
            className="ml-2 text-[#F4E2C7] hover:text-white cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* Extruded 3D Glass Capsule with Glowing Neon Pink Border */}
      <div className="flex items-end gap-2 rounded-full presum-input-bar px-3 py-2">
        <input
          type="file"
          ref={fileInputRef}
          onChange={handleFileChange}
          accept=".pdf"
          className="hidden"
          aria-label="Upload PDF document"
        />

        {/* Champagne Gold Attachment Icon */}
        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          disabled={isUploading}
          aria-label="Attach PDF"
          title="Attach PDF"
          className="p-2 rounded-full text-[#E4C38C] hover:text-[#F4E2C7] hover:bg-white/5 transition-colors cursor-pointer disabled:opacity-50 shrink-0"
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
          className="flex-1 bg-transparent resize-none outline-none py-1.5 text-sm md:text-[15px] text-[#F8FAFC] placeholder-[#E4C38C]/60 max-h-[160px] leading-relaxed"
        />

        {/* Champagne Gold Microphone Icon */}
        <button
          type="button"
          onClick={handleVoiceToggle}
          aria-label={isListening ? "Stop voice input" : "Start voice input"}
          title="Voice input"
          className={`p-2 rounded-full transition-colors cursor-pointer shrink-0 ${
            isListening
              ? "bg-[#FF2E93]/20 text-[#FF45A3] animate-pulse"
              : "text-[#E4C38C] hover:text-[#F4E2C7] hover:bg-white/5"
          }`}
        >
          {isListening ? <MicOff className="w-4 h-4" /> : <Mic className="w-4 h-4" />}
        </button>

        {/* Glowing Circular Neon Pink Send Button with Champagne Gold Paper Airplane */}
        {isLoading && onStopStreaming ? (
          <button
            type="button"
            onClick={onStopStreaming}
            aria-label="Stop generation"
            className="p-2.5 rounded-full bg-gradient-to-tr from-[#FF2E93] to-[#FF45A3] text-[#F4E2C7] shadow-[0_0_22px_rgba(255,46,147,0.65)] transition-all cursor-pointer shrink-0"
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
                ? "bg-gradient-to-tr from-[#FF2E93] to-[#FF45A3] text-[#F4E2C7] shadow-[0_0_24px_rgba(255,46,147,0.7)] hover:scale-105 active:scale-95 cursor-pointer"
                : "bg-[#FF2E93]/20 text-[#E4C38C]/50 border border-[#FF2E93]/35 cursor-not-allowed"
            }`}
          >
            <Send className="w-4 h-4" />
          </button>
        )}
      </div>
    </div>
  );
}
