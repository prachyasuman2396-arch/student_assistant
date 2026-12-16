"use client";

import React, { useState, useEffect } from "react";
import { X, BookOpen, Upload, FileText, CheckCircle2, Clock, AlertCircle, RotateCcw, Trash2 } from "lucide-react";
import { studyApi, StudyDocument, isDocumentReady, isDocumentInProgress } from "@/services/api";

interface LibraryModalProps {
  isOpen: boolean;
  onClose: () => void;
  onSelectDocumentForChat?: (doc: StudyDocument) => void;
}

export function LibraryModal({ isOpen, onClose, onSelectDocumentForChat }: LibraryModalProps) {
  const [documents, setDocuments] = useState<StudyDocument[]>([]);
  const [isUploading, setIsUploading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadDocs = async () => {
    const docs = await studyApi.getDocuments();
    setDocuments(docs);
  };

  useEffect(() => {
    if (!isOpen) return;
    let active = true;
    studyApi.getDocuments().then((docs) => {
      if (active) setDocuments(docs);
    });
    return () => {
      active = false;
    };
  }, [isOpen]);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setErrorMsg(null);

    try {
      setIsUploading(true);
      await studyApi.uploadDocument(file);
      await loadDocs();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to upload PDF (max 25MB).");
    } finally {
      setIsUploading(false);
      e.target.value = "";
    }
  };

  const handleRetry = async (docId: string) => {
    try {
      await studyApi.retryDocument(docId);
      await loadDocs();
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Retry failed.");
    }
  };

  const handleDelete = async (docId: string) => {
    const ok = await studyApi.deleteDocument(docId);
    if (ok) setDocuments((prev) => prev.filter((d) => d.id !== docId));
  };

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/85 backdrop-blur-md">
      <div className="relative w-full max-w-xl max-h-[82vh] rounded-2xl presum-ai-card flex flex-col overflow-hidden">
        <div className="flex items-center justify-between p-5 border-b border-white/10">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-xl bg-[#FF2E93]/15 border border-[#FF2E93]/40 text-[#FF45A3]">
              <BookOpen className="w-5 h-5" />
            </div>
            <div>
              <h2 className="font-semibold text-base text-[#F4E2C7]">
                Textbook & Lecture Notes Library
              </h2>
              <p className="text-xs text-[#A1A1AA]">
                Manage indexed PDFs for grounded RAG citations
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close library"
            className="p-1.5 rounded-lg text-[#E4C38C] hover:text-[#F4E2C7] hover:bg-white/5 cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="p-4 border-b border-white/10 bg-black/40">
          <label className="flex items-center justify-center gap-2 w-full py-3 px-4 rounded-xl border border-dashed border-[#D4AF37]/60 hover:border-[#F4E2C7] cursor-pointer transition-colors text-xs font-medium text-[#F4E2C7] bg-[#D4AF37]/8">
            <Upload className="w-4 h-4 text-[#D4AF37]" />
            <span>{isUploading ? "Uploading to pipeline..." : "Upload Textbook or Notes (PDF)"}</span>
            <input
              type="file"
              accept=".pdf"
              onChange={handleUpload}
              disabled={isUploading}
              className="hidden"
            />
          </label>
          {errorMsg && (
            <p className="mt-2 text-xs text-[#FF45A3] text-center">{errorMsg}</p>
          )}
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-2.5">
          {documents.length === 0 ? (
            <div className="text-center py-10 text-xs text-[#A1A1AA]">
              No study documents uploaded yet. Upload lecture notes or textbooks above.
            </div>
          ) : (
            documents.map((doc) => (
              <div
                key={doc.id}
                className="flex items-center justify-between p-3.5 rounded-xl presum-glass-widget text-xs hover:border-[#FF2E93]/60 transition-colors"
              >
                <div className="flex items-center gap-3 truncate mr-2">
                  <div className="p-2 rounded-lg bg-black/70 border border-white/15 text-[#FF45A3]">
                    <FileText className="w-4 h-4" />
                  </div>
                  <div className="truncate">
                    <div className="font-semibold text-[#F4E2C7] truncate">{doc.filename}</div>
                    <div className="text-[11px] font-mono text-[#A1A1AA] flex items-center gap-2">
                      <span>{doc.page_count} pages</span>
                      <span>•</span>
                      <span>{(doc.file_size_bytes / (1024 * 1024)).toFixed(1)} MB</span>
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-2 shrink-0">
                  {isDocumentReady(doc) ? (
                    <span className="flex items-center gap-1 text-[10px] font-mono text-[#F4E2C7] bg-[#D4AF37]/15 border border-[#D4AF37]/45 px-2 py-0.5 rounded-full">
                      <CheckCircle2 className="w-3 h-3 text-[#D4AF37]" /> Ready
                    </span>
                  ) : isDocumentInProgress(doc) ? (
                    <span className="flex items-center gap-1 text-[10px] font-mono text-[#E4C38C] bg-white/5 border border-white/15 px-2 py-0.5 rounded-full">
                      <Clock className="w-3 h-3" /> {doc.status}
                    </span>
                  ) : (
                    <button
                      type="button"
                      onClick={() => handleRetry(doc.id)}
                      className="flex items-center gap-1 text-[10px] font-mono text-[#FF45A3] bg-[#FF2E93]/15 border border-[#FF2E93]/40 px-2 py-0.5 rounded-full hover:bg-[#FF2E93]/25 cursor-pointer"
                    >
                      <AlertCircle className="w-3 h-3" /> Retry <RotateCcw className="w-2.5 h-2.5" />
                    </button>
                  )}

                  {onSelectDocumentForChat && isDocumentReady(doc) && (
                    <button
                      type="button"
                      onClick={() => onSelectDocumentForChat(doc)}
                      className="px-2.5 py-1 rounded-lg bg-[#FF2E93] hover:bg-[#FF45A3] text-[#F4E2C7] text-[11px] font-medium transition-colors cursor-pointer"
                    >
                      Attach
                    </button>
                  )}

                  <button
                    type="button"
                    onClick={() => handleDelete(doc.id)}
                    aria-label={`Delete ${doc.filename}`}
                    className="p-1.5 rounded-lg text-[#A1A1AA] hover:text-[#FF45A3] hover:bg-white/5 cursor-pointer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
