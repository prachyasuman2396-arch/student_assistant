"use client";

import React, { useState } from "react";
import { X, GraduationCap, Sparkles, Calendar, MessageSquare } from "lucide-react";
import { studyApi, QuizQuestion, Flashcard } from "@/services/api";

interface StudyToolsModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export function StudyToolsModal({ isOpen, onClose }: StudyToolsModalProps) {
  const [activeTab, setActiveTab] = useState<"quiz" | "flashcards" | "viva" | "plan">("quiz");
  const [topic, setTopic] = useState("Cellular Respiration & Metabolism");
  const [isLoading, setIsLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [quizQuestions, setQuizQuestions] = useState<QuizQuestion[]>([]);
  const [flashcards, setFlashcards] = useState<Flashcard[]>([]);
  const [vivaItems, setVivaItems] = useState<Record<string, unknown>[]>([]);
  const [studyPlan, setStudyPlan] = useState<Record<string, unknown> | null>(null);
  const [selectedAnswers, setSelectedAnswers] = useState<Record<number, string>>({});
  const [revealedFlashcards, setRevealedFlashcards] = useState<Record<number, boolean>>({});

  if (!isOpen) return null;

  const handleGenerate = async () => {
    if (!topic.trim()) return;
    setErrorMsg(null);
    try {
      setIsLoading(true);
      if (activeTab === "quiz") {
        const res = await studyApi.generateQuiz(topic, 3);
        setQuizQuestions(res);
        setSelectedAnswers({});
      } else if (activeTab === "flashcards") {
        const res = await studyApi.generateFlashcards(topic, 4);
        setFlashcards(res);
        setRevealedFlashcards({});
      } else if (activeTab === "viva") {
        const res = await studyApi.generateViva(topic, 3);
        setVivaItems(res);
      } else if (activeTab === "plan") {
        const res = await studyApi.generateStudyPlan(topic, 4, 12);
        setStudyPlan(res);
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to generate study materials.");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/75 backdrop-blur-md">
      <div className="relative w-full max-w-2xl max-h-[85vh] rounded-2xl bg-[#0D1219] border border-[#2563EB]/50 shadow-[0_0_30px_rgba(37,99,235,0.18)] flex flex-col overflow-hidden">
        <div className="flex items-center justify-between p-5 border-b border-[#1E293B]">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-xl bg-[#2563EB]/15 border border-[#2563EB]/40 text-[#60A5FA]">
              <GraduationCap className="w-5 h-5" />
            </div>
            <div>
              <h2 className="font-semibold text-base text-[#F8FAFC]">
                Presum Study Workflows
              </h2>
              <p className="text-xs text-[#94A3B8]">
                High-yield MCQs, active-recall flashcards, oral viva, and study schedules
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close study workflows"
            className="p-1.5 rounded-lg text-[#94A3B8] hover:text-[#F8FAFC] hover:bg-[#111822] cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="p-5 border-b border-[#1E293B] space-y-4">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
            {(
              [
                ["quiz", "Exam MCQs"],
                ["flashcards", "Flashcards"],
                ["viva", "Oral Viva"],
                ["plan", "Study Plan"],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setActiveTab(id)}
                className={`py-2 text-xs font-semibold rounded-xl border transition-all cursor-pointer ${
                  activeTab === id
                    ? "bg-[#0F1E3D] border-[#2563EB] text-[#F8FAFC]"
                    : "bg-[#111822] border-[#1E293B] text-[#94A3B8] hover:text-[#F8FAFC]"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          <div className="flex gap-2">
            <input
              type="text"
              value={topic}
              onChange={(e) => setTopic(e.target.value)}
              placeholder="Enter subject or study topic..."
              className="flex-1 px-3.5 py-2 rounded-xl bg-[#111822] border border-[#1E293B] text-xs text-[#F8FAFC] outline-none focus:border-[#10B981]"
            />
            <button
              type="button"
              onClick={handleGenerate}
              disabled={isLoading || !topic.trim()}
              className="px-4 py-2 rounded-xl bg-[#2563EB] hover:bg-[#1D4ED8] text-[#F8FAFC] text-xs font-semibold transition-all cursor-pointer disabled:opacity-50 flex items-center gap-1.5"
            >
              {isLoading ? (
                <div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin" />
              ) : (
                <>
                  <Sparkles className="w-3.5 h-3.5" />
                  <span>Generate</span>
                </>
              )}
            </button>
          </div>
          {errorMsg && <p className="text-xs text-rose-400">{errorMsg}</p>}
        </div>

        <div className="flex-1 overflow-y-auto p-5 space-y-4">
          {activeTab === "quiz" && (
            quizQuestions.length === 0 ? (
              <div className="text-center py-12 text-xs text-[#94A3B8]">
                Enter a topic and click Generate to practice MCQs.
              </div>
            ) : (
              quizQuestions.map((q, idx) => {
                const userAns = selectedAnswers[idx];
                return (
                  <div key={idx} className="p-4 rounded-xl bg-[#111822] border border-[#1E293B] space-y-3 text-xs">
                    <div className="font-semibold text-sm text-[#F8FAFC]">
                      {idx + 1}. {q.question}
                    </div>
                    <div className="space-y-1.5">
                      {q.options.map((opt, optIdx) => {
                        const isSelected = userAns === opt;
                        const isCorrect = opt === q.correct_answer;
                        let btnStyle = "bg-[#0D1219] border-[#1E293B] text-[#CBD5E1] hover:border-[#2563EB]";
                        if (userAns) {
                          if (isCorrect) btnStyle = "bg-[#10B981]/15 border-[#10B981] text-[#00E676]";
                          else if (isSelected) btnStyle = "bg-rose-500/15 border-rose-500 text-rose-300";
                        }
                        return (
                          <button
                            key={optIdx}
                            type="button"
                            onClick={() => setSelectedAnswers((prev) => ({ ...prev, [idx]: opt }))}
                            className={`w-full text-left px-3.5 py-2 rounded-lg border transition-all cursor-pointer text-xs ${btnStyle}`}
                          >
                            {opt}
                          </button>
                        );
                      })}
                    </div>
                    {userAns && (
                      <div className="p-3 rounded-lg bg-[#0D1219] border border-[#10B981]/40 text-[11px] text-[#CBD5E1]">
                        <strong className="text-[#00E676]">Explanation: </strong>
                        {q.explanation}
                      </div>
                    )}
                  </div>
                );
              })
            )
          )}

          {activeTab === "flashcards" && (
            flashcards.length === 0 ? (
              <div className="text-center py-12 text-xs text-[#94A3B8]">
                Enter a topic and click Generate to create active-recall flashcards.
              </div>
            ) : (
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {flashcards.map((fc, idx) => {
                  const isFlipped = revealedFlashcards[idx];
                  return (
                    <div
                      key={idx}
                      onClick={() => setRevealedFlashcards((prev) => ({ ...prev, [idx]: !prev[idx] }))}
                      className="p-4 rounded-xl bg-[#111822] border border-[#1E293B] hover:border-[#10B981]/50 min-h-[140px] flex flex-col justify-between cursor-pointer transition-all"
                    >
                      <div className="text-xs font-semibold leading-relaxed">
                        {isFlipped ? (
                          <span className="text-[#00E676]">{fc.answer}</span>
                        ) : (
                          <span className="text-[#F8FAFC]">{fc.question}</span>
                        )}
                      </div>
                      <div className="text-[10px] text-[#94A3B8] pt-2 border-t border-[#1E293B] flex justify-between">
                        <span>{isFlipped ? "Answer" : "Question"}</span>
                        <span className="text-[#60A5FA]">Click to flip</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            )
          )}

          {activeTab === "viva" && (
            vivaItems.length === 0 ? (
              <div className="text-center py-12 text-xs text-[#94A3B8]">
                Enter a topic and click Generate to practice oral viva questions.
              </div>
            ) : (
              <div className="space-y-3">
                {vivaItems.map((v, idx) => (
                  <div key={idx} className="p-4 rounded-xl bg-[#111822] border border-[#1E293B] space-y-2 text-xs">
                    <div className="font-semibold text-sm text-[#F8FAFC] flex items-center gap-2">
                      <MessageSquare className="w-4 h-4 text-[#10B981]" />
                      <span>Viva {idx + 1}: {String(v.viva_question || "")}</span>
                    </div>
                    <div className="p-3 rounded-lg bg-[#0D1219] text-[#CBD5E1]">
                      <strong className="text-[#00E676]">Model Answer: </strong>
                      {String(v.model_answer || "")}
                    </div>
                  </div>
                ))}
              </div>
            )
          )}

          {activeTab === "plan" && (
            !studyPlan ? (
              <div className="text-center py-12 text-xs text-[#94A3B8]">
                Enter a subject and click Generate to build a multi-week study plan.
              </div>
            ) : (
              <div className="space-y-3 text-xs">
                <div className="p-4 rounded-xl bg-[#111822] border border-[#10B981]/40">
                  <div className="font-semibold text-sm text-[#00E676] flex items-center gap-2">
                    <Calendar className="w-4 h-4" />
                    <span>{String(studyPlan.subject || topic)} — Study Plan</span>
                  </div>
                </div>
                {Array.isArray(studyPlan.weekly_plan) &&
                  studyPlan.weekly_plan.map((wk: Record<string, unknown>, idx: number) => (
                    <div key={idx} className="p-3.5 rounded-xl bg-[#111822] border border-[#1E293B] space-y-1">
                      <div className="font-semibold text-[#F8FAFC]">
                        Week {String(wk.week_number || idx + 1)}: {String(wk.theme || "")}
                      </div>
                    </div>
                  ))}
              </div>
            )
          )}
        </div>
      </div>
    </div>
  );
}
