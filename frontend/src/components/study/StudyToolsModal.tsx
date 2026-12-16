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
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/85 backdrop-blur-md">
      <div className="relative w-full max-w-2xl max-h-[85vh] rounded-2xl presum-ai-card flex flex-col overflow-hidden">
        <div className="flex items-center justify-between p-5 border-b border-white/10">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-xl bg-[#D4AF37]/15 border border-[#D4AF37]/45 text-[#F4E2C7]">
              <GraduationCap className="w-5 h-5" />
            </div>
            <div>
              <h2 className="font-semibold text-base text-[#F4E2C7]">
                Presum Study Workflows
              </h2>
              <p className="text-xs text-[#A1A1AA]">
                High-yield MCQs, active-recall flashcards, oral viva, and study schedules
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close study workflows"
            className="p-1.5 rounded-lg text-[#E4C38C] hover:text-[#F4E2C7] hover:bg-white/5 cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <div className="p-5 border-b border-white/10 space-y-4">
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
                    ? "bg-[#D4AF37]/18 border-[#D4AF37] text-[#F4E2C7]"
                    : "bg-black/60 border-white/12 text-[#A1A1AA] hover:text-[#F4E2C7]"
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
              className="flex-1 px-3.5 py-2 rounded-xl bg-black/75 border border-white/15 text-xs text-[#F8FAFC] outline-none focus:border-[#FF2E93]"
            />
            <button
              type="button"
              onClick={handleGenerate}
              disabled={isLoading || !topic.trim()}
              className="px-4 py-2 rounded-xl bg-gradient-to-r from-[#FF2E93] to-[#FF45A3] text-[#F4E2C7] text-xs font-semibold shadow-[0_0_16px_rgba(255,46,147,0.4)] transition-all cursor-pointer disabled:opacity-50 flex items-center gap-1.5"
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
          {errorMsg && <p className="text-xs text-[#FF45A3]">{errorMsg}</p>}
        </div>

        <div className="flex-1 overflow-y-auto p-5 space-y-4">
          {activeTab === "quiz" && (
            quizQuestions.length === 0 ? (
              <div className="text-center py-12 text-xs text-[#A1A1AA]">
                Enter a topic and click Generate to practice MCQs.
              </div>
            ) : (
              quizQuestions.map((q, idx) => {
                const userAns = selectedAnswers[idx];
                return (
                  <div key={idx} className="p-4 rounded-xl presum-glass-widget space-y-3 text-xs">
                    <div className="font-semibold text-sm text-[#F4E2C7]">
                      {idx + 1}. {q.question}
                    </div>
                    <div className="space-y-1.5">
                      {q.options.map((opt, optIdx) => {
                        const isSelected = userAns === opt;
                        const isCorrect = opt === q.correct_answer;
                        let btnStyle = "bg-black/60 border-white/12 text-[#F8FAFC] hover:border-[#D4AF37]";
                        if (userAns) {
                          if (isCorrect) btnStyle = "bg-[#D4AF37]/20 border-[#D4AF37] text-[#F4E2C7]";
                          else if (isSelected) btnStyle = "bg-[#FF2E93]/20 border-[#FF2E93] text-[#FF45A3]";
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
                      <div className="p-3 rounded-lg bg-black/70 border border-[#D4AF37]/45 text-[11px] text-[#F8FAFC]">
                        <strong className="text-[#E4C38C]">Explanation: </strong>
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
              <div className="text-center py-12 text-xs text-[#A1A1AA]">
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
                      className="p-4 rounded-xl presum-glass-widget hover:border-[#FF2E93]/60 min-h-[140px] flex flex-col justify-between cursor-pointer transition-all"
                    >
                      <div className="text-xs font-semibold leading-relaxed">
                        {isFlipped ? (
                          <span className="text-[#FF45A3]">{fc.answer}</span>
                        ) : (
                          <span className="text-[#F4E2C7]">{fc.question}</span>
                        )}
                      </div>
                      <div className="text-[10px] text-[#A1A1AA] pt-2 border-t border-white/10 flex justify-between">
                        <span>{isFlipped ? "Answer" : "Question"}</span>
                        <span className="text-[#E4C38C]">Click to flip</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            )
          )}

          {activeTab === "viva" && (
            vivaItems.length === 0 ? (
              <div className="text-center py-12 text-xs text-[#A1A1AA]">
                Enter a topic and click Generate to practice oral viva questions.
              </div>
            ) : (
              <div className="space-y-3">
                {vivaItems.map((v, idx) => (
                  <div key={idx} className="p-4 rounded-xl presum-glass-widget space-y-2 text-xs">
                    <div className="font-semibold text-sm text-[#F4E2C7] flex items-center gap-2">
                      <MessageSquare className="w-4 h-4 text-[#FF45A3]" />
                      <span>Viva {idx + 1}: {String(v.viva_question || "")}</span>
                    </div>
                    <div className="p-3 rounded-lg bg-black/70 text-[#F8FAFC]">
                      <strong className="text-[#E4C38C]">Model Answer: </strong>
                      {String(v.model_answer || "")}
                    </div>
                  </div>
                ))}
              </div>
            )
          )}

          {activeTab === "plan" && (
            !studyPlan ? (
              <div className="text-center py-12 text-xs text-[#A1A1AA]">
                Enter a subject and click Generate to build a multi-week study plan.
              </div>
            ) : (
              <div className="space-y-3 text-xs">
                <div className="p-4 rounded-xl presum-glass-widget border-[#FF2E93]/50">
                  <div className="font-semibold text-sm text-[#F4E2C7] flex items-center gap-2">
                    <Calendar className="w-4 h-4 text-[#FF45A3]" />
                    <span>{String(studyPlan.subject || topic)} — Study Plan</span>
                  </div>
                </div>
                {Array.isArray(studyPlan.weekly_plan) &&
                  studyPlan.weekly_plan.map((wk: Record<string, unknown>, idx: number) => (
                    <div key={idx} className="p-3.5 rounded-xl presum-glass-widget space-y-1">
                      <div className="font-semibold text-[#F4E2C7]">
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
