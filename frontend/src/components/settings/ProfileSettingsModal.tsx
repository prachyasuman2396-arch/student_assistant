"use client";

import React, { useState, useEffect } from "react";
import { X, Save, LogOut, CheckCircle2, AlertCircle } from "lucide-react";
import { AuthUser, StudentProfile, studyApi } from "@/services/api";

interface ProfileSettingsModalProps {
  isOpen: boolean;
  onClose: () => void;
  authUser: AuthUser | null;
  profile: StudentProfile | null;
  onProfileUpdated: (updated: StudentProfile) => void;
  onLogout: () => void;
}

const DENTAL_DISCIPLINES = [
  "Dentistry (General)",
  "Endodontics",
  "Periodontology",
  "Prosthodontics",
  "Operative & Restorative Dentistry",
  "Oral & Maxillofacial Surgery",
  "Oral Pathology & Medicine",
  "Orthodontics",
  "Pediatric Dentistry",
];

const DENTAL_LEVELS = [
  "BDS Student",
  "DMD / DDS Student",
  "Dental Intern",
  "Postgraduate / MDS Resident",
  "INBDE / NDEB Candidate",
];

const EXPLANATION_STYLES = [
  { value: "intuitive_first", label: "Plain Language First, Then Clinical Depth" },
  { value: "clinical_case_based", label: "Clinical Case-Based Reasoning" },
  { value: "concise_exam", label: "Concise Exam & Board Bullet Points" },
  { value: "step_by_step", label: "Step-by-Step Mechanism Breakdown" },
];

export function ProfileSettingsModal({
  isOpen,
  onClose,
  authUser,
  profile,
  onProfileUpdated,
  onLogout,
}: ProfileSettingsModalProps) {
  const [preferredName, setPreferredName] = useState("");
  const [institution, setInstitution] = useState("");
  const [discipline, setDiscipline] = useState(DENTAL_DISCIPLINES[0]);
  const [currentLevel, setCurrentLevel] = useState(DENTAL_LEVELS[0]);
  const [explanationStyle, setExplanationStyle] = useState("intuitive_first");
  const [goalsText, setGoalsText] = useState("");
  const [isSaving, setIsSaving] = useState(false);
  const [statusMsg, setStatusMsg] = useState<{ type: "success" | "error"; text: string } | null>(null);

  useEffect(() => {
    if (isOpen) {
      setPreferredName(profile?.preferred_name || authUser?.full_name || "");
      setInstitution(profile?.academic_institution || "");
      setDiscipline(profile?.academic_discipline || DENTAL_DISCIPLINES[0]);
      setCurrentLevel(profile?.current_level || authUser?.academic_level || DENTAL_LEVELS[0]);
      setExplanationStyle(profile?.explanation_style || "intuitive_first");
      setGoalsText((profile?.learning_goals || []).join(", "));
      setStatusMsg(null);
    }
  }, [isOpen, profile, authUser]);

  if (!isOpen) return null;

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsSaving(true);
    setStatusMsg(null);

    const parsedGoals = goalsText
      .split(",")
      .map((g) => g.trim())
      .filter(Boolean);

    try {
      const updated = await studyApi.updateProfile({
        preferred_name: preferredName.trim() || undefined,
        academic_institution: institution.trim() || undefined,
        academic_discipline: discipline,
        current_level: currentLevel,
        explanation_style: explanationStyle,
        learning_goals: parsedGoals,
      });
      if (updated) {
        onProfileUpdated(updated);
      }
      setStatusMsg({ type: "success", text: "Your study preferences have been saved." });
    } catch (err: unknown) {
      setStatusMsg({
        type: "error",
        text: err instanceof Error ? err.message : "Could not save settings.",
      });
    } finally {
      setIsSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/40 backdrop-blur-sm">
      <div className="w-full max-w-lg rounded-2xl glass-panel border border-[var(--border-light)] shadow-2xl bg-white/95 dark:bg-zinc-900/95 overflow-hidden">
        <div className="flex items-center justify-between px-6 py-4 border-b border-[var(--border-light)]">
          <div>
            <h2 className="text-base font-semibold text-[var(--text-primary)]">
              Account & Study Preferences
            </h2>
            <p className="text-xs text-[var(--text-muted)]">
              Personalize how your Dental AI Companion teaches and quizzes you
            </p>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 rounded-lg hover:bg-black/5 dark:hover:bg-white/5 text-[var(--text-muted)] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <form onSubmit={handleSave} className="p-6 space-y-4 max-h-[75vh] overflow-y-auto">
          {statusMsg && (
            <div
              className={`flex items-center gap-2 p-3 rounded-xl text-xs ${
                statusMsg.type === "success"
                  ? "bg-emerald-500/10 border border-emerald-500/20 text-emerald-700 dark:text-emerald-400"
                  : "bg-red-500/10 border border-red-500/20 text-red-600 dark:text-red-400"
              }`}
            >
              {statusMsg.type === "success" ? (
                <CheckCircle2 className="w-4 h-4 flex-shrink-0" />
              ) : (
                <AlertCircle className="w-4 h-4 flex-shrink-0" />
              )}
              <span>{statusMsg.text}</span>
            </div>
          )}

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium text-[var(--text-secondary)] mb-1">
                Display Name
              </label>
              <input
                type="text"
                value={preferredName}
                onChange={(e) => setPreferredName(e.target.value)}
                placeholder="Your name"
                className="w-full px-3 py-2 rounded-xl bg-black/5 dark:bg-white/5 border border-[var(--border-light)] focus:border-violet-500 outline-none text-sm text-[var(--text-primary)]"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-[var(--text-secondary)] mb-1">
                Account Email
              </label>
              <input
                type="email"
                disabled
                value={authUser?.email || ""}
                className="w-full px-3 py-2 rounded-xl bg-black/5 dark:bg-white/5 border border-[var(--border-light)] text-sm text-[var(--text-muted)] cursor-not-allowed"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium text-[var(--text-secondary)] mb-1">
                Dental Program / Level
              </label>
              <select
                value={currentLevel}
                onChange={(e) => setCurrentLevel(e.target.value)}
                className="w-full px-3 py-2 rounded-xl bg-black/5 dark:bg-white/5 border border-[var(--border-light)] focus:border-violet-500 outline-none text-sm text-[var(--text-primary)]"
              >
                {DENTAL_LEVELS.map((lvl) => (
                  <option key={lvl} value={lvl} className="bg-white dark:bg-zinc-900">
                    {lvl}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-[var(--text-secondary)] mb-1">
                Dental School / Institution
              </label>
              <input
                type="text"
                value={institution}
                onChange={(e) => setInstitution(e.target.value)}
                placeholder="Optional (e.g., NYU Dentistry)"
                className="w-full px-3 py-2 rounded-xl bg-black/5 dark:bg-white/5 border border-[var(--border-light)] focus:border-violet-500 outline-none text-sm text-[var(--text-primary)]"
              />
            </div>
          </div>

          <div>
            <label className="block text-xs font-medium text-[var(--text-secondary)] mb-1">
              Primary Dental Subject Focus
            </label>
            <select
              value={discipline}
              onChange={(e) => setDiscipline(e.target.value)}
              className="w-full px-3 py-2 rounded-xl bg-black/5 dark:bg-white/5 border border-[var(--border-light)] focus:border-violet-500 outline-none text-sm text-[var(--text-primary)]"
            >
              {DENTAL_DISCIPLINES.map((d) => (
                <option key={d} value={d} className="bg-white dark:bg-zinc-900">
                  {d}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-[var(--text-secondary)] mb-1">
              Preferred Explanation Style
            </label>
            <select
              value={explanationStyle}
              onChange={(e) => setExplanationStyle(e.target.value)}
              className="w-full px-3 py-2 rounded-xl bg-black/5 dark:bg-white/5 border border-[var(--border-light)] focus:border-violet-500 outline-none text-sm text-[var(--text-primary)]"
            >
              {EXPLANATION_STYLES.map((st) => (
                <option key={st.value} value={st.value} className="bg-white dark:bg-zinc-900">
                  {st.label}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-[var(--text-secondary)] mb-1">
              Current Study Goals (comma-separated)
            </label>
            <input
              type="text"
              value={goalsText}
              onChange={(e) => setGoalsText(e.target.value)}
              placeholder="e.g., Master Endodontics, Pass INBDE, Periodontal Staging"
              className="w-full px-3 py-2 rounded-xl bg-black/5 dark:bg-white/5 border border-[var(--border-light)] focus:border-violet-500 outline-none text-sm text-[var(--text-primary)]"
            />
          </div>

          <div className="flex items-center justify-between pt-3 border-t border-[var(--border-light)]">
            <button
              type="button"
              onClick={() => {
                onClose();
                onLogout();
              }}
              className="flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-medium text-red-600 dark:text-red-400 hover:bg-red-500/10 transition-colors cursor-pointer"
            >
              <LogOut className="w-3.5 h-3.5" />
              <span>Sign Out</span>
            </button>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={onClose}
                className="px-4 py-2 rounded-xl text-xs font-medium text-[var(--text-secondary)] hover:bg-black/5 dark:hover:bg-white/5 cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={isSaving}
                className="flex items-center gap-1.5 px-4 py-2 rounded-xl bg-violet-600 hover:bg-violet-700 disabled:opacity-50 text-white text-xs font-medium shadow-sm cursor-pointer"
              >
                <Save className="w-3.5 h-3.5" />
                <span>{isSaving ? "Saving..." : "Save Preferences"}</span>
              </button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}
