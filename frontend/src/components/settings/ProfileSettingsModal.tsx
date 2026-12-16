"use client";

import React, { useState } from "react";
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

const DISCIPLINES = [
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

const LEVELS = [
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

export function ProfileSettingsModal(props: ProfileSettingsModalProps) {
  if (!props.isOpen) return null;
  const formKey = `${props.authUser?.id ?? "guest"}-${props.profile?.id ?? "none"}`;
  return <ProfileSettingsForm key={formKey} {...props} />;
}

function ProfileSettingsForm({
  onClose,
  authUser,
  profile,
  onProfileUpdated,
  onLogout,
}: ProfileSettingsModalProps) {
  const [preferredName, setPreferredName] = useState(
    profile?.preferred_name || authUser?.full_name || ""
  );
  const [institution, setInstitution] = useState(profile?.academic_institution || "");
  const [discipline, setDiscipline] = useState(profile?.academic_discipline || DISCIPLINES[0]);
  const [currentLevel, setCurrentLevel] = useState(
    profile?.current_level || authUser?.academic_level || LEVELS[0]
  );
  const [explanationStyle, setExplanationStyle] = useState(
    profile?.explanation_style || "intuitive_first"
  );
  const [goalsText, setGoalsText] = useState((profile?.learning_goals || []).join(", "));
  const [isSaving, setIsSaving] = useState(false);
  const [statusMsg, setStatusMsg] = useState<{ type: "success" | "error"; text: string } | null>(null);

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
      setStatusMsg({ type: "success", text: "Preferences saved to backend profile." });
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
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/75 backdrop-blur-md">
      <div className="w-full max-w-lg rounded-2xl bg-[#0D1219] border border-[#1E293B] shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between px-6 py-4 border-b border-[#1E293B]">
          <div>
            <h2 className="text-base font-semibold text-[#F8FAFC]">
              Presum AI Profile & Preferences
            </h2>
            <p className="text-xs text-[#94A3B8]">
              Personalize how Presum AI adapts explanations and study workflows
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close settings"
            className="p-1.5 rounded-lg hover:bg-[#111822] text-[#94A3B8] hover:text-[#F8FAFC] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <form onSubmit={handleSave} className="p-6 space-y-4 max-h-[75vh] overflow-y-auto">
          {statusMsg && (
            <div
              className={`flex items-center gap-2 p-3 rounded-xl text-xs ${
                statusMsg.type === "success"
                  ? "bg-[#10B981]/15 border border-[#10B981]/40 text-[#00E676]"
                  : "bg-rose-500/15 border border-rose-500/40 text-rose-300"
              }`}
            >
              {statusMsg.type === "success" ? (
                <CheckCircle2 className="w-4 h-4 shrink-0" />
              ) : (
                <AlertCircle className="w-4 h-4 shrink-0" />
              )}
              <span>{statusMsg.text}</span>
            </div>
          )}

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium text-[#CBD5E1] mb-1">Display Name</label>
              <input
                type="text"
                value={preferredName}
                onChange={(e) => setPreferredName(e.target.value)}
                className="w-full px-3 py-2 rounded-xl bg-[#111822] border border-[#1E293B] focus:border-[#10B981] outline-none text-sm text-[#F8FAFC]"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-[#CBD5E1] mb-1">Account Email</label>
              <input
                type="email"
                disabled
                value={authUser?.email || ""}
                className="w-full px-3 py-2 rounded-xl bg-[#111822] border border-[#1E293B] text-sm text-[#64748B] cursor-not-allowed"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <div>
              <label className="block text-xs font-medium text-[#CBD5E1] mb-1">Program / Level</label>
              <select
                value={currentLevel}
                onChange={(e) => setCurrentLevel(e.target.value)}
                className="w-full px-3 py-2 rounded-xl bg-[#111822] border border-[#1E293B] focus:border-[#10B981] outline-none text-sm text-[#F8FAFC]"
              >
                {LEVELS.map((lvl) => (
                  <option key={lvl} value={lvl} className="bg-[#0D1219]">
                    {lvl}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium text-[#CBD5E1] mb-1">Institution</label>
              <input
                type="text"
                value={institution}
                onChange={(e) => setInstitution(e.target.value)}
                placeholder="Optional"
                className="w-full px-3 py-2 rounded-xl bg-[#111822] border border-[#1E293B] focus:border-[#10B981] outline-none text-sm text-[#F8FAFC]"
              />
            </div>
          </div>

          <div>
            <label className="block text-xs font-medium text-[#CBD5E1] mb-1">Subject Focus</label>
            <select
              value={discipline}
              onChange={(e) => setDiscipline(e.target.value)}
              className="w-full px-3 py-2 rounded-xl bg-[#111822] border border-[#1E293B] focus:border-[#10B981] outline-none text-sm text-[#F8FAFC]"
            >
              {DISCIPLINES.map((d) => (
                <option key={d} value={d} className="bg-[#0D1219]">
                  {d}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-[#CBD5E1] mb-1">
              Explanation Style
            </label>
            <select
              value={explanationStyle}
              onChange={(e) => setExplanationStyle(e.target.value)}
              className="w-full px-3 py-2 rounded-xl bg-[#111822] border border-[#1E293B] focus:border-[#10B981] outline-none text-sm text-[#F8FAFC]"
            >
              {EXPLANATION_STYLES.map((st) => (
                <option key={st.value} value={st.value} className="bg-[#0D1219]">
                  {st.label}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-medium text-[#CBD5E1] mb-1">
              Learning Goals (comma-separated)
            </label>
            <input
              type="text"
              value={goalsText}
              onChange={(e) => setGoalsText(e.target.value)}
              className="w-full px-3 py-2 rounded-xl bg-[#111822] border border-[#1E293B] focus:border-[#10B981] outline-none text-sm text-[#F8FAFC]"
            />
          </div>

          <div className="flex items-center justify-between pt-3 border-t border-[#1E293B]">
            <button
              type="button"
              onClick={() => {
                onClose();
                onLogout();
              }}
              className="flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-medium text-rose-400 hover:bg-rose-500/10 cursor-pointer"
            >
              <LogOut className="w-3.5 h-3.5" />
              <span>Sign Out</span>
            </button>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={onClose}
                className="px-4 py-2 rounded-xl text-xs font-medium text-[#94A3B8] hover:bg-[#111822] cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={isSaving}
                className="flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#2563EB] hover:bg-[#1D4ED8] disabled:opacity-50 text-[#F8FAFC] text-xs font-semibold cursor-pointer"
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
