"use client";

import React, { useState } from "react";
import {
  Mail,
  Lock,
  User as UserIcon,
  GraduationCap,
  AlertCircle,
  X,
  ChevronDown,
} from "lucide-react";
import { studyApi } from "@/services/api";
import { PresumLogo } from "@/components/visual/PresumLogo";

interface AuthModalProps {
  isOpen: boolean;
  onClose: () => void;
  onSuccess: () => void;
}

const ACADEMIC_LEVELS = [
  "BDS Student",
  "DMD / DDS Student",
  "Dental Intern",
  "Postgraduate / MDS Resident",
  "INBDE / NDEB Candidate",
  "MBBS / Medical Student",
  "Undergraduate / BSc",
  "Graduate / MSc / PhD",
];

export function AuthModal({ isOpen, onClose, onSuccess }: AuthModalProps) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fullName, setFullName] = useState("");
  const [academicLevel, setAcademicLevel] = useState<string>(ACADEMIC_LEVELS[0]);
  const [error, setError] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  if (!isOpen) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setIsSubmitting(true);

    try {
      if (mode === "login") {
        await studyApi.login(email.trim(), password);
      } else {
        if (!fullName.trim()) {
          throw new Error("Please enter your full name.");
        }
        if (password.length < 12) {
          throw new Error("Password must be at least 12 characters.");
        }
        await studyApi.register(
          email.trim(),
          password,
          fullName.trim(),
          academicLevel
        );
      }
      onClose();
      onSuccess();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/85 backdrop-blur-md">
      <div className="relative w-full max-w-md rounded-2xl presum-ai-card p-6 md:p-8">
        <button
          type="button"
          onClick={onClose}
          aria-label="Close login"
          className="absolute top-4 right-4 p-1.5 rounded-lg text-[#E4C38C] hover:text-[#F4E2C7] hover:bg-white/5 cursor-pointer"
        >
          <X className="w-4 h-4" />
        </button>

        <div className="flex flex-col items-center text-center mb-6">
          <PresumLogo size={96} variant="full" className="mb-2" />
          <p className="text-xs text-[#A1A1AA] mt-1">
            {mode === "login"
              ? "Sign in to access your saved chats, uploaded PDFs, and study memory"
              : "Create your Presum AI account to save chats, PDFs, and study memory"}
          </p>
        </div>

        <div className="grid grid-cols-2 gap-1 p-1 rounded-xl bg-black/70 border border-white/15 mb-5 text-xs font-medium">
          <button
            type="button"
            onClick={() => {
              setMode("login");
              setError(null);
            }}
            className={`py-2 rounded-lg transition-all cursor-pointer ${
              mode === "login"
                ? "bg-[#D4AF37]/18 text-[#F4E2C7] border border-[#D4AF37]/70"
                : "text-[#A1A1AA] hover:text-[#F4E2C7]"
            }`}
          >
            Sign In
          </button>
          <button
            type="button"
            onClick={() => {
              setMode("register");
              setError(null);
            }}
            className={`py-2 rounded-lg transition-all cursor-pointer ${
              mode === "register"
                ? "bg-[#D4AF37]/18 text-[#F4E2C7] border border-[#D4AF37]/70"
                : "text-[#A1A1AA] hover:text-[#F4E2C7]"
            }`}
          >
            Create Account
          </button>
        </div>

        {error && (
          <div
            role="alert"
            className="flex items-center gap-2 p-3 mb-4 rounded-xl bg-[#FF2E93]/15 border border-[#FF2E93]/50 text-[#F4E2C7] text-xs"
          >
            <AlertCircle className="w-4 h-4 text-[#FF45A3] shrink-0" />
            <span>{error}</span>
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          {mode === "register" && (
            <>
              <div>
                <label
                  htmlFor="register-full-name"
                  className="block text-xs font-medium text-[#E4C38C] mb-1.5"
                >
                  Full Name
                </label>
                <div className="relative">
                  <UserIcon className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-[#D4AF37]" />
                  <input
                    id="register-full-name"
                    type="text"
                    required
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    placeholder="e.g., DR. Sristi Biswal"
                    className="w-full pl-9 pr-3 py-2.5 rounded-xl bg-black/75 border border-white/15 focus:border-[#FF2E93] outline-none text-sm text-[#F8FAFC] placeholder-[#71717A]"
                  />
                </div>
              </div>

              <div>
                <label
                  htmlFor="register-academic-level"
                  className="block text-xs font-medium text-[#E4C38C] mb-1.5"
                >
                  Academic Program / Level
                </label>
                <div className="relative">
                  <GraduationCap className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-[#D4AF37] pointer-events-none" />
                  <select
                    id="register-academic-level"
                    value={academicLevel}
                    onChange={(e) => setAcademicLevel(e.target.value)}
                    className="w-full appearance-none pl-9 pr-9 py-2.5 rounded-xl bg-black/75 border border-white/15 focus:border-[#FF2E93] outline-none text-sm text-[#F8FAFC] cursor-pointer"
                  >
                    {ACADEMIC_LEVELS.map((lvl) => (
                      <option key={lvl} value={lvl} className="bg-[#000000] text-[#F4E2C7]">
                        {lvl}
                      </option>
                    ))}
                  </select>
                  <ChevronDown className="w-4 h-4 absolute right-3 top-1/2 -translate-y-1/2 text-[#E4C38C] pointer-events-none" />
                </div>
              </div>
            </>
          )}

          <div>
            <label
              htmlFor="auth-email"
              className="block text-xs font-medium text-[#E4C38C] mb-1.5"
            >
              Email Address
            </label>
            <div className="relative">
              <Mail className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-[#D4AF37]" />
              <input
                id="auth-email"
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@university.edu"
                className="w-full pl-9 pr-3 py-2.5 rounded-xl bg-black/75 border border-white/15 focus:border-[#FF2E93] outline-none text-sm text-[#F8FAFC] placeholder-[#71717A]"
              />
            </div>
          </div>

          <div>
            <label
              htmlFor="auth-password"
              className="block text-xs font-medium text-[#E4C38C] mb-1.5"
            >
              Password
            </label>
            <div className="relative">
              <Lock className="w-4 h-4 absolute left-3 top-1/2 -translate-y-1/2 text-[#D4AF37]" />
              <input
                id="auth-password"
                type="password"
                required
                minLength={mode === "register" ? 12 : 1}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder={mode === "register" ? "Minimum 12 characters" : "••••••••••••"}
                className="w-full pl-9 pr-3 py-2.5 rounded-xl bg-black/75 border border-white/15 focus:border-[#FF2E93] outline-none text-sm text-[#F8FAFC] placeholder-[#71717A]"
              />
            </div>
            {mode === "register" && (
              <p className="mt-1 text-[11px] text-[#A1A1AA]">
                Use at least 12 characters (not containing your email).
              </p>
            )}
          </div>

          <button
            type="submit"
            disabled={isSubmitting}
            className="w-full py-2.5 rounded-xl bg-gradient-to-r from-[#FF2E93] to-[#FF45A3] hover:opacity-95 disabled:opacity-50 text-[#F4E2C7] font-semibold text-sm shadow-[0_0_22px_rgba(255,46,147,0.45)] transition-all cursor-pointer"
          >
            {isSubmitting
              ? "Please wait..."
              : mode === "login"
                ? "Sign In"
                : "Create Account"}
          </button>
        </form>
      </div>
    </div>
  );
}
