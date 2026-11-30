"use client";

import { useEffect, useState } from "react";
import { ArrowDown, Languages } from "lucide-react";

const SOURCE_TEXT =
  "Hello ! welcome to NatiVox. It is a multilingual video dubbing system";

interface LanguageOption {
  id: string;
  label: string;
  nativeLabel: string;
  translation: string;
}

const LANGUAGES: LanguageOption[] = [
  {
    id: "hi",
    label: "Hindi",
    nativeLabel: "हिन्दी",
    translation:
      "नमस्ते ! NatiVox में आपका स्वागत है। यह एक बहुभाषी video dubbing system है",
  },
  {
    id: "bn",
    label: "Bengali",
    nativeLabel: "বাংলা",
    translation:
      "হ্যালো ! NatiVox-এ স্বাগতম। এটি একটি বহুভাষিক video dubbing system",
  },
  {
    id: "ta",
    label: "Tamil",
    nativeLabel: "தமிழ்",
    translation:
      "வணக்கம் ! NatiVox-க்கு வரவேற்கிறோம். இது ஒரு பன்மொழி video dubbing system",
  },
  {
    id: "es",
    label: "Spanish",
    nativeLabel: "Español",
    translation:
      "¡Hola! Bienvenido a NatiVox. Es un sistema de doblaje de vídeos multilingüe.",
  },
];

type Phase = "typing-source" | "translating" | "typing-target" | "holding";

export function TranslationDemo({ eyebrow }: { eyebrow: string }) {
  const [selectedLangId, setSelectedLangId] = useState<string>("hi");
  const [sourceCount, setSourceCount] = useState<number>(0);
  const [targetCount, setTargetCount] = useState<number>(0);
  const [phase, setPhase] = useState<Phase>("typing-source");
  const [reducedMotion, setReducedMotion] = useState<boolean>(false);

  const activeLang =
    LANGUAGES.find((lang) => lang.id === selectedLangId) ?? LANGUAGES[0];

  useEffect(() => {
    const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReducedMotion(motionQuery.matches);

    const handleChange = (e: MediaQueryListEvent) => {
      setReducedMotion(e.matches);
    };
    motionQuery.addEventListener("change", handleChange);
    return () => motionQuery.removeEventListener("change", handleChange);
  }, []);

  useEffect(() => {
    if (reducedMotion) {
      setSourceCount(SOURCE_TEXT.length);
      setTargetCount(activeLang.translation.length);
      setPhase("holding");
      return;
    }

    let timeoutId: ReturnType<typeof setTimeout>;

    if (phase === "typing-source") {
      if (sourceCount < SOURCE_TEXT.length) {
        timeoutId = setTimeout(() => {
          setSourceCount((c) => c + 1);
        }, 28);
      } else {
        timeoutId = setTimeout(() => {
          setPhase("translating");
        }, 350);
      }
    } else if (phase === "translating") {
      timeoutId = setTimeout(() => {
        setPhase("typing-target");
      }, 450);
    } else if (phase === "typing-target") {
      if (targetCount < activeLang.translation.length) {
        timeoutId = setTimeout(() => {
          setTargetCount((c) => c + 1);
        }, 26);
      } else {
        timeoutId = setTimeout(() => {
          setPhase("holding");
        }, 3200);
      }
    } else if (phase === "holding") {
      timeoutId = setTimeout(() => {
        setSourceCount(0);
        setTargetCount(0);
        setPhase("typing-source");
      }, 400);
    }

    return () => clearTimeout(timeoutId);
  }, [phase, sourceCount, targetCount, activeLang.translation.length, reducedMotion]);

  const handleLanguageSelect = (langId: string) => {
    if (langId === selectedLangId) return;
    setSelectedLangId(langId);
    if (reducedMotion) {
      const next = LANGUAGES.find((l) => l.id === langId) ?? LANGUAGES[0];
      setSourceCount(SOURCE_TEXT.length);
      setTargetCount(next.translation.length);
      setPhase("holding");
    } else {
      setSourceCount(SOURCE_TEXT.length);
      setTargetCount(0);
      setPhase("translating");
    }
  };

  const visibleSource = SOURCE_TEXT.slice(0, sourceCount);
  const visibleTarget = activeLang.translation.slice(0, targetCount);

  return (
    <div className="flex h-full w-full flex-col justify-between gap-2.5 rounded-[20px] border border-navy/[0.06] bg-paper/85 p-4 sm:gap-3 sm:p-5">
      <div className="flex items-center justify-between gap-2">
        <span className="font-sub text-[11px] font-semibold tracking-[0.14em] text-navy/60 sm:text-xs">
          {eyebrow}
        </span>
        <div
          className="flex flex-wrap items-center justify-end gap-1"
          role="group"
          aria-label="Target translation language"
        >
          {LANGUAGES.map((lang) => {
            const isSelected = lang.id === selectedLangId;
            return (
              <button
                key={lang.id}
                type="button"
                onClick={() => handleLanguageSelect(lang.id)}
                aria-pressed={isSelected}
                className={`rounded-full px-2 py-0.5 font-sub text-[11px] font-semibold transition-colors duration-150 ${isSelected
                    ? "bg-accent text-paper shadow-sm"
                    : "bg-navy/[0.05] text-navy/70 hover:bg-navy/[0.1] hover:text-ink"
                  }`}
              >
                {lang.label}
              </button>
            );
          })}
        </div>
      </div>

      <div className="flex flex-1 flex-col justify-center gap-2">
        <div className="rounded-xl border border-navy/[0.08] bg-panel/60 px-3.5 py-2.5">
          <div className="mb-1 flex items-center justify-between">
            <span className="font-sub text-[10px] font-semibold uppercase tracking-[0.12em] text-navy/55">
              English · Source
            </span>
            <span className="text-[10px] font-medium text-navy/45">
              Auto-detected
            </span>
          </div>
          <p className="min-h-[2.6em] text-xs leading-relaxed text-ink sm:text-[13px]">
            {visibleSource}
            {phase === "typing-source" && !reducedMotion && (
              <span
                aria-hidden="true"
                className="ml-0.5 inline-block h-[1em] w-[1.5px] translate-y-[2px] animate-pulse bg-accent"
              />
            )}
          </p>
        </div>

        <div className="flex items-center justify-center gap-1.5 text-[11px] font-medium text-accent">
          <span className="flex h-5 w-5 items-center justify-center rounded-full bg-accent/10">
            <ArrowDown
              aria-hidden="true"
              className={`h-3 w-3 ${phase === "translating" ? "animate-bounce" : ""}`}
            />
          </span>
          <span className="font-sub text-[11px] font-semibold tracking-wide">
            {phase === "translating"
              ? `Translating to ${activeLang.label}…`
              : `${activeLang.label} (${activeLang.nativeLabel})`}
          </span>
        </div>

        <div className="rounded-xl border border-accent/25 bg-accent/[0.05] px-3.5 py-2.5">
          <div className="mb-1 flex items-center justify-between">
            <span className="flex items-center gap-1 font-sub text-[10px] font-semibold uppercase tracking-[0.12em] text-accent">
              <Languages aria-hidden="true" className="h-3 w-3" />
              {activeLang.label} · Output
            </span>
            <span
              className={`h-1.5 w-1.5 rounded-full ${phase === "translating"
                  ? "animate-ping bg-accent"
                  : "bg-accent/70"
                }`}
            />
          </div>
          <p className="min-h-[2.6em] text-xs font-medium leading-relaxed text-ink sm:text-[13px]">
            {phase === "typing-source" ? (
              <span className="text-navy/35">Waiting for speech input…</span>
            ) : phase === "translating" ? (
              <span className="text-accent/75">Generating translation…</span>
            ) : (
              <>
                {visibleTarget}
                {phase === "typing-target" && !reducedMotion && (
                  <span
                    aria-hidden="true"
                    className="ml-0.5 inline-block h-[1em] w-[1.5px] translate-y-[2px] animate-pulse bg-accent"
                  />
                )}
              </>
            )}
          </p>
        </div>
      </div>
    </div>
  );
}
