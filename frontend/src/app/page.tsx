import Link from "next/link";
import { ArrowRight, AudioLines, Languages, ScanFace, Video } from "lucide-react";
import type { LucideIcon } from "lucide-react";

import { SiteHeader } from "@/components/site-header";
import { SiteFooter } from "@/components/site-footer";
import { FeatureSticker, HeroStickers, WorkflowSticker } from "@/components/stickers";
import { SyncDemo } from "@/components/sync-demo";
import { TranslationDemo } from "@/components/translation-demo";
import { VoiceSoundDemo } from "@/components/voice-sound-demo";
import { Button } from "@/components/ui/button";
import { HeroWaveform } from "@/components/waveform";

const gettingStarted = "https://github.com/Atanu2k4/Nativox#-quick-start-guide";

const features = [
  {
    eyebrow: "01 / TRANSLATION",
    title: "A story that speaks your language.",
    description:
      "Nativox translates dialogue into Hindi and Bengali, shaping each line for natural speech and the timing of the original scene.",
  },
  {
    eyebrow: "02 / VOICE & SOUND",
    title: "The voice you know. The world around it, too.",
    description:
      "Voice transfer keeps the character of the original speaker while the soundtrack and background atmosphere stay part of the experience.",
  },
  {
    eyebrow: "03 / SYNCHRONIZATION",
    title: "Every word belongs in the moment.",
    description:
      "The dubbed speech is aligned to the scene, with lip synchronization that helps the new dialogue feel at home on screen.",
  },
];

const workflow: { title: string; description: string; icon: LucideIcon }[] = [
  { title: "Add a video", description: "Start with the original scene.", icon: Video },
  { title: "Understand speech", description: "Separate and transcribe the dialogue.", icon: AudioLines },
  { title: "Translate & voice", description: "Shape the new lines and recreate the voice.", icon: Languages },
  { title: "Sync the scene", description: "Align the speech and lips for the final video.", icon: ScanFace },
];

export default function Home() {
  return (
    <div id="top" className="min-h-screen overflow-x-clip bg-paper">
      <SiteHeader />
      <main>
        <section
          className="relative isolate flex min-h-[calc(100svh-4.5rem)] flex-col justify-between pt-16 sm:pt-[4.5rem] lg:pt-20"
          aria-labelledby="hero-title"
        >
          <div className="relative mx-auto flex w-full max-w-[740px] flex-col items-center px-5 text-center sm:px-8">
            <HeroStickers />
            <h1 id="hero-title" className="max-w-[740px] text-balance font-display text-hero font-normal text-ink">
              Tired of AI dubbing that <span className="text-accent">doesn&apos;t sound right?</span>
            </h1>

            <p className="mt-5 max-w-[560px] text-balance font-sub text-lg font-semibold leading-relaxed text-navy/85 sm:mt-6 sm:text-xl">
              Hear your favorite actors in your own language, in their own voice.
            </p>

            <div className="mt-7 flex flex-wrap items-center justify-center gap-3 sm:mt-8">
              <Button asChild size="large" className="group">
                <Link href={gettingStarted}>
                  Get Started
                  <ArrowRight
                    aria-hidden="true"
                    className="h-4 w-4 transition-transform duration-200 ease-out group-hover:translate-x-1"
                  />
                </Link>
              </Button>
            </div>
          </div>

          <HeroWaveform />
        </section>

        <section id="features" className="scroll-mt-20 border-t border-ink/[0.06] px-5 py-24 sm:px-8 sm:py-32 lg:px-12" aria-labelledby="features-title">
          <div className="mx-auto max-w-7xl">
            <div className="max-w-2xl">
              <p className="font-sub text-sm font-semibold uppercase tracking-[0.17em] text-accent">What Nativox does</p>
              <h2 id="features-title" className="mt-4 font-display text-[clamp(2.25rem,4vw,3.75rem)] leading-[1.12] tracking-[-0.035em] text-ink">
                Made for the voice behind the story.
              </h2>
              <p className="mt-5 max-w-xl text-base leading-7 text-ink-soft sm:text-lg">
                Translation, voice, and timing work together so a scene can feel familiar in a new language.
              </p>
            </div>

            <div className="mt-16 space-y-20 sm:mt-20 sm:space-y-28 lg:space-y-36">
              {features.map((feature, index) => (
                <article key={feature.eyebrow} className="grid items-center gap-9 lg:grid-cols-2 lg:gap-20">
                  <div className={index % 2 === 1 ? "lg:order-2" : ""}>
                    <p className="font-sub text-sm font-semibold tracking-[0.12em] text-accent">{feature.eyebrow}</p>
                    <h3 className="mt-4 max-w-[540px] font-display text-[clamp(2rem,3vw,3.15rem)] leading-[1.16] tracking-[-0.03em] text-ink">
                      {feature.title}
                    </h3>
                    <p className="mt-5 max-w-[490px] text-base leading-8 text-ink-soft sm:text-lg">
                      {feature.description}
                    </p>
                  </div>
                  <div
                    className={`group relative aspect-[4/3] w-full rounded-[28px] border border-navy/[0.09] bg-panel p-5 transition-colors duration-200 hover:border-accent/40 sm:aspect-[16/11] sm:p-6 ${index % 2 === 1 ? "lg:order-1" : ""}`}
                  >
                    <FeatureSticker index={index} />
                    {index === 0 ? (
                      <TranslationDemo eyebrow={feature.eyebrow} />
                    ) : index === 1 ? (
                      <VoiceSoundDemo eyebrow={feature.eyebrow} />
                    ) : (
                      <SyncDemo eyebrow={feature.eyebrow} />
                    )}
                  </div>
                </article>
              ))}
            </div>
          </div>
        </section>

        <section id="workflow" className="bg-panel px-5 py-24 sm:px-8 sm:py-28 lg:px-12" aria-labelledby="workflow-title">
          <div className="relative mx-auto max-w-7xl">
            <WorkflowSticker />
            <div className="mx-auto max-w-2xl text-center">
              <p className="font-sub text-sm font-semibold uppercase tracking-[0.17em] text-accent">The workflow</p>
              <h2 id="workflow-title" className="mt-4 font-display text-[clamp(2.25rem,4vw,3.75rem)] leading-[1.12] tracking-[-0.035em] text-ink">
                From original scene to a familiar voice.
              </h2>
            </div>

            <div className="relative mt-16 sm:mt-20">
              <span className="workflow-connector-y absolute bottom-12 left-[34px] top-9 w-1 md:hidden" aria-hidden="true" />
              <span className="workflow-connector-x absolute left-[12.5%] right-[12.5%] top-[34px] hidden h-1 md:block" aria-hidden="true" />
              <ol className="grid gap-9 md:grid-cols-4 md:gap-6">
                {workflow.map((step) => {
                  const Icon = step.icon;
                  return (
                    <li key={step.title} className="group relative z-10 flex items-start gap-5 md:flex-col md:items-center md:gap-0 md:text-center">
                      <div className="relative flex h-[72px] w-[72px] shrink-0 items-center justify-center rounded-[20px] bg-paper text-navy shadow-[0_10px_24px_-18px_rgba(23,37,84,0.4)] transition-all duration-200 group-hover:text-accent group-hover:shadow-[0_12px_28px_-14px_rgba(97,132,216,0.45)]">
                        <svg className="pointer-events-none absolute inset-0 h-full w-full text-accent/75 transition-colors duration-200 group-hover:text-accent" viewBox="0 0 72 72" fill="none" aria-hidden="true">
                          <rect className="workflow-border" x="1" y="1" width="70" height="70" rx="19" stroke="currentColor" strokeWidth="2" strokeDasharray="2 6" strokeLinecap="round" />
                        </svg>
                        <Icon className="h-7 w-7" strokeWidth={1.7} aria-hidden="true" />
                      </div>
                      <div className="pt-1 md:pt-0">
                        <h3 className="font-sub text-lg font-semibold text-ink md:mt-7">{step.title}</h3>
                        <p className="mt-1.5 max-w-[230px] text-sm leading-6 text-ink-soft md:mx-auto">{step.description}</p>
                      </div>
                    </li>
                  );
                })}
              </ol>
            </div>
          </div>

          <div
            aria-hidden="true"
            className="pointer-events-none select-none overflow-hidden px-3 pb-2 pt-12 text-center sm:px-6 sm:pt-16"
          >
            <p className="font-display text-[clamp(4.5rem,18vw,13.5rem)] leading-[0.82] tracking-[-0.05em] text-transparent bg-gradient-to-b from-navy/[0.14] via-accent/[0.16] to-transparent bg-clip-text">
              NatiVox
            </p>
          </div>
        </section>
      </main>
      <SiteFooter />
    </div>
  );
}
