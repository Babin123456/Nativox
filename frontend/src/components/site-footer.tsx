import Link from "next/link";
import { ArrowUpRight, AudioLines, Github } from "lucide-react";

const repository = "https://github.com/Atanu2k4/Nativox";

type FooterGroup = {
  heading: string;
  links: { label: string; href: string; external?: boolean }[];
};

const footerGroups: FooterGroup[] = [
  {
    heading: "Explore",
    links: [
      { label: "Features", href: "#features" },
      { label: "Workflow", href: "#workflow" },
      { label: "Quick Start", href: `${repository}#-quick-start-guide`, external: true },
    ],
  },
  {
    heading: "Project",
    links: [
      { label: "About", href: `${repository}#-executive-summary`, external: true },
      { label: "Team", href: `${repository}#-contributors--academic-credits`, external: true },
      { label: "Repository", href: repository, external: true },
    ],
  },
];

export function SiteFooter() {
  return (
    <footer className="relative overflow-hidden bg-navy text-paper">
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-accent-light/45 to-transparent"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -top-24 left-1/2 h-48 w-[640px] -translate-x-1/2 rounded-full bg-accent/15 blur-3xl"
      />

      <div className="relative mx-auto max-w-7xl px-5 pt-16 sm:px-8 sm:pt-20 lg:px-12">
        <div className="grid gap-12 border-b border-paper/15 pb-12 sm:grid-cols-[minmax(0,1fr)_auto] sm:gap-12 sm:pb-16">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full border border-paper/15 bg-paper/[0.05] px-3 py-1">
              <AudioLines className="h-3.5 w-3.5 text-accent-light" aria-hidden="true" />
              <span className="font-sub text-[11px] font-semibold uppercase tracking-[0.16em] text-paper/80">
                Multilingual Dubbing System
              </span>
            </div>

            <div className="mt-5">
              <Link
                href="/"
                className="inline-block rounded-sm font-display text-[2.5rem] leading-none tracking-[-0.04em] transition-colors hover:text-accent-light focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-light focus-visible:ring-offset-4 focus-visible:ring-offset-navy active:opacity-75"
                aria-label="NatiVox home"
              >
                Nati<span className="text-accent-light">Vox</span>
              </Link>
            </div>

            <p className="mt-4 max-w-md text-base leading-7 text-paper/70">
              Hear every story in your language, with the voice and atmosphere that made it memorable.
            </p>

            <div className="mt-7 flex flex-wrap items-center gap-3">
              <Link
                href={repository}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-2 rounded-full border border-paper/25 bg-paper/[0.06] px-4 py-2.5 text-sm font-semibold text-paper transition-colors hover:border-accent-light hover:bg-paper/15 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-light focus-visible:ring-offset-4 focus-visible:ring-offset-navy active:bg-paper/20"
                aria-label="View NatiVox on GitHub (opens in a new tab)"
              >
                <Github className="h-4 w-4" aria-hidden="true" />
                View on GitHub
                <ArrowUpRight className="h-4 w-4" aria-hidden="true" />
              </Link>
            </div>
          </div>

          <nav className="grid grid-cols-2 gap-x-12 sm:gap-x-20" aria-label="Footer navigation">
            {footerGroups.map((group) => (
              <div key={group.heading}>
                <h2 className="font-sub text-xs font-semibold uppercase tracking-[0.14em] text-paper/50">
                  {group.heading}
                </h2>
                <ul className="mt-5 space-y-3.5">
                  {group.links.map((item) => (
                    <li key={item.label}>
                      <Link
                        href={item.href}
                        target={item.external ? "_blank" : undefined}
                        rel={item.external ? "noopener noreferrer" : undefined}
                        className="rounded-sm text-sm font-medium text-paper/85 transition-colors hover:text-accent-light focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-light focus-visible:ring-offset-4 focus-visible:ring-offset-navy active:text-paper"
                      >
                        {item.label}
                      </Link>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </nav>
        </div>

        <div className="flex flex-col gap-4 py-6 text-sm text-paper/55 sm:flex-row sm:items-center sm:justify-between">
          <p>© {new Date().getFullYear()} NatiVox. All rights reserved.</p>
          <a
            href="#top"
            className="w-fit rounded-sm font-medium text-paper/75 transition-colors hover:text-accent-light focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent-light focus-visible:ring-offset-4 focus-visible:ring-offset-navy active:text-paper"
          >
            Back to top ↑
          </a>
        </div>
      </div>
    </footer>
  );
}
