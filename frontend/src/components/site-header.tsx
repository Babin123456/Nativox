"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { Github, Menu, X } from "lucide-react";

import { Button } from "@/components/ui/button";

const repository = "https://github.com/Atanu2k4/Nativox";

const navigation = [
  { label: "About", href: `${repository}#-executive-summary` },
  { label: "Features", href: "#features" },
  { label: "Team", href: `${repository}#-contributors--academic-credits` },
];

export function SiteHeader() {
  const [menuOpen, setMenuOpen] = useState(false);

  useEffect(() => {
    if (!menuOpen) return;

    function closeOnEscape(event: KeyboardEvent) {
      if (event.key === "Escape") setMenuOpen(false);
    }

    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [menuOpen]);

  return (
    <header className="sticky top-0 z-20 border-b border-ink/[0.07] bg-paper/90 backdrop-blur-md">
      <div className="mx-auto flex h-[72px] w-full max-w-7xl items-center justify-between gap-6 px-5 sm:px-8 lg:px-12">
        <div className="flex min-w-0 items-center gap-10 lg:gap-14">
          <Link
            href="/"
            className="inline-flex shrink-0 items-center rounded-md transition-opacity duration-200 hover:opacity-75 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-4 focus-visible:ring-offset-paper active:opacity-60"
            aria-label="NatiVox home"
          >
            <span className="font-display text-[1.4rem] font-normal tracking-[-0.03em] text-ink">
              Nati<span className="text-accent">Vox</span>
            </span>
          </Link>

          <nav className="hidden items-center gap-8 md:flex" aria-label="Primary navigation">
            {navigation.map((item) => (
              <Link
                key={item.label}
                href={item.href}
                className="relative rounded-sm py-1 text-[0.9rem] font-medium text-ink-soft transition-colors duration-200 after:absolute after:inset-x-0 after:bottom-0 after:h-[1.5px] after:origin-center after:scale-x-0 after:bg-accent after:transition-transform after:duration-200 hover:text-ink hover:after:scale-x-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-4 focus-visible:ring-offset-paper active:text-ink"
              >
                {item.label}
              </Link>
            ))}
          </nav>
        </div>

        <div className="hidden md:block">
          <Button asChild variant="primary" size="default" className="group">
            <Link href={repository} target="_blank" rel="noopener noreferrer" aria-label="GitHub repository (opens in a new tab)">
              <Github aria-hidden="true" className="h-4 w-4" />
              GitHub
            </Link>
          </Button>
        </div>

        <button
          type="button"
          className="inline-flex h-10 w-10 items-center justify-center rounded-[10px] border border-ink/15 bg-paper text-ink transition-all duration-200 hover:border-accent hover:bg-navy/[0.04] hover:text-navy focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-4 focus-visible:ring-offset-paper md:hidden"
          aria-label={menuOpen ? "Close menu" : "Open menu"}
          aria-expanded={menuOpen}
          aria-controls="mobile-navigation"
          onClick={() => setMenuOpen((open) => !open)}
        >
          {menuOpen ? <X aria-hidden="true" className="h-5 w-5" /> : <Menu aria-hidden="true" className="h-5 w-5" />}
        </button>
      </div>

        <nav
          id="mobile-navigation"
          hidden={!menuOpen}
          className="absolute inset-x-4 top-[calc(100%+0.5rem)] rounded-xl border border-ink/10 bg-paper p-3 shadow-float sm:inset-x-8 md:hidden"
          aria-label="Mobile navigation"
        >
          {navigation.map((item) => (
            <Link
              key={item.label}
              href={item.href}
              onClick={() => setMenuOpen(false)}
              className="block rounded-lg px-4 py-3 text-base font-medium text-ink transition-colors hover:bg-ink/[0.04] hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
            >
              {item.label}
            </Link>
          ))}
          <div className="px-2 pb-2 pt-3">
            <Button asChild variant="primary" className="w-full">
              <Link href={repository} target="_blank" rel="noopener noreferrer" aria-label="GitHub repository (opens in a new tab)">
                <Github aria-hidden="true" className="h-4 w-4" />
                GitHub
              </Link>
            </Button>
          </div>
        </nav>
    </header>
  );
}
