/** English / Hindi toggle. Works on both the landing page (light text on the
 * dark utility bar) and inside the console (theme-aware). */

import clsx from "clsx";
import { useLangStore } from "../lib/i18n";

export function LanguageToggle({ variant = "landing" }: { variant?: "landing" | "console" }) {
  const { lang, toggle } = useLangStore();
  return (
    <button
      onClick={toggle}
      title="भाषा बदलें / Switch language"
      className={clsx(
        "rounded-md px-2.5 py-1 text-[11px] font-semibold transition-colors",
        variant === "landing"
          ? "border border-white/30 text-white/90 hover:bg-white/10"
          : "border border-border bg-surface text-text hover:border-accent hover:text-accent",
      )}
    >
      {lang === "en" ? "हिंदी" : "EN"}
    </button>
  );
}
