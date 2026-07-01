/** Light/dark theme toggle — persisted via the theme store. Glossy chip style. */

import { useThemeStore } from "../store/theme";

export function ThemeToggle() {
  const { mode, toggle } = useThemeStore();
  const isDark = mode === "dark";
  return (
    <button
      onClick={toggle}
      title={`Switch to ${isDark ? "light" : "dark"} mode`}
      className="pf-sheen pf-chip-ghost flex h-9 w-9 items-center justify-center rounded-xl text-sm transition-all duration-300 hover:-translate-y-0.5 hover:text-accent focus:pf-ring"
    >
      {isDark ? "☀️" : "🌙"}
    </button>
  );
}
