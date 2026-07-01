/**
 * App root — holds the active tab (RBAC-gated), routes to the right page, and
 * handles the role-change fallback (if the active tab isn't allowed for the new
 * role, drop back to the role's default tab).
 */

import { useEffect, useState } from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { Layout } from "./components/Layout";
import { OverviewPage } from "./pages/OverviewPage";
import { InvestigationsPage } from "./pages/InvestigationsPage";
import { AskPage } from "./pages/AskPage";
import { OnboardingPage } from "./pages/OnboardingPage";
import { ModelPage } from "./pages/ModelPage";
import { KnowledgeGraphPage } from "./pages/KnowledgeGraphPage";
import { HistoryPage } from "./pages/HistoryPage";
import { LandingPage } from "./pages/LandingPage";
import { useRoleStore } from "./store/role";
import { logHistory } from "./store/history";
import { useThemeStore } from "./store/theme";
import { canAccessTab, defaultTabForRole } from "./lib/rbac";
import type { TabKey } from "./lib/types";

const queryClient = new QueryClient({
  defaultOptions: { queries: { refetchOnWindowFocus: false, retry: 1 } },
});

export default function App() {
  const role = useRoleStore((s) => s.role());
  const themeMode = useThemeStore((s) => s.mode);
  const [entered, setEntered] = useState(false);
  const [tab, setTab] = useState<TabKey>("overview");

  // Apply the theme to <html data-theme> so the CSS palette swaps.
  useEffect(() => {
    document.documentElement.setAttribute("data-theme", themeMode);
  }, [themeMode]);

  // If the active tab is no longer allowed for the current role, fall back.
  // MUST run before any early return — React hooks can't be conditional.
  useEffect(() => {
    if (canAccessTab(role, tab)) return;
    setTab(defaultTabForRole(role));
  }, [role, tab]);

  // Landing page first; "Enter the Console" reveals the app.
  if (!entered) {
    return <LandingPage onEnter={() => setEntered(true)} />;
  }

  const navigate = (next: TabKey) => {
    logHistory("nav", "Opened " + next.replace(/-/g, " ") + " tab");
    setTab(next);
  };

  return (
    <QueryClientProvider client={queryClient}>
      <Layout active={tab} onNavigate={navigate}>
        {tab === "overview" && <OverviewPage />}
        {tab === "investigations" && <InvestigationsPage accountId={null} />}
        {tab === "ask" && <AskPage />}
        {tab === "onboarding" && <OnboardingPage />}
        {tab === "model" && <ModelPage />}
        {tab === "knowledge-graph" && <KnowledgeGraphPage />}
        {tab === "history" && <HistoryPage />}
      </Layout>
    </QueryClientProvider>
  );
}
