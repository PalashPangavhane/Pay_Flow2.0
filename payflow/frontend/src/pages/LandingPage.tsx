/**
 * Landing page — the "start page" that looks like Union Bank of India's site,
 * then reveals PayFlow powered by ARGUS. Bilingual (EN / हिंदी), with
 * functional nav tabs (Personal / Corporate / Compliance / About) that reveal
 * content sections — no dead links.
 */

import { useState } from "react";
import { UnionBankLockup, ArgusMark, HackathonBadge, FiuLogo } from "../components/BrandLogos";
import { LanguageToggle } from "../components/LanguageToggle";
import { useT } from "../lib/i18n";

type LandingTab = "personal" | "corporate" | "compliance" | "about";

export function LandingPage({ onEnter }: { onEnter: () => void }) {
  const t = useT();
  const [tab, setTab] = useState<LandingTab>("personal");

  return (
    <div className="pf-landing min-h-screen">
      {/* Utility bar */}
      <div style={{ background: "var(--ubi-blue-dark)" }} className="text-white">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-2 text-[11px]">
          <HackathonBadge height={32} />
          <div className="flex items-center gap-4 opacity-90">
            <span>{t("regulatedBy")}</span>
            <LanguageToggle />
          </div>
        </div>
      </div>

      {/* Header */}
      <header className="border-b" style={{ borderColor: "#e5e7eb", background: "#fff" }}>
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-3.5">
          <UnionBankLockup height={48} />
          <nav className="hidden items-center gap-6 text-[13px] font-medium md:flex" style={{ color: "var(--ubi-blue)" }}>
            {(["personal", "corporate", "compliance", "about"] as LandingTab[]).map((tk) => (
              <button
                key={tk}
                onClick={() => setTab(tk)}
                className="uppercase tracking-wide transition-colors"
                style={{ color: tab === tk ? "var(--ubi-red)" : undefined, borderBottom: tab === tk ? "2px solid var(--ubi-red)" : "2px solid transparent", paddingBottom: 4 }}
              >
                {tk === "personal" ? t("navPersonal") : tk === "corporate" ? t("navCorporate") : tk === "compliance" ? t("navCompliance") : t("navAbout")}
              </button>
            ))}
          </nav>
        </div>
      </header>

      {/* Hero */}
      <section className="relative overflow-hidden" style={{ background: "var(--ubi-blue)" }}>
        <div className="pf-ubi-hero-scrim absolute inset-0" />
        <svg className="absolute inset-0 h-full w-full opacity-20" viewBox="0 0 800 400" preserveAspectRatio="xMidYMid slice">
          <g stroke="#fff" strokeWidth="1" fill="none" opacity="0.5">
            <circle cx="650" cy="120" r="8" fill="#fff" />
            <circle cx="560" cy="200" r="6" fill="#fff" />
            <circle cx="720" cy="260" r="7" fill="#fff" />
            <circle cx="600" cy="300" r="5" fill="#fff" />
            <line x1="650" y1="120" x2="560" y2="200" />
            <line x1="650" y1="120" x2="720" y2="260" />
            <line x1="560" y1="200" x2="600" y2="300" />
            <line x1="720" y1="260" x2="600" y2="300" />
          </g>
        </svg>
        <div className="relative mx-auto flex max-w-6xl flex-col items-start gap-5 px-6 py-20">
          <div className="flex items-center gap-3 rounded-full bg-white/10 px-3 py-1.5 text-xs font-medium text-white backdrop-blur">
            <ArgusMark height={20} />
            {t("poweredBy")}
          </div>
          <h1 className="max-w-2xl text-4xl font-bold leading-tight text-white md:text-5xl">
            {t("heroTitle")}
          </h1>
          <p className="max-w-xl text-base text-white/85">
            {t("heroBody")}
          </p>
          <div className="mt-2 flex flex-wrap items-center gap-3">
            <button onClick={onEnter} className="pf-ubi-cta rounded-lg px-6 py-3 text-sm font-semibold">
              {t("enterConsole")}
            </button>
            <span className="text-xs text-white/70">{t("tagline")}</span>
          </div>
        </div>
      </section>

      {/* Tabbed content sections */}
      <section className="mx-auto max-w-6xl px-6 py-14">
        {tab === "personal" && <PersonalSection onEnter={onEnter} />}
        {tab === "corporate" && <CorporateSection />}
        {tab === "compliance" && <ComplianceSection />}
        {tab === "about" && <AboutSection />}
      </section>

      {/* Stats strip */}
      <section style={{ background: "var(--ubi-blue-dark)" }} className="text-white">
        <div className="mx-auto grid max-w-6xl grid-cols-2 gap-6 px-6 py-10 md:grid-cols-4">
          {[
            ["0.89", t("statPrAuc")],
            ["88%", t("statRecall")],
            ["4", t("statTopo")],
            ["3 min", t("statTime")],
          ].map(([v, k]) => (
            <div key={k} className="text-center">
              <div className="text-3xl font-bold" style={{ color: "var(--ubi-blue-light)" }}>{v}</div>
              <div className="mt-1 text-xs uppercase tracking-wider text-white/70">{k}</div>
            </div>
          ))}
        </div>
      </section>

      {/* Partner / regulator badges */}
      <section className="mx-auto max-w-6xl px-6 py-12">
        <p className="mb-3 text-center text-xs font-semibold uppercase tracking-wider text-gray-400">A project for</p>
        <div className="mb-8 flex justify-center">
          <HackathonBadge height={64} />
        </div>
        <p className="mb-6 text-center text-xs font-semibold uppercase tracking-wider text-gray-400">{t("inCoordination")}</p>
        <div className="flex flex-wrap items-center justify-center gap-12">
          <UnionBankLockup height={46} />
          <FiuLogo height={56} />
          <div className="flex items-center gap-3 opacity-80">
            <div className="flex h-11 w-11 items-center justify-center rounded-full text-[11px] font-bold text-white" style={{ background: "var(--ubi-blue-dark)" }}>RBI</div>
            <div className="leading-tight">
              <div className="text-sm font-bold" style={{ color: "var(--ubi-blue-dark)" }}>{t("rbiLabel1")}</div>
              <div className="text-[10px] text-gray-500">{t("rbiLabel2")}</div>
            </div>
          </div>
        </div>
      </section>

      {/* Footer */}
      <footer style={{ background: "var(--ubi-blue-dark)" }} className="text-white/70">
        <div className="mx-auto max-w-6xl px-6 py-8">
          <div className="flex flex-col items-start justify-between gap-4 md:flex-row md:items-center">
            <div className="flex items-center gap-6">
              <UnionBankLockup height={36} />
              <span className="hidden h-8 w-px bg-white/20 md:block" />
              <HackathonBadge height={34} />
            </div>
            <p className="max-w-md text-[11px] leading-relaxed text-white/50">
              {t("footerDisclaimer")}
            </p>
          </div>
          <div className="mt-6 border-t border-white/10 pt-4 text-[11px] text-white/40">
            {t("footerCopyright")} · {t("tagline")}
          </div>
        </div>
      </footer>
    </div>
  );
}

// ─── Content sections (the functional tabs) ──────────────────────────────

function SectionHeader({ kicker, title, body }: { kicker: string; title: string; body: string }) {
  return (
    <div className="mb-8">
      <div className="text-xs font-semibold uppercase tracking-wider" style={{ color: "var(--ubi-red)" }}>{kicker}</div>
      <h2 className="mt-1 text-2xl font-bold" style={{ color: "var(--ubi-blue)" }}>{title}</h2>
      <p className="mt-2 max-w-2xl text-sm leading-relaxed text-gray-600">{body}</p>
    </div>
  );
}

function FeatureGrid({ items }: { items: { icon: string; title: string; body: string }[] }) {
  return (
    <div className="grid grid-cols-1 gap-5 md:grid-cols-3">
      {items.map((c) => (
        <div key={c.title} className="rounded-xl border p-6 transition-shadow hover:shadow-lg" style={{ borderColor: "#e5e7eb", background: "#fff" }}>
          <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-lg text-xl text-white" style={{ background: "var(--ubi-blue)" }}>
            {c.icon}
          </div>
          <h3 className="mb-1.5 text-base font-bold" style={{ color: "var(--ubi-blue-dark)" }}>{c.title}</h3>
          <p className="text-sm leading-relaxed text-gray-600">{c.body}</p>
        </div>
      ))}
    </div>
  );
}

function PersonalSection({ onEnter }: { onEnter: () => void }) {
  const t = useT();
  return (
    <div>
      <SectionHeader
        kicker="For retail & digital banking"
        title={t("howTitle")}
        body={t("howBody")}
      />
      <FeatureGrid items={[
        { icon: "◈", title: t("cap1Title"), body: t("cap1Body") },
        { icon: "⛓", title: t("cap2Title"), body: t("cap2Body") },
        { icon: "§", title: t("cap3Title"), body: t("cap3Body") },
      ]} />
      <div className="mt-8">
        <button onClick={onEnter} className="pf-ubi-cta rounded-lg px-6 py-3 text-sm font-semibold">
          {t("enterConsole")}
        </button>
      </div>
    </div>
  );
}

function CorporateSection() {
  return (
    <div>
      <SectionHeader
        kicker="For corporate & treasury teams"
        title="Enterprise-grade fund-flow monitoring"
        body="High-volume corporate accounts move complex, multi-hop fund flows. PayFlow traces layering across products, branches and channels in seconds — surfacing structuring, circular transfers and counterparty sprawl that spreadsheets miss."
      />
      <FeatureGrid items={[
        { icon: "⛓", title: "Multi-hop layering trace", body: "Follow funds across N accounts instantly — see exactly where a corporate disbursement travelled and whether it formed a layering chain." },
        { icon: "◈", title: "Counterparty intelligence", body: "Every corporate account maps onto a knowledge graph of its counterparties, flagging unusual fan-out or dormant-account activation." },
        { icon: "≣", title: "Risk-ranked account view", body: "GraphSAGE scores every account on a 0–100 risk scale, so treasury teams prioritise the highest-risk flows first." },
      ]} />
    </div>
  );
}

function ComplianceSection() {
  return (
    <div>
      <SectionHeader
        kicker="For AML, compliance & FIU reporting"
        title="From alert to evidence package in minutes"
        body="ARGUS turns a flagged account into a filed-ready narrative: it traces the fund flow, compares the declared KYC against observed behaviour, and writes a Suspicious Activity Report grounded strictly on the deterministic graph — no hallucinated facts."
      />
      <FeatureGrid items={[
        { icon: "§", title: "Auto-generated SAR", body: "A formal, FIU-structured Suspicious Activity Report with executive summary, fund-flow narrative, behavioural discrepancies and cited policy rules." },
        { icon: "⚖", title: "KYC vs behaviour mismatch", body: "Deterministic rules surface contradictions — a declared pensioner receiving high-value structured inflows — with auditable findings." },
        { icon: "✦", title: "Policy-grounded answers", body: "Ask ARGUS a question; it routes to the AML policy manual or the fund-flow graph and answers with cited rules, never guessing." },
      ]} />
    </div>
  );
}

function AboutSection() {
  const team = [
    { name: "Sayandeep Haldar", role: "ML heuristics + Explainable AI" },
    { name: "Palash Pangavane", role: "Data pipeline & synthetic data" },
    { name: "Pratham Kumar", role: "UI & cross-synchronisation" },
    { name: "Yogesh Singh Jeena", role: "Domain research & documentation" },
  ];
  return (
    <div>
      <SectionHeader
        kicker="About"
        title="About PayFlow & Team Aryabhata"
        body="PayFlow is a fund-flow fraud intelligence layer built for Union Bank of India as part of the iDEA 2.0 hackathon — Problem Statement PS3, “Tracking of Funds within Bank for Fraud Detection.” As digital payments move faster than investigation workflows, mule networks exploit that speed to split, layer and consolidate money before it can be traced. PayFlow treats the money trail itself as the primary evidence."
      />

      <div className="mb-8 rounded-xl border-l-4 p-5" style={{ borderColor: "var(--ubi-red)", background: "#fff" }}>
        <p className="text-lg font-semibold italic" style={{ color: "var(--ubi-blue-dark)" }}>
          “When fraudulent money moves in seconds, the bank's understanding of that movement must also move in seconds.”
        </p>
        <p className="mt-1 text-xs text-gray-500">— Team Aryabhata, core promise</p>
      </div>

      <div className="mb-10 max-w-3xl space-y-3 text-sm leading-relaxed text-gray-600">
        <p>
          India's payment infrastructure is a national digital public good. Its continued adoption depends on the trust that ordinary customers place in banks — pensioners, students, rural households, small merchants and Jan Dhan account holders. PayFlow strengthens that trust layer: it does not slow down UPI or replace human judgement.
        </p>
        <p>
          PayFlow v2 is powered by <strong>ARGUS</strong>, a Neuro-Symbolic Fund Flow Intelligence Engine. It fuses a knowledge graph (the mathematical truth of where money moved) with vector retrieval and LLM reasoning (the semantic story). A high-risk pattern is explained through evidence, not broad profiling.
        </p>
      </div>

      <h3 className="mb-4 text-sm font-bold uppercase tracking-wider" style={{ color: "var(--ubi-blue)" }}>
        Team Aryabhata · IIT Bombay
      </h3>
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {team.map((m) => (
          <div key={m.name} className="rounded-xl border p-4" style={{ borderColor: "#e5e7eb", background: "#fff" }}>
            <div className="mb-2 flex h-10 w-10 items-center justify-center rounded-full text-sm font-bold text-white" style={{ background: "var(--ubi-blue)" }}>
              {m.name.split(" ").map((n) => n[0]).join("")}
            </div>
            <div className="text-sm font-bold" style={{ color: "var(--ubi-blue-dark)" }}>{m.name}</div>
            <div className="mt-0.5 text-xs text-gray-500">{m.role}</div>
          </div>
        ))}
      </div>
    </div>
  );
}
