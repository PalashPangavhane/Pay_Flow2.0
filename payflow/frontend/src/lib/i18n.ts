/**
 * Lightweight i18n — English / Hindi toggle for the landing page.
 *
 * Not a full framework (no ICU, no pluralization) — a small dictionary covering
 * the landing page strings, which is all the demo needs. Add keys as you go.
 * The active language lives in a Zustand store so the toggle re-renders instantly.
 */

import { create } from "zustand";
import { persist } from "zustand/middleware";

export type Lang = "en" | "hi";

export const STRINGS = {
  // utility bar + nav
  hackathonBadge: { en: "iDEA 2.0 Hackathon · Union Bank of India", hi: "आईडिया 2.0 हैकाथॉन · यूनियन बैंक ऑफ इंडिया" },
  regulatedBy: { en: "Regulated by RBI", hi: "आरबीआई द्वारा विनियमित" },
  navPersonal: { en: "Personal", hi: "व्यक्तिगत" },
  navCorporate: { en: "Corporate", hi: "कॉर्पोरेट" },
  navCompliance: { en: "Compliance", hi: "अनुपालन" },
  navAbout: { en: "About", hi: "परिचय" },

  // hero
  poweredBy: { en: "Powered by ARGUS · Neuro-Symbolic Intelligence", hi: "आर्गस द्वारा संचालित · न्यूरो-सिंबॉलिक इंटेलिजेंस" },
  heroTitle: { en: "Tracking the journey of every rupee.", hi: "हर रुपये के सफर की ट्रैकिंग।" },
  heroBody: {
    en: "PayFlow turns raw transactions into a living knowledge graph, learns fraud topology with an inductive GraphSAGE model, and writes the FIU report — turning a 3-day investigation into a 3-minute workflow.",
    hi: "पेफ्लो कच्चे लेन-देन को एक जीवंत नॉलेज ग्राफ में बदलता है, इंडक्टिव GraphSAGE मॉडल से धोखाधड़ी की संरचना सीखता है, और FIU रिपोर्ट लिखता है — 3 दिन की जांच को 3 मिनट में बदल देता है।",
  },
  enterConsole: { en: "Enter the Console →", hi: "कंसोल खोलें →" },
  tagline: { en: '"Good people to bank with"', hi: '"अच्छे लोग अच्छा बैंक"' },

  // capabilities
  howTitle: { en: "How PayFlow fights fraud", hi: "पेफ्लो धोखाधड़ी से कैसे लड़ता है" },
  howBody: { en: "A neuro-symbolic pipeline — the graph forces the truth of where money moved; the LLM only writes the story.", hi: "एक न्यूरो-सिंबॉलिक पाइपलाइन — ग्राफ यह सत्य तय करता है कि पैसा कहाँ गया; LLM केवल कहानी लिखता है।" },
  cap1Title: { en: "Knowledge Graph", hi: "नॉलेज ग्राफ" },
  cap1Body: { en: "adaptive-kg + GLM-5.2 auto-builds a fund-flow graph from raw transactions — typed accounts, edges, and fraud labels.", hi: "adaptive-kg + GLM-5.2 कच्चे लेन-देन से स्वतः फंड-फ्लो ग्राफ बनाता है — टाइप्ड खाते, एज, और धोखाधड़ी लेबल।" },
  cap2Title: { en: "GraphSAGE Intelligence", hi: "GraphSAGE इंटेलिजेंस" },
  cap2Body: { en: "An inductive GNN learns the topology of mule rings, layering chains and structuring — test PR-AUC 0.89, 88% recall.", hi: "एक इंडक्टिव GNN म्यूल रिंग, लेयरिंग चेन और स्ट्रक्चरिंग की संरचना सीखता है — टेस्ट PR-AUC 0.89, 88% रिकॉल।" },
  cap3Title: { en: "Auto FIU Reports", hi: "स्वतः FIU रिपोर्ट" },
  cap3Body: { en: "For a flagged account, ARGUS traces the funds, finds the KYC mismatches, and writes a grounded Suspicious Activity Report.", hi: "फ्लैग किए गए खाते के लिए, ARGUS फंड ट्रैक करता है, KYC असंगतता ढूँढता है, और एक आधारित SAR लिखता है।" },

  // stats
  statPrAuc: { en: "Test PR-AUC", hi: "टेस्ट PR-AUC" },
  statRecall: { en: "Fraud recall", hi: "धोखाधड़ी रिकॉल" },
  statTopo: { en: "Fraud topologies learned", hi: "सीखी गई धोखाधड़ी संरचनाएँ" },
  statTime: { en: "Investigation → report", hi: "जांच → रिपोर्ट" },

  // partners
  inCoordination: { en: "In coordination with", hi: "के साथ समन्वय में" },
  fiuLabel: { en: "Financial Intelligence Unit · India", hi: "वित्तीय खुफिया इकाई · भारत" },
  rbiLabel1: { en: "Reserve Bank", hi: "भारतीय रिज़र्व" },
  rbiLabel2: { en: "of India", hi: "बैंक" },

  // footer
  footerDisclaimer: {
    en: "A prototype built for the iDEA 2.0 Hackathon. PayFlow is powered by ARGUS, a Neuro-Symbolic Fund Flow Intelligence Engine.",
    hi: "iDEA 2.0 हैकाथॉन के लिए बनाया गया प्रोटोटाइप। पेफ्लो ARGUS द्वारा संचालित है, एक न्यूरो-सिंबॉलिक फंड फ्लो इंटेलिजेंस इंजन।",
  },
  footerCopyright: { en: "© 2026 PayFlow · Union Bank of India Hackathon Project", hi: "© 2026 पेफ्लो · यूनियन बैंक ऑफ इंडिया हैकाथॉन परियोजना" },

  // ─── console (app shell + pages) ──────────────────────────────────────
  // nav rail
  navWorkspace: { en: "Workspace", hi: "वर्कस्पेस" },
  navOverview: { en: "Overview", hi: "ओवरव्यू" },
  navInvestigations: { en: "Investigations", hi: "जांच" },
  navKnowledgeGraph: { en: "Knowledge Graph", hi: "नॉलेज ग्राफ" },
  navAsk: { en: "GraphRAG Ask", hi: "GraphRAG प्रश्न" },
  navModel: { en: "Model", hi: "मॉडल" },
  navHintOverview: { en: "Control tower — aggregate stats + top risk", hi: "नियंत्रण केंद्र — समग्र आँकड़े + शीर्ष जोखिम" },
  navHintInvestigations: { en: "ARGUS account deep-dive + fund-flow graph", hi: "ARGUS खाता गहन जांच + फंड-फ्लो ग्राफ" },
  navHintKnowledgeGraph: { en: "The ingestion pipeline's fund-flow KG", hi: "इन्जेशन पाइपलाइन का फंड-फ्लो KG" },
  navHintAsk: { en: "Ask ARGUS — routes policy or graph", hi: "ARGUS से पूछें — नीति या ग्राफ" },
  navHintCompliance: { en: "SAR / FIU Evidence Package", hi: "SAR / FIU साक्ष्य पैकेज" },
  navHintModel: { en: "GraphSAGE metrics + training", hi: "GraphSAGE मेट्रिक्स + प्रशिक्षण" },
  activeRole: { en: "Active role", hi: "सक्रिय भूमिका" },
  tabs: { en: "tabs", hi: "टैब" },
  actions: { en: "actions", hi: "क्रियाएँ" },
  actingAs: { en: "Acting as role", hi: "सक्रिय भूमिका" },

  // overview page
  overviewTitle: { en: "Overview", hi: "ओवरव्यू" },
  overviewSub: {
    en: "Fund-flow intelligence at a glance.",
    hi: "फंड-फ्लो इंटेलिजेंस एक नज़र में।",
  },
  metricAccounts: { en: "Accounts", hi: "खाते" },
  metricFlagged: { en: "flagged fraud", hi: "धोखाधड़ी फ्लैग" },
  metricFraudRate: { en: "Fraud rate", hi: "धोखाधड़ी दर" },
  metricPrAuc: { en: "Test PR-AUC", hi: "टेस्ट PR-AUC" },
  metricRecall: { en: "Recall (thr 0.5)", hi: "रिकॉल (thr 0.5)" },
  fraudByTopo: { en: "Fraud by topology", hi: "संरचना अनुसार धोखाधड़ी" },
  modelQuality: { en: "Model quality", hi: "मॉडल गुणवत्ता" },
  riskiestAccounts: { en: "Riskiest accounts", hi: "सबसे जोखिम भरे खाते" },
  investigate: { en: "Investigate", hi: "जांच करें" },

  // investigations page
  investigationsTitle: { en: "Investigations", hi: "जांच" },
  investigationsSub: {
    en: "ARGUS fuses the declared KYC profile with the observed fund-flow graph and surfaces the contradictions.",
    hi: "ARGUS घोषित KYC प्रोफ़ाइल को देखे गए फंड-फ्लो ग्राफ के साथ जोड़ता है और विरोधाभासों को उजागर करता है।",
  },
  suspicionAssessment: { en: "Suspicion assessment", hi: "संदेह मूल्यांकन" },
  declaredProfile: { en: "Declared profile (KYC)", hi: "घोषित प्रोफ़ाइल (KYC)" },
  observedBehavior: { en: "Observed behavior", hi: "देखा गया व्यवहार" },
  discrepancies: { en: "Behavioral discrepancies", hi: "व्यवहार असंगतता" },
  fundFlowSubgraph: { en: "Fund-flow subgraph", hi: "फंड-फ्लो सबग्राफ" },
  focalAccount: { en: "focal account", hi: "केंद्रीय खाता" },
  connected: { en: "connected", hi: "जुड़ा हुआ" },
  fraudEdge: { en: "fraud edge", hi: "धोखाधड़ी एज" },

  // compliance page
  complianceTitle: { en: "Compliance — SAR / FIU Evidence Package", hi: "अनुपालन — SAR / FIU साक्ष्य पैकेज" },
  complianceSub: {
    en: "ARGUS assembles the deterministic evidence (graph + mismatch + KYC) and GLM-5.2 writes the narrative — strictly grounded, no hallucination.",
    hi: "ARGUS नियतात्मक साक्ष्य (ग्राफ + असंगतता + KYC) इकट्ठा करता है और GLM-5.2 कथा लिखता है — पूर्णतः आधारित, बिना भ्रम।",
  },
  generateSar: { en: "Generate FIU Evidence Package", hi: "FIU साक्ष्य पैकेज बनाएँ" },
  downloadPdf: { en: "Download PDF", hi: "PDF डाउनलोड करें" },
  evidenceSummary: { en: "Evidence summary", hi: "साक्ष्य सारांश" },

  // ask page
  askTitle: { en: "Ask ARGUS", hi: "ARGUS से पूछें" },
  askSub: {
    en: "Neuro-Symbolic Q&A. Semantic questions route to the policy vector store; topological questions route to the fund-flow graph.",
    hi: "न्यूरो-सिंबॉलिक प्रश्नोत्तर। अर्थपूर्ण प्रश्न नीति वेक्टर स्टोर पर जाते हैं; स्थलाकृतिक प्रश्न फंड-फ्लो ग्राफ पर।",
  },
  askPlaceholder: { en: "Ask about a policy, or trace funds from an account…", hi: "नीति के बारे में पूछें, या किसी खाते से फंड ट्रैक करें…" },
  askBtn: { en: "Ask", hi: "पूछें" },
  exportPdf: { en: "Export PDF", hi: "PDF निर्यात" },
  citedPolicy: { en: "Cited policy", hi: "उद्धृत नीति" },

  // model + knowledge graph
  modelTitle: { en: "Model — Inductive GraphSAGE", hi: "मॉडल — इंडक्टिव GraphSAGE" },
  modelSub: {
    en: "The graph forces the truth of where money moved; GraphSAGE learns to score it.",
    hi: "ग्राफ यह सत्य तय करता है कि पैसा कहाँ गया; GraphSAGE उसे स्कोर करना सीखता है।",
  },
  kgTitle: { en: "Knowledge Graph", hi: "नॉलेज ग्राफ" },
  kgSub: {
    en: "The ingestion pipeline (adaptive-kg + GLM-5.2) turned raw transactional tables into a typed fund-flow knowledge graph.",
    hi: "इन्जेशन पाइपलाइन (adaptive-kg + GLM-5.2) ने कच्चे लेन-देन तालिकाओं को टाइप्ड फंड-फ्लो नॉलेज ग्राफ में बदल दिया।",
  },
} as const;

export type StringKey = keyof typeof STRINGS;

export const useLangStore = create<{ lang: Lang; setLang: (l: Lang) => void; toggle: () => void }>()(
  persist(
    (set, get) => ({
      lang: "en",
      setLang: (lang) => set({ lang }),
      toggle: () => set({ lang: get().lang === "en" ? "hi" : "en" }),
    }),
    { name: "payflow.lang" },
  ),
);

/** t(key) — returns the active-language string for a key. */
export function useT() {
  const lang = useLangStore((s) => s.lang);
  return (key: StringKey) => STRINGS[key][lang];
}
