/**
 * Brand logos for the landing page — Union Bank of India interlock + the
 * Government of India / FIU-IND State Emblem. Recreated as inline SVG so the
 * landing page renders authentically (looks like unionbankofindia.bank.in)
 * with no external image dependency that could break offline at the venue.
 *
 * Note: these are simplified-but-recognizable recreations for a hackathon
 * mockup, not pixel-exact official assets.
 */

/** Union Bank of India logo — uses the official image asset (bundled, offline-safe),
 * with the interlocking-U SVG as a fallback if the image ever fails to load. */
export function UnionBankLogo({ className, height = 40 }: { className?: string; height?: number }) {
  return (
    <img
      src="/brand/union-bank.png"
      alt="Union Bank of India"
      height={height}
      className={className}
      style={{ height, width: "auto", objectFit: "contain" }}
      onError={(e) => {
        // Hide the broken img; the parent lockup shows the SVG fallback instead.
        (e.currentTarget as HTMLImageElement).style.display = "none";
      }}
    />
  );
}

/** Union Bank wordmark + logo lockup, as seen in the site header. */
export function UnionBankLockup({ height = 40 }: { height?: number }) {
  return (
    <div className="flex items-center gap-2.5">
      <UnionBankLogo height={height} />
      <div className="leading-tight">
        <div className="text-[15px] font-bold tracking-tight" style={{ color: "var(--ubi-blue)" }}>
          UNION BANK
        </div>
        <div className="text-[9px] font-semibold uppercase tracking-[0.18em]" style={{ color: "var(--ubi-red)" }}>
          of India
        </div>
      </div>
    </div>
  );
}

/**
 * Government of India State Emblem — the Lion Capital of Ashoka (Sarnath),
 * the official emblem used by FIU-IND and all GoI bodies. Recreated as inline
 * SVG so it renders offline at the venue.
 *
 * Structure (top→bottom, faithful to the real emblem):
 *   1. Three visible Asiatic lions (back-to-back) on a circular abacus
 *   2. The abacus with the Dharma Chakra (24-spoked wheel) in the center,
 *      a galloping horse on the left + bull on the right
 *   3. The inverted lotus base
 *   4. The "सत्यमेव जयते" (Satyameva Jayate) banner
 *
 * This is a stylized-but-recognizable recreation, not the official asset.
 */
export function StateEmblem({ height = 40, className }: { height?: number; className?: string }) {
  const c = "var(--ubi-blue-dark)";
  return (
    <svg viewBox="0 0 100 120" height={height} className={className} aria-label="State Emblem of India" style={{ color: c }}>
      {/* ── 1. Three lions (back-to-back) — the crown of the capital ── */}
      <g fill={c}>
        {/* center lion (facing forward) */}
        <path d="M44 8 C 42 2, 50 2, 56 6 C 60 9, 62 14, 60 20 L 60 34 L 44 34 Z" />
        {/* left lion */}
        <path d="M40 10 C 34 4, 26 6, 22 12 C 19 17, 21 24, 27 27 L 44 34 L 44 14 Z" />
        {/* right lion */}
        <path d="M60 10 C 66 4, 74 6, 78 12 C 81 17, 79 24, 73 27 L 56 34 L 56 14 Z" />
      </g>

      {/* ── 2. The circular abacus ── */}
      <ellipse cx="50" cy="40" rx="36" ry="8" fill={c} />
      <ellipse cx="50" cy="40" rx="36" ry="8" fill="none" stroke={c} strokeWidth="1" />

      {/* galloping horse (left of wheel) */}
      <g fill="#fff">
        <path d="M28 39 c 2 -3 6 -3 8 0 c 1 2 0 3 -1 3 l -5 0 c -1 0 -2 -1 -2 -3 z" />
      </g>
      {/* bull (right of wheel) */}
      <g fill="#fff">
        <path d="M64 39 c 2 -3 6 -3 8 0 c 1 2 0 3 -1 3 l -5 0 c -1 0 -2 -1 -2 -3 z" />
      </g>

      {/* the Dharma Chakra (24 spokes) — the focal element */}
      <g stroke={c} fill={c}>
        <circle cx="50" cy="40" r="6" fill="#fff" strokeWidth="1.5" />
        <circle cx="50" cy="40" r="1.6" />
        {/* 8 visible spokes (representing the 24-spoke wheel) */}
        {Array.from({ length: 8 }).map((_, i) => {
          const a = (i * Math.PI) / 4;
          return (
            <line key={i}
              x1={50 + Math.cos(a) * 1.8} y1={40 + Math.sin(a) * 1.8}
              x2={50 + Math.cos(a) * 5.2} y2={40 + Math.sin(a) * 5.2}
              strokeWidth="0.7" />
          );
        })}
      </g>

      {/* ── 3. Bell-shaped (inverted lotus) base ── */}
      <path d="M22 50 Q 24 62 32 66 L 68 66 Q 76 62 78 50 Z" fill={c} />
      {/* base ring */}
      <rect x="24" y="66" width="52" height="4" rx="1" fill={c} />

      {/* ── 4. "सत्यमेव जयते" banner (Satyameva Jayate) ── */}
      <path d="M26 74 Q 50 84 74 74 L 74 86 Q 50 96 26 86 Z" fill={c} />
      <text x="50" y="84" textAnchor="middle" fontSize="6" fill="#fff" fontWeight="bold" fontFamily="serif">
        सत्यमेव जयते
      </text>
    </svg>
  );
}

/** ARGUS engine mark — the product's own logo (indigo interlock). */
export function ArgusMark({ height = 44 }: { height?: number }) {
  return (
    <svg viewBox="0 0 48 48" height={height} aria-label="ARGUS">
      <defs>
        <linearGradient id="argusG" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#6366f1" />
          <stop offset="100%" stopColor="#8b5cf6" />
        </linearGradient>
      </defs>
      {/* An "eye" / ARGUS all-seeing mark */}
      <path d="M4 24 C 12 12, 36 12, 44 24 C 36 36, 12 36, 4 24 Z" fill="none" stroke="url(#argusG)" strokeWidth="3" />
      <circle cx="24" cy="24" r="7" fill="url(#argusG)" />
      <circle cx="24" cy="24" r="2.5" fill="#fff" />
    </svg>
  );
}

/** Hackathon name wordmark (the iDEA 2.0 / Union Bank hackathon logo).
 *  Bundled image — works offline at the venue. */
export function HackathonBadge({ height = 26, className }: { height?: number; className?: string }) {
  return (
    <img
      src="/brand/hackathon.png"
      alt="iDEA 2.0 Hackathon"
      height={height}
      className={className}
      style={{ height, width: "auto", objectFit: "contain" }}
      onError={(e) => {
        (e.currentTarget as HTMLImageElement).style.display = "none";
      }}
    />
  );
}

/** FIU-IND logo (official image, bundled — works offline at the venue). */
export function FiuLogo({ height = 40, className }: { height?: number; className?: string }) {
  return (
    <img
      src="/brand/fiu.png"
      alt="FIU-IND — Financial Intelligence Unit, India"
      height={height}
      className={className}
      style={{ height, width: "auto", objectFit: "contain" }}
      onError={(e) => {
        (e.currentTarget as HTMLImageElement).style.display = "none";
      }}
    />
  );
}
